"""Theo dõi một run Modal và tự chuyển sang Kaggle khi Modal dừng giữa chừng (hết credit / lỗi);
theo dõi chuỗi phiên Kaggle và nhường lại cho Modal khi có run Modal mới (đổi tài khoản).

Mỗi chu kỳ (--poll giây):
  1. tải <run>/log.csv từ Volume; có epoch mới → tải last.pt (+ best.pt khi best đổi) về
     outputs/modal/<run>/ (giữ bản mới nhất ở máy, phòng khi hết credit không tải được nữa);
  2. app Modal đã dừng (stopped_at) hoặc không có epoch mới quá --stale-min phút, mà chưa đủ số epoch
     → chuyển giao: tạo / cập nhật dataset Kaggle chứa checkpoint, đẩy kernel train tiếp trên T4 với
     giới hạn thời gian = quota GPU Kaggle còn lại − biên an toàn. Xong thì thoát.

  python scripts/handoff_modal_to_kaggle.py --app-id ap-... --run m1_mw4k --user duytr27 \
      --data-dataset duytr27/posformer-v2-data --args "--set eval.ajs_start_epoch=20"
  (--prepare-only: tải + dựng dataset/kernel nhưng không đẩy kernel; --once: một chu kỳ rồi thoát)

  --follow-kaggle: bỏ qua Modal, chỉ theo dõi chuỗi kernel Kaggle đã chạy (dùng khi khởi động lại script,
  ví dụ để đổi --args / bật --ddp cho các phiên sau).
  --app-id auto: theo dõi app Modal "posformer-v2" đang chạy mới nhất (chờ tới khi có).

Chốt an toàn (không bao giờ train trùng hai nơi, không lùi checkpoint):
  - trạng thái ghi ở outputs/handoff/state.json (modal_app.py --mode continue đọc để không chạy Modal khi
    phiên Kaggle còn đang chạy);
  - đang theo dõi Kaggle mà thấy app Modal "posformer-v2" chạy ≥ 20 phút → không đẩy phiên Kaggle nữa,
    chuyển sang theo dõi Modal (app ngắn như upload / eval thì bỏ qua);
  - chuyển giao luôn lấy checkpoint MỚI NHẤT ở máy (Modal hoặc Kaggle), kernel còn nạp output phiên trước,
    runner chọn last.pt có epoch lớn nhất.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent          # PosFormer_v2/scripts
ROOT = HERE.parent                              # PosFormer_v2
HMER = ROOT.parent
VENV = HMER / ".venv" / "Scripts"
PY = str(VENV / "python.exe")
KAGGLE = str(VENV / "kaggle.exe")
MODAL = shutil.which("modal") or "modal"
ENV = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
APP_NAME = "posformer-v2"
STATE = HMER / "outputs" / "handoff" / "state.json"
HOLD = HMER / "outputs" / "handoff" / "hold_kaggle"   # có file này → không mở phiên Kaggle mới (đang chuyển sang Modal)
sys.path.insert(0, str(HERE / "kaggle"))


def log(msg: str) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def sh(cmd: list[str], timeout: int = 900, cwd: str | Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=ENV,
                          timeout=timeout, cwd=cwd)


def write_state(**kw) -> None:
    """Trạng thái hiện tại cho các công cụ khác (modal_app.py --mode continue) đọc."""
    try:
        STATE.parent.mkdir(parents=True, exist_ok=True)
        tmp = STATE.with_suffix(".tmp")
        tmp.write_text(json.dumps({"updated": time.time(), "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"), **kw},
                                  ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, STATE)
    except OSError as e:
        log(f"không ghi được {STATE}: {e}")


def list_apps() -> list[dict] | None:
    r = sh([MODAL, "app", "list", "--json"], timeout=180)
    try:
        return json.loads(r.stdout)
    except json.JSONDecodeError:
        return None


def app_info(app_id: str) -> dict | None:
    return next((x for x in list_apps() or [] if x.get("app_id") == app_id), None)


def active_app() -> dict | None:
    """App Modal "posformer-v2" đang chạy (chưa có stopped_at), mới nhất – của tài khoản Modal đang dùng."""
    act = [x for x in list_apps() or [] if x.get("description") == APP_NAME and not x.get("stopped_at")]
    return max(act, key=lambda x: str(x.get("created_at") or "")) if act else None


def newest_local(run: str) -> Path | None:
    """Thư mục checkpoint mới nhất ở máy (theo epoch cuối trong log.csv): bản sao Modal hoặc output Kaggle."""
    cands = []
    for d in (HMER / "outputs" / "modal" / run, HMER / "outputs" / "kaggle" / run / run):
        rows = read_log(d / "log.csv")
        if rows and (d / "last.pt").exists():
            cands.append((int(rows[-1]["epoch"]), d))
    return max(cands, key=lambda c: c[0])[1] if cands else None


def fetch(vol: str, remote: str, local: Path) -> bool:
    local.parent.mkdir(parents=True, exist_ok=True)
    part = local.with_name(local.name + ".part")
    part.unlink(missing_ok=True)
    r = sh([MODAL, "volume", "get", "--force", vol, remote, str(part)], timeout=3600)
    if r.returncode == 0 and part.exists() and part.stat().st_size > 0:
        os.replace(part, local)
        return True
    part.unlink(missing_ok=True)
    return False


def read_log(p: Path) -> list[dict]:
    if not p.exists():
        return []
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def sync(a: argparse.Namespace, mirror: Path, seen: dict) -> int:
    """Tải epoch mới (nếu có). Trả về epoch cuối đã có ở máy."""
    tmp = mirror / "log.csv.new"
    if not fetch(a.volume, f"{a.run}/log.csv", tmp):
        log("không tải được log.csv (Modal bận / hết credit?)")
        return seen["epoch"]
    rows = read_log(tmp)
    ep = int(rows[-1]["epoch"]) if rows else 0
    if ep > seen["epoch"]:
        if fetch(a.volume, f"{a.run}/last.pt", mirror / "last.pt"):
            best_ep = int(float(rows[-1].get("best_epoch") or -1))
            if best_ep > 0 and best_ep != seen["best_epoch"]:
                if fetch(a.volume, f"{a.run}/best.pt", mirror / "best.pt"):
                    fetch(a.volume, f"{a.run}/best_val_predictions.csv", mirror / "best_val_predictions.csv")
                    seen["best_epoch"] = best_ep
            if not (mirror / "config.yaml").exists():
                fetch(a.volume, f"{a.run}/config.yaml", mirror / "config.yaml")
            os.replace(tmp, mirror / "log.csv")
            seen["epoch"], seen["t_change"] = ep, time.time()
            r = rows[-1]
            log(f"Modal epoch {ep}: loss {float(r['train_loss']):.4f} | val {r.get('val_decode') or '-'} "
                f"{r.get('val_exprate') or '-'} | best {r.get('best_exprate')} @ {r.get('best_epoch')} → đã tải last.pt")
        else:
            log(f"có epoch {ep} nhưng chưa tải được last.pt, thử lại chu kỳ sau")
    tmp.unlink(missing_ok=True)
    return seen["epoch"]


def kaggle_dataset_exists(ref: str) -> bool:
    r = sh([KAGGLE, "datasets", "status", ref], timeout=120)
    return r.returncode == 0 and "ready" in r.stdout.lower() + r.stderr.lower()


def wait_dataset_ready(ref: str, minutes: int = 30) -> bool:
    t0 = time.time()
    while time.time() - t0 < minutes * 60:
        r = sh([KAGGLE, "datasets", "status", ref], timeout=120)
        out = (r.stdout + r.stderr).strip().lower()
        if out.endswith("ready"):
            return True
        time.sleep(20)
    return False


def session_hours(a: argparse.Namespace, left_h: float) -> float:
    """Giờ cho một phiên Kaggle: quota còn − biên, nhưng không quá --max-session-h (phiên ngắn → checkpoint mới
    nhất luôn tải được sau ≤ max-session-h; output Kaggle chỉ có khi phiên kết thúc)."""
    return round(min(left_h - a.margin_h, a.max_session_h), 2)


def dataset_epoch(a: argparse.Namespace) -> int:
    """Epoch của checkpoint đã đưa lên dataset Kaggle lần gần nhất (theo bản ở máy), −1 nếu chưa có."""
    rows = read_log(HMER / "outputs" / "_kaggle" / f"dataset_ckpt_{a.run}" / "log.csv")
    return int(rows[-1]["epoch"]) if rows else -1


def publish_ckpt_dataset(a: argparse.Namespace, src: Path) -> str | None:
    """Đưa thư mục checkpoint `src` lên dataset Kaggle <user>/posformer-v2-ckpt-<run> (tạo / thêm version), chờ sẵn sàng."""
    slug = f"posformer-v2-ckpt-{a.run}".replace("_", "-").lower()
    ref = f"{a.user}/{slug}"
    ds = HMER / "outputs" / "_kaggle" / f"dataset_ckpt_{a.run}"
    shutil.rmtree(ds, ignore_errors=True)
    ds.mkdir(parents=True)
    for name in ("last.pt", "best.pt", "log.csv", "config.yaml", "best_val_predictions.csv"):
        if (src / name).exists():
            shutil.copy2(src / name, ds / name)
    (ds / "dataset-metadata.json").write_text(json.dumps({"title": slug, "id": ref, "licenses": [{"name": "unknown"}]}),
                                              encoding="utf-8")
    if kaggle_dataset_exists(ref):
        r = sh([KAGGLE, "datasets", "version", "-p", ".", "-m", f"checkpoint epoch {read_log(ds / 'log.csv')[-1]['epoch']}"],
               timeout=3600, cwd=ds)
    else:
        r = sh([KAGGLE, "datasets", "create", "-p", "."], timeout=3600, cwd=ds)
    log(f"dataset {ref}: rc={r.returncode} {r.stdout.strip().splitlines()[-1:] if r.stdout.strip() else r.stderr[-300:]}")
    if r.returncode != 0:
        return None
    time.sleep(30)
    if not wait_dataset_ready(ref):
        log("dataset chưa sẵn sàng sau 30 phút")
        return None
    return ref


def handoff(a: argparse.Namespace, mirror: Path) -> bool:
    from quota import gpu_quota

    if HOLD.exists():
        log(f"có {HOLD.name} → không chuyển sang Kaggle")
        return False
    q = gpu_quota()
    left_h = q["left_s"] / 3600
    log(f"quota GPU Kaggle còn {left_h:.2f} h (làm mới {q['refresh']})")
    if left_h < a.min_quota_h:
        log("quota quá ít → không đẩy kernel (chạy lại script sau khi quota làm mới)")
        return False
    time_limit = session_hours(a, left_h)
    src = newest_local(a.run)
    if src is None:
        log("chưa có last.pt ở máy → không chuyển giao được")
        return False
    log(f"checkpoint mới nhất ở máy: {src} (epoch {read_log(src / 'log.csv')[-1]['epoch']})")
    ref = publish_ckpt_dataset(a, src)
    if ref is None:
        return False
    kslug = f"posformer-v2-{a.run}-cont".replace("_", "-").lower()
    # kernel đã có phiên trước → nạp cả output của nó (runner chọn last.pt epoch lớn nhất)
    exists = kernel_status(f"{a.user}/{kslug}") in ("COMPLETE", "ERROR", "CANCEL")
    if not push_kernel(a, kslug, ref, time_limit, self_source=exists):
        return False
    if not a.prepare_only:
        nxt = follow_kaggle(a, kslug, ref)
        if nxt:
            watch_modal(a, nxt)
    return True


def push_kernel(a: argparse.Namespace, kslug: str, ref: str, time_limit: float, self_source: bool) -> bool:
    kdir = HMER / "outputs" / "_kaggle" / f"k_{a.run}_cont"
    shutil.rmtree(kdir, ignore_errors=True)
    cmd = [PY, str(HERE / "kaggle" / "make_kernel.py"), "--user", a.user, "--slug", kslug, "--run", a.run,
           "--data-dataset", a.data_dataset, "--ckpt-dataset", ref, "--args", a.args,
           "--time-limit", str(time_limit), "--build-dir", str(kdir)] + (["--self-source"] if self_source else []) \
        + (["--ddp"] if a.ddp else [])
    r = sh(cmd, timeout=300)
    log(f"dựng kernel {kslug} (self_source={self_source}, time_limit={time_limit} h): rc={r.returncode} "
        f"{r.stdout.strip()[-120:]} {r.stderr.strip()[-300:]}")
    if r.returncode != 0:
        return False
    if a.prepare_only:
        log("--prepare-only: không đẩy kernel")
        return True
    r = sh([KAGGLE, "kernels", "push", "-p", ".", "--accelerator", "NvidiaTeslaT4"], timeout=600, cwd=kdir)
    log(f"đẩy kernel: rc={r.returncode} {r.stdout.strip()[-300:]} {r.stderr.strip()[-300:]}")
    return r.returncode == 0


def kernel_status(ref: str) -> str:
    r = sh([KAGGLE, "kernels", "status", ref], timeout=120)
    out = (r.stdout + r.stderr).upper()
    if "CANCEL_REQUESTED" in out:  # đang huỷ: output chưa chốt → coi như còn chạy
        return "RUNNING"
    for st in ("COMPLETE", "ERROR", "CANCEL", "RUNNING", "QUEUED"):
        if st in out:
            return st
    return "UNKNOWN"


def follow_kaggle(a: argparse.Namespace, kslug: str, ref: str) -> str | None:
    """Chờ phiên Kaggle xong → tải output về máy → còn quota (hoặc chờ quota làm mới) thì đẩy phiên tiếp theo,
    nối tiếp từ output phiên trước (--self-source), cho tới khi đủ số epoch.
    Trả về app_id nếu có run Modal chạy ≥ 20 phút (đổi sang Modal) – khi đó KHÔNG đẩy phiên Kaggle nữa."""
    from quota import gpu_quota

    kref = f"{a.user}/{kslug}"
    errors = 0
    fetch_tries = 0
    fetched = False          # đã tải output của phiên vừa kết thúc chưa
    fetched_ep = -1
    modal_seen: dict = {}    # app_id → lần đầu thấy
    last_wait_log = 0.0
    first = True
    while True:
        if not first:  # lần đầu kiểm tra ngay để state.json có trạng thái từ sớm
            time.sleep(a.kaggle_poll)
        first = False
        try:
            st = kernel_status(kref)
            # giữ epoch đã tải trong state.json (modal_app.py --mode continue dựa vào nó)
            write_state(phase="kaggle", kernel=kref, status=st, **({"epoch": fetched_ep} if fetched else {}))
            if st in ("RUNNING", "QUEUED"):
                fetched = False
                continue
            if st == "UNKNOWN":  # lỗi mạng / API tạm thời
                continue
            if not fetched:
                log(f"phiên Kaggle {kref} kết thúc: {st}")
                dst = HMER / "outputs" / "kaggle" / a.run
                dst.mkdir(parents=True, exist_ok=True)
                r = sh([KAGGLE, "kernels", "output", kref, "-p", str(dst), "-o"], timeout=3600)
                log(f"tải output về {dst}: rc={r.returncode}")
                rows = read_log(dst / a.run / "log.csv")
                ep = int(rows[-1]["epoch"]) if rows else -1
                if (not rows or not (dst / a.run / "last.pt").exists()) and fetch_tries < 3:
                    # output có thể chưa chốt ngay sau khi phiên dừng → tải lại chu kỳ sau, KHÔNG đẩy phiên mới
                    fetch_tries += 1
                    log(f"output chưa có last.pt / log.csv (lần {fetch_tries}) → tải lại sau")
                    continue
                fetch_tries = 0
                log(f"Kaggle đã tới epoch {ep}" + (f", best {rows[-1].get('best_exprate')} @ {rows[-1].get('best_epoch')}" if rows else ""))
                write_state(phase="kaggle", kernel=kref, status=st, epoch=ep)
                fetched, fetched_ep = True, ep
                if ep >= a.epochs:
                    log("ĐÃ ĐỦ SỐ EPOCH → dừng")
                    return None
                if st != "COMPLETE":
                    errors += 1
                    if errors > 1:
                        log("lỗi lặp lại → dừng, cần xem log Kaggle")
                        return None
            app = active_app()
            if app:
                t_first = modal_seen.setdefault(app["app_id"], time.time())
                if time.time() - t_first >= 20 * 60:
                    log(f"app Modal {app['app_id']} đã chạy ≥ 20 phút → nhường cho Modal, không đẩy phiên Kaggle")
                    return app["app_id"]
                log(f"thấy app Modal {app['app_id']} đang chạy → tạm không đẩy phiên Kaggle (xem lại sau 10 phút)")
                continue
            modal_seen.clear()
            if HOLD.exists():
                if time.time() - last_wait_log > 3600:
                    log(f"có {HOLD.name} (đang chuyển sang Modal) → không mở phiên Kaggle mới")
                    last_wait_log = time.time()
                continue
            q = gpu_quota()
            left_h = q["left_s"] / 3600
            if left_h < a.min_quota_h:
                if time.time() - last_wait_log > 3600:
                    log(f"quota còn {left_h:.2f} h → chờ làm mới ({q['refresh']})")
                    last_wait_log = time.time()
                continue
            # dataset luôn chứa checkpoint mới nhất ở máy → không phụ thuộc việc Kaggle có gắn output phiên trước
            # (kernel_sources) hay không; runner chọn last.pt epoch lớn nhất trong mọi nguồn
            src = newest_local(a.run)
            if src is not None and int(read_log(src / "log.csv")[-1]["epoch"]) > dataset_epoch(a):
                if publish_ckpt_dataset(a, src) is None:
                    log("không cập nhật được dataset checkpoint → thử lại chu kỳ sau")
                    continue
            if not push_kernel(a, kslug, ref, session_hours(a, left_h), self_source=True):
                return None
            fetched = False
        except Exception as e:  # noqa: BLE001
            log(f"lỗi tạm thời (theo dõi Kaggle): {type(e).__name__}: {e}")


def watch_modal(a: argparse.Namespace, app_id: str) -> None:
    """Theo dõi run Modal: tải epoch mới về máy; Modal dừng giữa chừng → chuyển giao sang Kaggle."""
    mirror = HMER / "outputs" / "modal" / a.run
    mirror.mkdir(parents=True, exist_ok=True)
    rows = read_log(mirror / "log.csv")
    seen = {"epoch": int(rows[-1]["epoch"]) if rows else 0, "best_epoch": -1, "t_change": time.time()}
    log(f"bắt đầu theo dõi {app_id} / {a.run} (đang có epoch {seen['epoch']} ở máy)")
    while True:
        try:
            ep = sync(a, mirror, seen)
            info = app_info(app_id)
            write_state(phase="modal", app_id=app_id, epoch=ep, stopped_at=(info or {}).get("stopped_at"))
            stopped = bool(info and info.get("stopped_at"))
            stale = time.time() - seen["t_change"] > a.stale_min * 60
            if ep >= a.epochs:
                log(f"Modal đã xong {ep} epoch → không cần chuyển giao")
                return
            if a.once or stopped or stale:
                if stopped or stale:
                    log(f"Modal dừng ({'stopped_at=' + str(info.get('stopped_at')) if stopped else 'không có epoch mới'}) "
                        f"ở epoch {ep} → thử tải lần cuối rồi chuyển sang Kaggle")
                    sync(a, mirror, seen)
                if a.once and not (stopped or stale):
                    if a.prepare_only:
                        handoff(a, mirror)
                    return
                ok = handoff(a, mirror)
                log("CHUYỂN GIAO XONG" if ok else "chuyển giao thất bại – xem log, làm tay theo README")
                return
        except Exception as e:  # noqa: BLE001 – chạy qua đêm, không được chết vì lỗi tạm thời
            log(f"lỗi tạm thời: {type(e).__name__}: {e}")
        time.sleep(a.poll)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description="Modal → Kaggle: theo dõi và tự chuyển giao")
    p.add_argument("--app-id", default="auto", help="ap-... hoặc auto (app posformer-v2 đang chạy mới nhất)")
    p.add_argument("--run", required=True)
    p.add_argument("--user", required=True)
    p.add_argument("--data-dataset", required=True)
    p.add_argument("--args", default="")
    p.add_argument("--volume", default="posformer-v2-runs")
    p.add_argument("--epochs", type=int, default=90)
    p.add_argument("--poll", type=int, default=180)
    p.add_argument("--stale-min", type=float, default=45)
    p.add_argument("--margin-h", type=float, default=0.5, help="biên an toàn so với quota Kaggle còn lại")
    p.add_argument("--min-quota-h", type=float, default=1.0)
    p.add_argument("--max-session-h", type=float, default=2.5,
                   help="giờ tối đa mỗi phiên Kaggle (output chỉ tải được khi phiên xong → phiên ngắn, đổi nơi train nhanh)")
    p.add_argument("--kaggle-poll", type=int, default=300, help="giây giữa hai lần kiểm tra phiên Kaggle")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--once", action="store_true")
    p.add_argument("--ddp", action="store_true", help="kernel Kaggle train trên mọi GPU của máy (2 × T4)")
    p.add_argument("--follow-kaggle", action="store_true", help="bỏ qua Modal, chỉ theo dõi chuỗi kernel Kaggle")
    a = p.parse_args()
    if a.follow_kaggle:
        kslug = f"posformer-v2-{a.run}-cont".replace("_", "-").lower()
        ref = f"{a.user}/posformer-v2-ckpt-{a.run}".replace("_", "-").lower()
        log(f"theo dõi kernel {a.user}/{kslug} (args: {a.args!r}, ddp={a.ddp})")
        nxt = follow_kaggle(a, kslug, ref)
        if nxt:
            watch_modal(a, nxt)
        return
    app_id = a.app_id
    if app_id == "auto":
        log(f"chờ app Modal {APP_NAME} đang chạy ...")
        while True:
            app = active_app()
            if app:
                app_id = app["app_id"]
                break
            time.sleep(60)
    watch_modal(a, app_id)


if __name__ == "__main__":
    main()
