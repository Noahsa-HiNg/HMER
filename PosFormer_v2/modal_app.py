"""Chạy PosFormer_v2 trên Modal (GPU mặc định A100). Không dùng dữ liệu / checkpoint nào của nhóm cũ.

Chạy từ thư mục HMER/ (cần `pip install modal` + `modal setup`, đã làm):

  1) Đưa dữ liệu lên Volume (một lần cho mỗi tài khoản; KHÔNG dùng GPU):
       modal run PosFormer_v2/modal_app.py --mode upload
     → nén data/crohme/{train,2014,2016,2019} + data/mathwriting_4k + data/mathwriting_2k thành 1 file .tar.gz
       (mặc định chỉ train thêm mathwriting_4k; chọn tập khác bằng --extra <tên> ..., tên trần = thư mục cạnh crohme/).
  2) Thử pipeline trên GPU (~5 phút): train 2 epoch × 60 bước, epoch 2 chạy ở container MỚI và phải
     resume từ last.pt trên Volume (kiểm tra luôn đường phục hồi khi bị preempt):
       modal run PosFormer_v2/modal_app.py --mode smoke
  3) Đo tốc độ fp32 / tf32 / bf16 để chọn GPU + precision (~4 phút mỗi GPU):
       modal run PosFormer_v2/modal_app.py --mode bench [--gpu L4]
  4) Train thật (chạy nền, tắt máy vẫn chạy; bị preempt / lỗi → Modal chạy lại, tự resume last.pt):
       modal run --detach PosFormer_v2/modal_app.py --mode train --run m1_mw4k
       modal run --detach PosFormer_v2/modal_app.py --mode train --run m1_mw4k --args="--precision tf32"
       modal run --detach PosFormer_v2/modal_app.py --mode train --run m0_crohme --args="--extra"   # chỉ CROHME
     Fine-tune từ best.pt của run khác (chỉ nạp trọng số; optimizer / lịch LR mới), 6K MathWriting:
       modal run --detach PosFormer_v2/modal_app.py --mode train --run m1_mw6k --args="--precision tf32 \
           --init-from /vol_runs/m1_mw4k/best.pt --extra mathwriting_4k mathwriting_2k --epochs 14 --lr 0.02 \
           --milestones 8 --set eval.every_n_epochs=1"
     Xong lịch train sẽ tự đánh giá best.pt trên CROHME 2014/2016/2019 (→ <run>/final_eval/).
  5) Đánh giá lại một checkpoint:  modal run PosFormer_v2/modal_app.py --mode eval --run m1_mw4k [--ckpt snap_ep060.pt]

Theo dõi và lấy kết quả:
  modal app logs posformer-v2                                       (hoặc dashboard modal.com)
  modal volume ls posformer-v2-runs /m1_mw4k
  modal volume get posformer-v2-runs /m1_mw4k/log.csv outputs/modal/m1_mw4k/
  modal volume get posformer-v2-runs /m1_mw4k outputs/modal/          (cả thư mục, gồm last.pt để resume)

Đổi tài khoản Modal / chuyển từ Kaggle về Modal (MỘT lệnh, sau khi đăng nhập tài khoản mới):
  modal token new                      # đăng nhập tài khoản mới (hoặc: modal profile activate <tên>)
  modal run --detach PosFormer_v2/modal_app.py --mode continue --run m1_mw4k \
      --args="--precision tf32 --set eval.ajs_start_epoch=20 --set aug.rotate_blur.p=0.2"
  `continue`:
    - không chạy nếu phiên Kaggle còn đang train (đọc outputs/handoff/state.json do watcher ghi;
      output Kaggle chỉ tải được khi phiên đã xong);
    - lấy checkpoint MỚI NHẤT ở máy: outputs/kaggle/<run>/<run>/ hoặc outputs/modal/<run>/ (hoặc --src <thư mục>);
    - Volume dữ liệu trống thì tải dữ liệu lên;
    - tải checkpoint lên Volume runs (không ghi đè nếu Volume đã có epoch mới hơn);
    - train tiếp (resume last.pt). Watcher (scripts/handoff_modal_to_kaggle.py) tự nhận app mới.

GPU: --gpu A100 | A100-80GB | L40S | A10G | L4 | T4 | H100 ... (hoặc biến môi trường PFV2_GPU).
"""
from __future__ import annotations

import csv
import io
import json
import os
import shlex
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent            # PosFormer_v2/
HMER = HERE.parent
DATA_DIR = HMER / "data"
APP_NAME = "posformer-v2"
GPU = os.environ.get("PFV2_GPU", "A100")
REMOTE = "/root/pfv2"                              # mã nguồn trong container (cwd khi chạy)
DATA_MNT, RUNS_MNT = "/vol_data", "/vol_runs"
DATA_TAR, MANIFEST = "pfv2_data.tar.gz", "pfv2_manifest.json"
LOCAL_DATA = Path("/tmp/pfv2_data")                # giải nén ra đĩa cục bộ của container (đọc nhanh)
CROHME_SPLITS = ("train", "2014", "2016", "2019")
EXTRA_SETS = ("mathwriting_4k",)                     # tập train bổ sung mặc định (--extra trong args ghi đè)
PACK_SETS = ("mathwriting_4k", "mathwriting_2k")     # các tập bổ sung được đóng gói lên Volume

app = modal.App(APP_NAME)
data_vol = modal.Volume.from_name("posformer-v2-data", create_if_missing=True)
runs_vol = modal.Volume.from_name("posformer-v2-runs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    # cùng phiên bản với .venv local (đã chạy toàn bộ test)
    .uv_pip_install("torch==2.15.0", "numpy==2.4.6", "opencv-python-headless==5.1.0.95", "pillow==13.0.0",
                    "pyyaml==6.0.4")
    .env({"PYTHONUNBUFFERED": "1"})
    .add_local_dir(HERE / "posformer_v2", remote_path=f"{REMOTE}/posformer_v2",
                   ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_dir(HERE / "configs", remote_path=f"{REMOTE}/configs")
)

COMMON = dict(image=image, volumes={DATA_MNT: data_vol, RUNS_MNT: runs_vol}, cpu=4.0, memory=16384)


# ---------------------------------------------------------------------------- phía container
def _setup() -> None:
    os.chdir(REMOTE)
    if REMOTE not in sys.path:
        sys.path.insert(0, REMOTE)


def _count_images(d: Path) -> int:
    return sum(1 for p in (d / "img").iterdir() if p.is_file())


def _prepare_data() -> Path:
    """Giải nén dữ liệu từ Volume ra /tmp (một lần mỗi container) và kiểm tra số mẫu theo manifest."""
    import tarfile

    ok = LOCAL_DATA / ".ok"
    if ok.exists():
        return LOCAL_DATA
    tar = Path(DATA_MNT) / DATA_TAR
    if not tar.exists():
        raise FileNotFoundError("Chưa có dữ liệu trên Volume: chạy `modal run PosFormer_v2/modal_app.py --mode upload`")
    t0 = time.time()
    with tarfile.open(tar, "r:gz") as tf:
        tf.extractall(LOCAL_DATA, filter="data")
    manifest = json.loads((Path(DATA_MNT) / MANIFEST).read_text(encoding="utf-8"))
    for rel, n in manifest["counts"].items():
        d = LOCAL_DATA / rel
        n_cap = sum(1 for ln in (d / "caption.txt").read_text(encoding="utf-8").splitlines() if ln.strip())
        n_img = _count_images(d)
        if n_cap != n or n_img != n:
            raise RuntimeError(f"Dữ liệu {rel} lệch manifest: caption {n_cap}, ảnh {n_img}, cần {n}")
    ok.touch()
    print(f"[data] giải nén + kiểm tra xong trong {time.time() - t0:.0f}s: {manifest['counts']}", flush=True)
    return LOCAL_DATA


def _env_info() -> None:
    import torch

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "không có GPU"
    print(f"[env] torch {torch.__version__} | CUDA {torch.version.cuda} | {gpu} | cpu {os.cpu_count()}", flush=True)


def _base_args(data: Path, out: str) -> list[str]:
    return ["--config", "configs/posformer_v2.yaml", "--data-root", str(data / "crohme"),
            "--extra", *[str(data / s) for s in EXTRA_SETS], "--out", out]


@app.function(timeout=24 * 3600, retries=modal.Retries(max_retries=3, initial_delay=30.0, backoff_coefficient=2.0),
              gpu=GPU, **COMMON)
def train_remote(run_name: str, args: list[str], final_eval: bool = True) -> dict:
    """Train (resume tự động từ <run>/last.pt nếu có). Commit Volume sau MỖI epoch."""
    _setup()
    _env_info()
    data = _prepare_data()
    runs_vol.reload()
    from posformer_v2.train import config_from_argv, run

    out = f"{RUNS_MNT}/{run_name}"
    # dừng êm trước giới hạn 24 h của Modal; chạy lại cùng lệnh để train tiếp (resume)
    argv = _base_args(data, out) + ["--resume", "auto", "--set", "train.time_limit_hours=23.3"] + list(args)
    cfg = config_from_argv(argv)
    print(f"[run] {run_name}: {shlex.join(argv)}", flush=True)
    result = run(cfg, on_epoch_end=lambda ep: runs_vol.commit())
    runs_vol.commit()
    if final_eval and result["epochs_done"] >= int(cfg["train"]["epochs"]) and Path(out, "best.pt").exists():
        from posformer_v2 import evaluate

        evaluate.main(["--ckpt", f"{out}/best.pt", "--data-root", str(data / "crohme"),
                       "--out", f"{out}/final_eval"])
        runs_vol.commit()
    return result


@app.function(timeout=4 * 3600, gpu=GPU, **COMMON)
def eval_remote(run_name: str, ckpt: str, args: list[str]) -> dict:
    _setup()
    _env_info()
    data = _prepare_data()
    runs_vol.reload()
    from posformer_v2 import evaluate

    out = f"{RUNS_MNT}/{run_name}/eval_{Path(ckpt).stem}"
    evaluate.main(["--ckpt", f"{RUNS_MNT}/{run_name}/{ckpt}", "--data-root", str(data / "crohme"),
                   "--out", out] + list(args))
    runs_vol.commit()
    return json.loads(Path(out, "summary.json").read_text(encoding="utf-8"))


@app.function(timeout=3600, gpu=GPU, **COMMON)
def bench_remote(args: list[str]) -> list[dict]:
    _setup()
    _env_info()
    data = _prepare_data()
    import torch

    from posformer_v2 import bench

    tag = torch.cuda.get_device_name(0).replace(" ", "_") if torch.cuda.is_available() else "cpu"
    js = f"{RUNS_MNT}/_bench/{tag}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    bench.main(_base_args(data, "/tmp/bench_out") + ["--json", js] + list(args))
    runs_vol.commit()
    return json.loads(Path(js).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------- phía máy local
def _build_data_tar(dst: Path) -> dict:
    """Nén caption.txt + img/ của các tập cần dùng (bỏ symLg, preview...) → .tar.gz + manifest."""
    import tarfile

    counts: dict[str, int] = {}
    sources = [(DATA_DIR / "crohme" / s, f"crohme/{s}") for s in CROHME_SPLITS]
    sources += [(DATA_DIR / s, s) for s in PACK_SETS]
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dst, "w:gz", compresslevel=6) as tf:
        for src, arc in sources:
            cap = src / "caption.txt"
            if not cap.exists():
                raise FileNotFoundError(cap)
            n = sum(1 for ln in cap.read_text(encoding="utf-8").splitlines() if ln.strip())
            if _count_images(src) != n:
                raise RuntimeError(f"{src}: số ảnh khác số dòng caption")
            counts[arc] = n
            tf.add(cap, arcname=f"{arc}/caption.txt")
            tf.add(src / "img", arcname=f"{arc}/img")
            for extra in ("README.md", "provenance.tsv"):   # giữ nguồn gốc + giấy phép MathWriting
                if (src / extra).exists():
                    tf.add(src / extra, arcname=f"{arc}/{extra}")
    return {"counts": counts, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "bytes": dst.stat().st_size}


def _upload() -> None:
    tar = HMER / "outputs" / "_modal_upload" / DATA_TAR
    print(f"[upload] đang nén dữ liệu → {tar}", flush=True)
    manifest = _build_data_tar(tar)
    print(f"[upload] {manifest['bytes'] / 2**20:.1f} MiB, {manifest['counts']}", flush=True)
    with data_vol.batch_upload(force=True) as b:
        b.put_file(str(tar), f"/{DATA_TAR}")
        b.put_file(io.BytesIO(json.dumps(manifest, indent=2).encode("utf-8")), f"/{MANIFEST}")
    print("[upload] xong → Volume posformer-v2-data", flush=True)


STATE = HMER / "outputs" / "handoff" / "state.json"   # do scripts/handoff_modal_to_kaggle.py ghi
HOLD = HMER / "outputs" / "handoff" / "hold_kaggle"    # watcher thấy file này thì không mở phiên Kaggle mới


def _log_epoch(text: str) -> int:
    rows = list(csv.DictReader(io.StringIO(text)))
    return int(rows[-1]["epoch"]) if rows else -1


def _local_epoch(d: Path) -> int:
    """Epoch cuối của một thư mục run ở máy (−1 nếu thiếu last.pt / log.csv)."""
    if not (d / "last.pt").exists() or not (d / "log.csv").exists():
        return -1
    return _log_epoch((d / "log.csv").read_text(encoding="utf-8"))


def _newest_local(run: str) -> Path | None:
    cands = [(_local_epoch(d), str(d)) for d in (HMER / "outputs" / "modal" / run, HMER / "outputs" / "kaggle" / run / run)]
    cands = [c for c in cands if c[0] >= 0]
    return Path(max(cands)[1]) if cands else None


def _kaggle_busy() -> str | None:
    """Phiên Kaggle còn đang train, hoặc vừa dừng mà watcher chưa tải xong output (theo state.json, cập nhật
    ≤ 30 phút trước) → mô tả; ngược lại None."""
    if not STATE.exists():
        return None
    st = json.loads(STATE.read_text(encoding="utf-8"))
    if st.get("phase") != "kaggle" or time.time() - float(st.get("updated", 0)) > 30 * 60:
        return None
    if st.get("status") in ("RUNNING", "QUEUED"):
        return f"{st.get('kernel')} đang {st.get('status')} (cập nhật {st.get('updated_at')})"
    if "epoch" not in st:
        return f"{st.get('kernel')} đã dừng ({st.get('status')}) nhưng watcher chưa tải xong output"
    return None


def _remote_epoch(run: str) -> int:
    """Epoch cuối trong <run>/log.csv trên Volume runs (−1 nếu chưa có)."""
    try:
        data = b"".join(runs_vol.read_file(f"/{run}/log.csv"))
    except Exception:  # noqa: BLE001 – chưa có file / thư mục
        return -1
    return _log_epoch(data.decode("utf-8"))


def _has_data() -> bool:
    try:
        names = {Path(e.path).name for e in data_vol.listdir("/")}
    except Exception:  # noqa: BLE001
        return False
    return DATA_TAR in names and MANIFEST in names


def _seed_run(run: str, src: Path) -> None:
    """Tải thư mục run ở máy lên Volume runs (bỏ snapshot / final_eval / file tạm – không cần để resume)."""
    files = [p for p in sorted(src.rglob("*")) if p.is_file()
             and p.relative_to(src).parts[0] != "final_eval" and not p.name.startswith("snap_ep")
             and p.suffix not in (".tmp", ".part", ".new")]
    with runs_vol.batch_upload(force=True) as b:
        for p in files:
            b.put_file(str(p), f"/{run}/{p.relative_to(src).as_posix()}")
    print(f"[continue] đã tải {len(files)} file từ {src} → Volume posformer-v2-runs/{run}", flush=True)


SMOKE_ARGS = ["--max-steps-per-epoch", "60", "--set", "train.limit_val_samples=40", "--set", "train.log_every=20",
              "--set", "train.snapshot_every=1", "--set", "eval.every_n_epochs=1"]


@app.local_entrypoint()
def main(mode: str = "smoke", run: str = "", args: str = "", gpu: str = "", ckpt: str = "best.pt",
         final_eval: bool = True, src: str = "", force: bool = False) -> None:
    # console Windows (cp1258...) không in được tiếng Việt → ép UTF-8
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    extra = shlex.split(args)

    def pick(fn, **opts):
        if gpu:
            opts["gpu"] = gpu
        return fn.with_options(**opts) if opts else fn

    if mode == "upload":
        _upload()
    elif mode == "smoke":
        # lỗi thì dừng ngay (không retry, đỡ tốn credit); container tắt sau 2 s → lần 2 chạy ở container mới
        smoke = pick(train_remote, retries=0, scaledown_window=2)
        r1 = smoke.remote("_smoke", ["--epochs", "1", "--resume", "none"] + SMOKE_ARGS + extra, False)
        print(f"[smoke] lần 1 (container A): {r1}")
        time.sleep(20)
        r2 = smoke.remote("_smoke", ["--epochs", "2"] + SMOKE_ARGS + extra, False)
        print(f"[smoke] lần 2 (container B, phải resume từ epoch 2): {r2}")
        assert r2["epochs_done"] == 2, r2
    elif mode == "bench":
        for r in pick(bench_remote).remote(extra):
            print(f"{r['device']:>28s} {r['precision']:5s} {r['ms_per_step']:7.1f} ms/bước | epoch ≈ "
                  f"{r['epoch_min']:5.1f} phút | val ≤ {r['eval_min_upper']:4.1f} phút | lịch ≤ "
                  f"{r['total_hours_upper']:5.1f} h | {r['peak_mem_gib']:.1f} GiB")
    elif mode == "train":
        if not run:
            raise SystemExit("cần --run <tên> (thư mục trên Volume posformer-v2-runs)")
        print(pick(train_remote).remote(run, extra, final_eval))
    elif mode == "continue":
        if not run:
            raise SystemExit("cần --run <tên>")
        busy = _kaggle_busy()
        if busy and not force:
            HOLD.parent.mkdir(parents=True, exist_ok=True)
            HOLD.write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")
            raise SystemExit(
                f"Kaggle: {busy}.\n"
                f"→ Đã tạo {HOLD} : watcher sẽ KHÔNG mở phiên Kaggle mới.\n"
                "→ Bấm Cancel phiên Kaggle trên web (output /kaggle/working vẫn được giữ), chờ watcher tải checkpoint về "
                "máy (vài phút, xem outputs/handoff/handoff.log), rồi chạy lại đúng lệnh này.")
        srcdir = Path(src) if src else _newest_local(run)
        if srcdir is None or _local_epoch(srcdir) < 0:
            raise SystemExit(f"không thấy checkpoint của {run} ở máy (outputs/kaggle/{run}/{run} hoặc outputs/modal/{run})")
        ep_local, ep_remote = _local_epoch(srcdir), _remote_epoch(run)
        print(f"[continue] máy: {srcdir} (epoch {ep_local}) | Volume: epoch {ep_remote}", flush=True)
        if ep_remote > ep_local and not force:
            raise SystemExit("Volume đã có epoch mới hơn ở máy → không ghi đè; dùng --mode train để train tiếp từ Volume.")
        if not _has_data():
            _upload()
        if ep_remote != ep_local:
            _seed_run(run, srcdir)
        # app Modal đã chạy → watcher thấy và tự không mở phiên Kaggle → bỏ trạng thái giữ
        HOLD.unlink(missing_ok=True)
        print(pick(train_remote).remote(run, extra, final_eval))
    elif mode == "eval":
        if not run:
            raise SystemExit("cần --run <tên>")
        print(json.dumps(pick(eval_remote).remote(run, ckpt, extra), indent=2, ensure_ascii=False))
    else:
        raise SystemExit(f"--mode không hợp lệ: {mode} (upload | smoke | bench | train | continue | eval)")
