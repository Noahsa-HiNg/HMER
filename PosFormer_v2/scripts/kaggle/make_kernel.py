"""Đóng gói một kernel Kaggle (script) chạy PosFormer_v2: nhúng mã nguồn vào run.py + kernel-metadata.json.

Dữ liệu: dataset private chứa pfv2_data.tar.gz + pfv2_manifest.json (xem README – mục Kaggle).
Nối tiếp (resume): run.py tìm <run>/last.pt trong /kaggle/input (output phiên Kaggle trước khi dùng
--self-source, hoặc dataset checkpoint tải từ Modal khi dùng --ckpt-dataset), chép sang
/kaggle/working/<run>/ rồi train với --resume auto. Checkpoint chọn theo epoch lớn nhất.

  python scripts/kaggle/make_kernel.py --user <kaggle-user> --slug posformer-v2-m1 --run m1_mw4k \
      --data-dataset <kaggle-user>/posformer-v2-data --build-dir ../outputs/_kaggle/m1
  kaggle kernels push -p ../outputs/_kaggle/m1 --accelerator NvidiaTeslaT4
  kaggle kernels status <kaggle-user>/posformer-v2-m1 ; kaggle kernels logs <kaggle-user>/posformer-v2-m1
  kaggle kernels output <kaggle-user>/posformer-v2-m1 -p ../outputs/kaggle/m1
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # PosFormer_v2/

RUNNER = r'''"""PosFormer_v2 – script kernel Kaggle. SINH TỰ ĐỘNG bởi scripts/kaggle/make_kernel.py, đừng sửa tay."""
import base64, io, json, os, re, shutil, subprocess, sys, tarfile, time, zipfile
from pathlib import Path

CFG = json.loads(r"""__CFG__""")
CODE_ZIP = base64.b64decode("__CODE__")
# biến môi trường PFV2_* chỉ để chạy thử ở máy local
INP = Path(os.environ.get("PFV2_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("PFV2_WORK", "/kaggle/working"))
SRC = Path(os.environ.get("PFV2_SRC", "/tmp/pfv2"))
DATA = Path(os.environ.get("PFV2_DATA", "/tmp/pfv2_data"))
OUT = WORK / CFG["run"]
T0 = time.time()


def log(msg):
    print(f"[kaggle {time.time() - T0:6.0f}s] {msg}", flush=True)


def unpack_code():
    shutil.rmtree(SRC, ignore_errors=True)
    zipfile.ZipFile(io.BytesIO(CODE_ZIP)).extractall(SRC)


def find_data():
    # pfv2_data.bin = cùng file .tar.gz nhưng đổi đuôi để Kaggle KHÔNG tự giải nén (đọc 14k file nhỏ từ
    # /kaggle/input qua mạng mất ~20 phút; giải nén một file ra /tmp chỉ ~10 giây)
    tars = sorted(INP.rglob("pfv2_data.bin")) + sorted(INP.rglob("pfv2_data.tar.gz"))
    if tars:
        DATA.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tars[0], "r:gz") as tf:
            try:
                tf.extractall(DATA, filter="data")
            except TypeError:  # Python cũ không có filter (archive do chính ta tạo)
                tf.extractall(DATA)
        root = DATA
    else:  # Kaggle đã tự giải nén
        caps = sorted(INP.rglob("crohme/train/caption.txt"))
        if not caps:
            raise FileNotFoundError("không thấy pfv2_data.tar.gz hay crohme/train/caption.txt trong /kaggle/input")
        root = caps[0].parents[2]
    mans = sorted(INP.rglob("pfv2_manifest.json"))
    if mans:
        counts = json.loads(mans[0].read_text(encoding="utf-8"))["counts"]
        for rel, n in counts.items():
            d = root / rel
            n_img = sum(1 for p in (d / "img").iterdir() if p.is_file())
            n_cap = sum(1 for ln in (d / "caption.txt").read_text(encoding="utf-8").splitlines() if ln.strip())
            if n_img != n or n_cap != n:
                raise RuntimeError(f"dữ liệu {rel} lệch manifest: ảnh {n_img}, caption {n_cap}, cần {n}")
        log(f"dữ liệu OK ({root}): {counts}")
    return root


def ckpt_epoch(p):
    """Số epoch đã xong nếu last.pt thuộc đúng run này (theo `out` ghi trong checkpoint), ngược lại -1."""
    import torch
    try:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        name = re.split(r"[\\/]", str(ck["config"]["out"]).rstrip("/\\"))[-1]
        return int(ck["state"]["epoch"]) if name == CFG["run"] else -1
    except Exception as e:  # noqa: BLE001
        log(f"bỏ qua {p}: {type(e).__name__}: {e}")
        return -1


def restore_previous():
    """Chép thư mục của lần chạy trước (epoch lớn nhất) sang /kaggle/working/<run> để train tiếp.
    Nguồn: output phiên Kaggle trước (kernel_sources) hoặc dataset chứa last.pt tải từ Modal."""
    if (OUT / "last.pt").exists():
        return
    cands = [(ckpt_epoch(p), p) for p in INP.rglob("last.pt")]
    cands = [c for c in cands if c[0] >= 0]
    if not cands:
        log("không có checkpoint cũ → train từ đầu")
        return
    ep, src = max(cands, key=lambda c: c[0])
    OUT.mkdir(parents=True, exist_ok=True)
    for p in src.parent.rglob("*"):
        rel = p.relative_to(src.parent)
        if p.is_dir() or p.name.startswith("snap_ep") or p.suffix == ".tmp" or rel.parts[0] == "final_eval":
            continue
        (OUT / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, OUT / rel)
    log(f"nối tiếp từ {src} (đã xong {ep} epoch)")


def n_gpus():
    try:
        import torch
        return torch.cuda.device_count()
    except Exception:  # noqa: BLE001
        return 0


def train_cmd(root, hours, n):
    """n ≥ 2: torchrun, mỗi batch 8 ảnh chia cho n GPU (phép toán như 1 GPU, xem posformer_v2/distributed.py)."""
    launch = [sys.executable, "-u", "-m", "posformer_v2.train"]
    if n >= 2:
        launch = [sys.executable, "-u", "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={n}",
                  "-m", "posformer_v2.train"]
    return launch + ["--config", "configs/posformer_v2.yaml",
                     "--data-root", str(root / "crohme"), "--extra", *[str(root / s) for s in CFG["extra_sets"]],
                     "--out", str(OUT), "--resume", "auto", "--set", f"train.time_limit_hours={hours}"] + CFG["args"]


def main():
    try:
        subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=False)
    except FileNotFoundError:
        log("không có nvidia-smi")
    unpack_code()
    root = find_data()
    restore_previous()
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    n = n_gpus() if CFG.get("ddp") else 1
    cmd = train_cmd(root, CFG["time_limit"], n)
    log(f"chạy ({n} GPU): " + " ".join(cmd))
    r = subprocess.run(cmd, cwd=SRC, env=env)
    if r.returncode != 0 and n >= 2:
        # nhiều GPU lỗi (NCCL, …) → chạy tiếp 1 GPU từ last.pt với thời gian còn lại
        left = round(CFG["time_limit"] - (time.time() - T0) / 3600, 2)
        log(f"train {n} GPU lỗi (rc={r.returncode}) → chạy lại 1 GPU, còn {left} h")
        if left > 0.3:
            r = subprocess.run(train_cmd(root, left, 1), cwd=SRC, env=env)
    if r.returncode != 0:
        raise SystemExit(f"train lỗi rc={r.returncode}")
    import yaml
    total = int(yaml.safe_load((OUT / "config.yaml").read_text(encoding="utf-8"))["train"]["epochs"])
    res = json.loads((OUT / "result.json").read_text(encoding="utf-8"))
    log(f"kết quả: {res} / {total} epoch")
    if CFG["final_eval"] and res["epochs_done"] >= total and (OUT / "best.pt").exists():
        subprocess.run([sys.executable, "-u", "-m", "posformer_v2.evaluate", "--ckpt", str(OUT / "best.pt"),
                        "--data-root", str(root / "crohme"), "--out", str(OUT / "final_eval")], cwd=SRC, check=True)
    for p in OUT.rglob("*.tmp"):
        p.unlink()
    log("xong")


main()
'''


def code_zip_b64() -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for sub in ("posformer_v2", "configs"):
            for p in sorted((ROOT / sub).rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
                    zf.write(p, p.relative_to(ROOT).as_posix())
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main(argv: list[str] | None = None) -> None:
    import sys

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description="Tạo thư mục kernel Kaggle cho PosFormer_v2")
    p.add_argument("--user", required=True, help="username Kaggle (chủ kernel / dataset)")
    p.add_argument("--slug", required=True, help="tên kernel, ví dụ posformer-v2-m1")
    p.add_argument("--run", required=True, help="tên thư mục run trong /kaggle/working (khớp tên trên Modal)")
    p.add_argument("--data-dataset", required=True, help="<user>/<dataset> chứa pfv2_data.tar.gz")
    p.add_argument("--ckpt-dataset", action="append", default=[], help="dataset chứa <run>/last.pt (ví dụ tải từ Modal)")
    p.add_argument("--self-source", action="store_true", help="nạp output phiên trước của chính kernel này để resume")
    p.add_argument("--kernel-source", action="append", default=[], help="nạp output của kernel khác (<user>/<slug>)")
    p.add_argument("--ddp", action="store_true", help="máy có ≥ 2 GPU thì train trên tất cả (torchrun, chia batch)")
    p.add_argument("--extra-sets", nargs="*", default=["mathwriting_4k"], help="tập train bổ sung trong gói dữ liệu")
    p.add_argument("--args", default="", help="đối số thêm cho posformer_v2.train, ví dụ \"--set eval.ajs_start_epoch=20\"")
    p.add_argument("--time-limit", type=float, default=11.3, help="giờ; Kaggle cắt phiên ở 12 h")
    p.add_argument("--no-final-eval", action="store_true")
    p.add_argument("--internet", action="store_true")
    p.add_argument("--cpu", action="store_true", help="kernel không GPU (kiểm thử rẻ, không tốn quota GPU)")
    p.add_argument("--build-dir", required=True)
    a = p.parse_args(argv)

    import shlex

    cfg = {"run": a.run, "args": shlex.split(a.args), "time_limit": a.time_limit, "final_eval": not a.no_final_eval,
           "extra_sets": a.extra_sets, "ddp": bool(a.ddp)}
    out = Path(a.build_dir)
    out.mkdir(parents=True, exist_ok=True)
    script = RUNNER.replace("__CFG__", json.dumps(cfg, ensure_ascii=False)).replace("__CODE__", code_zip_b64())
    (out / "run.py").write_text(script, encoding="utf-8")
    meta = {
        "id": f"{a.user}/{a.slug}", "title": a.slug, "code_file": "run.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": not a.cpu, "enable_tpu": False,
        "enable_internet": bool(a.internet), "dataset_sources": [a.data_dataset, *a.ckpt_dataset],
        "competition_sources": [], "kernel_sources": ([f"{a.user}/{a.slug}"] if a.self_source else []) + a.kernel_source,
        "model_sources": [],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"→ {out} (run.py {len(script) / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
