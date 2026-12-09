# Kaggle runner (sinh tự động bởi scripts/kaggle/make_kernel.py — không sửa tay).
import base64
import io
import json
import os
import shlex
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path

CODE_B64 = "__CODE_B64__"
CMDS = json.loads(r"""__CMDS_JSON__""")

WORK = Path("/kaggle/working")
CODE = Path("/tmp/hmer/code")
OUT = WORK / "outputs"


def find_data() -> Path:
    """Tìm thư mục chứa train/caption.txt trong /kaggle/input; nếu chỉ có data.zip thì giải nén."""
    for p in Path("/kaggle/input").rglob("caption.txt"):
        if p.parent.name == "train":
            return p.parent.parent
    for z in Path("/kaggle/input").rglob("data.zip"):
        dst = Path("/tmp/hmer/crohme_zip")
        if not dst.exists():
            with zipfile.ZipFile(z) as f:
                f.extractall(dst)
        for p in dst.rglob("caption.txt"):
            if p.parent.name == "train":
                return p.parent.parent
    raise FileNotFoundError("Không tìm thấy dữ liệu CROHME trong /kaggle/input")


def restore_previous_outputs() -> None:
    """Resume qua nhiều phiên: output của kernel phiên trước (gắn làm kernel source) được chép về
    /kaggle/working/outputs/<run>/ để `--resume auto` tìm thấy last.pt."""
    import shutil

    for last in Path("/kaggle/input").rglob("last.pt"):
        run_dir = last.parent
        if run_dir.parent.name != "outputs":
            continue
        dst = OUT / run_dir.name
        if dst.exists():
            continue
        # Chỉ chép checkpoint cần để resume + log; bỏ epochXXX.pt cũ cho nhẹ output.
        dst.mkdir(parents=True)
        for f in run_dir.iterdir():
            if f.is_file() and not (f.name.startswith("epoch") and f.suffix == ".pt"):
                shutil.copy2(f, dst / f.name)
            elif f.is_dir():
                shutil.copytree(f, dst / f.name)
        print(f"Khôi phục {run_dir} → {dst}", flush=True)


def main() -> None:
    CODE.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE_B64)), mode="r:gz") as tar:
        tar.extractall(CODE)
    data = find_data()
    OUT.mkdir(parents=True, exist_ok=True)
    restore_previous_outputs()
    print("DATA =", data, flush=True)
    subprocess.run(["nvidia-smi"], check=False)
    subprocess.run([sys.executable, "-c", "import torch,cv2,yaml;print('torch',torch.__version__,'cuda',torch.version.cuda)"], check=False)
    env = dict(os.environ, PYTHONUNBUFFERED="1", CUDA_VISIBLE_DEVICES=os.environ.get("HMER_GPUS", "0"))
    for cmd in CMDS:
        cmd = cmd.replace("{OUT}", str(OUT)).replace("{DATA}", str(data))
        if "--config" in cmd:  # mọi lệnh dùng config → trỏ data.root tới dữ liệu trên Kaggle
            cmd += f" data.root={data}"
        print(f"\n===== RUN: {cmd}", flush=True)
        t = time.time()
        r = subprocess.run(shlex.split(cmd), cwd=CODE, env=env)
        print(f"===== EXIT {r.returncode} sau {(time.time() - t) / 60:.1f} phút", flush=True)
        if r.returncode != 0:
            sys.exit(r.returncode)


main()
