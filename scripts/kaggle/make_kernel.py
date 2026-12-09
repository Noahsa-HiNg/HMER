"""Đóng gói code thành một Kaggle script kernel (code nhúng dạng tar.gz base64).

Ví dụ:
    python scripts/kaggle/make_kernel.py --slug hmer-e0 --title "HMER E0" \
        --cmd "python -m src.train --config configs/e0_overfit.yaml --out {OUT}/e0" \
        --build-dir /tmp/k && kaggle kernels push -p /tmp/k --accelerator NvidiaTeslaT4

Trong --cmd có thể dùng {OUT} (= /kaggle/working/outputs) và {DATA} (thư mục chứa train/2014/...).
Mọi lệnh được tự động thêm `data.root={DATA}` ở cuối nếu là lệnh src.train/src.evaluate.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = Path(__file__).with_name("runner_template.py")


def pack_code() -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for d in ["src", "configs", "scripts"]:
            for p in sorted((ROOT / d).rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts:
                    tar.add(p, arcname=str(p.relative_to(ROOT)))
    return base64.b64encode(buf.getvalue()).decode()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--cmd", action="append", required=True, help="có thể lặp lại; chạy tuần tự")
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--user", default="noahsatrysomething")
    ap.add_argument("--dataset", action="append", default=None, help="mặc định <user>/crohme-comer")
    ap.add_argument("--kernel-source", action="append", default=[], help="output kernel khác (để resume)")
    args = ap.parse_args()

    out = Path(args.build_dir)
    out.mkdir(parents=True, exist_ok=True)
    script = TEMPLATE.read_text(encoding="utf-8")
    script = script.replace("__CODE_B64__", pack_code()).replace("__CMDS_JSON__", json.dumps(args.cmd))
    (out / "run.py").write_text(script, encoding="utf-8")
    meta = {
        "id": f"{args.user}/{args.slug}",
        "title": args.title,
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "true",
        "dataset_sources": args.dataset or [f"{args.user}/crohme-comer"],
        "competition_sources": [],
        "kernel_sources": args.kernel_source,
        "model_sources": [],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Đã tạo {out}/run.py ({(out / 'run.py').stat().st_size / 1e3:.0f} KB) và kernel-metadata.json")


if __name__ == "__main__":
    main()
