"""Đóng gói dữ liệu cho GPU cloud (Modal / Kaggle): một file .tar.gz + manifest đếm số mẫu.

Gồm caption.txt + img/ của data/crohme/{train,2014,2016,2019} và các tập train bổ sung
(mặc định data/mathwriting_4k + data/mathwriting_2k, kèm README.md / provenance.tsv để giữ nguồn gốc + giấy phép).

  python scripts/pack_data.py --data ../data --out ../outputs/_kaggle/dataset_data
  → pfv2_data.tar.gz + pfv2_manifest.json (container kiểm tra lại số mẫu sau khi giải nén)
"""
from __future__ import annotations

import argparse
import json
import sys
import tarfile
import time
from pathlib import Path

CROHME_SPLITS = ("train", "2014", "2016", "2019")
DATA_TAR, MANIFEST = "pfv2_data.tar.gz", "pfv2_manifest.json"


def count_images(d: Path) -> int:
    return sum(1 for p in (d / "img").iterdir() if p.is_file())


def build(data_dir: Path, out_dir: Path, extra_sets: list[str]) -> dict:
    counts: dict[str, int] = {}
    sources = [(data_dir / "crohme" / s, f"crohme/{s}") for s in CROHME_SPLITS]
    sources += [(data_dir / s, s) for s in extra_sets]
    out_dir.mkdir(parents=True, exist_ok=True)
    tar = out_dir / DATA_TAR
    with tarfile.open(tar, "w:gz", compresslevel=6) as tf:
        for src, arc in sources:
            cap = src / "caption.txt"
            n = sum(1 for ln in cap.read_text(encoding="utf-8").splitlines() if ln.strip())
            if count_images(src) != n:
                raise RuntimeError(f"{src}: số ảnh khác số dòng caption")
            counts[arc] = n
            tf.add(cap, arcname=f"{arc}/caption.txt")
            tf.add(src / "img", arcname=f"{arc}/img")
            for extra in ("README.md", "provenance.tsv"):
                if (src / extra).exists():
                    tf.add(src / extra, arcname=f"{arc}/{extra}")
    manifest = {"counts": counts, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "bytes": tar.stat().st_size}
    (out_dir / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", required=True, help="thư mục data/ (chứa crohme/ và các tập bổ sung)")
    p.add_argument("--out", required=True)
    p.add_argument("--extra-sets", nargs="*", default=["mathwriting_4k", "mathwriting_2k"])
    a = p.parse_args(argv)
    m = build(Path(a.data), Path(a.out), a.extra_sets)
    print(f"→ {Path(a.out) / DATA_TAR}: {m['bytes'] / 2**20:.1f} MiB, {m['counts']}")


if __name__ == "__main__":
    main()
