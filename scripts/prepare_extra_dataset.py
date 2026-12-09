#!/usr/bin/env python3
"""Prepare CROHME-style extra training dataset (images + caption.txt) from curated candidates."""

from __future__ import annotations

import io
import json
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.fetch_extra_candidates import (  # noqa: E402
    DICT_PATH,
    TARGET_SET,
    fetch_json,
    load_dictionary,
    tokenize_and_validate,
)
from src.inference import preprocess  # noqa: E402

OUT_DIR = ROOT_DIR / "data" / "extra_train"
IMG_DIR = OUT_DIR / "img"
CAND_FILE = ROOT_DIR / "data" / "extra_candidates" / "samples.jsonl"


def gather_candidates(target_count: int = 1600) -> list[dict]:
    vocab = load_dictionary(DICT_PATH)
    records: list[dict] = []
    seen_ids: set[str] = set()

    if CAND_FILE.exists():
        for line in CAND_FILE.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("image_url") and r["id"] not in seen_ids:
                seen_ids.add(r["id"])
                records.append(r)

    sources = [
        ("deepcopy/MathWriting-human", "default", "train", "image", "latex", 1200, 3600),
        ("andito/mathwriting-google", "default", "train", "image", "latex", 600, 2400),
        ("VLM-Perception/HME100k-400", "default", "train", "image", "latex", 400, 400),
    ]
    for dataset, config, split, img_key, txt_key, start_off, end_off in sources:
        if len(records) >= target_count:
            break
        for off in range(start_off, end_off, 100):
            if len(records) >= target_count:
                break
            url = (
                f"https://datasets-server.huggingface.co/rows?"
                f"dataset={dataset}&config={config}&split={split}&offset={off}&length=100"
            )
            try:
                data = fetch_json(url)
            except Exception as e:
                print(f"[WARN] fetch failed {dataset}@{off}: {e}", flush=True)
                continue
            rows = data.get("rows", [])
            if not rows:
                break
            for item in rows:
                row = item.get("row", {})
                raw = row.get(txt_key) or ""
                toks = tokenize_and_validate(raw, vocab)
                if not toks:
                    continue
                matched = sorted(set(toks) & TARGET_SET)
                if not matched:
                    continue
                img_obj = row.get(img_key)
                img_url = img_obj.get("src") if isinstance(img_obj, dict) else None
                if not img_url:
                    continue
                rid = f"{dataset.split('/')[-1]}_{off + item.get('row_idx', 0)}"
                if rid in seen_ids:
                    continue
                seen_ids.add(rid)
                records.append(
                    {
                        "source": dataset,
                        "id": rid,
                        "raw_latex": raw,
                        "normalized_tokens": " ".join(toks),
                        "matched_target_tokens": matched,
                        "image_url": img_url,
                    }
                )
            time.sleep(0.1)
    return records[:target_count]


def process_one(rec: dict) -> tuple[str, str, list[str]] | None:
    rid = rec["id"].replace("/", "_")
    dst = IMG_DIR / f"{rid}.png"
    if dst.exists():
        return rid, rec["normalized_tokens"], rec["matched_target_tokens"]
    try:
        req = urllib.request.Request(rec["image_url"], headers={"User-Agent": "HMER-DataPrep/1.0"})
        with urllib.request.urlopen(req, timeout=25) as resp:
            raw_bytes = resp.read()
        im = Image.open(io.BytesIO(raw_bytes))
        crohme_arr = preprocess(im, remove_grid=("HME100k" in rec.get("source", "")))
        h, w = crohme_arr.shape
        if h < 16 or w < 16:
            return None
        Image.fromarray(crohme_arr).save(dst)
        return rid, rec["normalized_tokens"], rec["matched_target_tokens"]
    except Exception:
        return None


def main() -> None:
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cands = gather_candidates(target_count=1600)
    print(f"Candidates gathered: {len(cands)} in {time.time() - t0:.1f}s", flush=True)

    ok_rows: list[tuple[str, str]] = []
    cov: Counter = Counter()
    with ThreadPoolExecutor(max_workers=16) as pool:
        futs = [pool.submit(process_one, r) for r in cands]
        for i, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            if res is not None:
                rid, toks, matched = res
                ok_rows.append((rid, toks))
                for t in matched:
                    cov[t] += 1
            if i % 200 == 0 or i == len(futs):
                print(f"Processed {i}/{len(futs)} -> valid={len(ok_rows)}", flush=True)

    cap_path = OUT_DIR / "caption.txt"
    with cap_path.open("w", encoding="utf-8") as f:
        for rid, toks in ok_rows:
            f.write(f"{rid}\t{toks}\n")

    summary = {
        "total_candidates": len(cands),
        "total_preprocessed_ok": len(ok_rows),
        "target_token_coverage": dict(cov.most_common()),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("DONE:", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
