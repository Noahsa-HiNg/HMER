#!/usr/bin/env python3
"""Fetch, normalize, filter, and curate extra HMER candidate samples from Hugging Face."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

ROOT_DIR = Path("/home/hieu/personal/semeter7/machinelearning/HMER")
DICT_PATH = ROOT_DIR / "configs" / "dictionary.txt"
OUT_DIR = ROOT_DIR / "data" / "extra_candidates"
IMAGES_DIR = OUT_DIR / "images"

TARGET_TOKENS = [
    "o", "\\}", "\\{", "\\prime", "P", "l", "X", "S", "V",
    "\\sigma", "\\gamma", "C", "r", ".", "|", "c", "z", "n",
    "\\ldots", "\\cdots", "]", "Y", "p", ","
]
TARGET_SET = set(TARGET_TOKENS)

TOKEN_RE = re.compile(r"\\[a-zA-Z]+|\\[^a-zA-Z\s]|\S")


def load_dictionary(path: Path) -> set[str]:
    with path.open("r", encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def normalize_latex(raw: str) -> str:
    s = raw.strip()
    # Normalize \operatorname{fn} -> \fn for supported dictionary functions
    for fn in ("sin", "cos", "tan", "log", "lim"):
        s = re.sub(rf"\\operatorname\s*\{{\s*{fn}\s*\}}", rf"\\{fn}", s)

    # Normalize \left / \right delimiters
    s = re.sub(r"\\left\s*\.", "", s)
    s = re.sub(r"\\right\s*\.", "", s)
    s = re.sub(r"\\left\s*([\(\[\|])", r"\1", s)
    s = re.sub(r"\\right\s*([\)\]\|])", r"\1", s)
    s = re.sub(r"\\left\s*\\\{", r"\\{", s)
    s = re.sub(r"\\right\s*\\\}", r"\\}", s)

    # Standard brace/bar/relation/arrow aliases
    s = s.replace("\\lbrace", "\\{").replace("\\rbrace", "\\}")
    s = s.replace("\\lvert", "|").replace("\\rvert", "|").replace("\\vert", "|")
    s = re.sub(r"\\le(?![a-zA-Z])", r"\\leq", s)
    s = re.sub(r"\\ge(?![a-zA-Z])", r"\\geq", s)
    s = re.sub(r"\\ne(?![a-zA-Z])", r"\\neq", s)
    s = re.sub(r"\\to(?![a-zA-Z])", r"\\rightarrow", s)

    # Apostrophe -> \prime
    s = s.replace("'", " \\prime ")
    return s


def tokenize_and_validate(raw_latex: str, vocab: set[str]) -> list[str] | None:
    if not raw_latex or not raw_latex.strip():
        return None
    norm = normalize_latex(raw_latex)
    tokens = TOKEN_RE.findall(norm)
    if not (3 <= len(tokens) <= 100):
        return None
    if not all(tok in vocab for tok in tokens):
        return None
    return tokens


def fetch_json(url: str, retries: int = 3) -> dict:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "HMER-DataCurator/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as e:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
    return {}


def download_image(url: str, dest: Path, retries: int = 3) -> bool:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "HMER-DataCurator/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            dest.write_bytes(data)
            return True
        except Exception:
            if attempt == retries - 1:
                return False
            time.sleep(1.0)
    return False


def main() -> None:
    vocab = load_dictionary(DICT_PATH)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    # Define batches across 3 public Hugging Face datasets
    batches: list[tuple[str, str, int, int]] = []
    # 1. deepcopy/MathWriting-human (229,864 train rows) -> 12 batches x 100 = 1,200 rows
    for offset in range(0, 180000, 15000):
        batches.append(("deepcopy/MathWriting-human", "train", offset, 100))
    # 2. andito/mathwriting-google (632,301 train rows) -> 6 batches x 100 = 600 rows
    for offset in [100000, 200000, 300000, 400000, 500000, 600000]:
        batches.append(("andito/mathwriting-google", "train", offset, 100))
    # 3. VLM-Perception/HME100k-400 (400 train rows) -> 4 batches x 100 = 400 rows
    for offset in [0, 100, 200, 300]:
        batches.append(("VLM-Perception/HME100k-400", "train", offset, 100))

    total_scanned = 0
    total_valid = 0
    total_matched = 0
    source_stats: dict[str, dict[str, int]] = {}
    token_coverage: Counter[str] = Counter()
    seen_expressions: set[str] = set()
    candidates: list[dict] = []

    for dataset, split, offset, length in batches:
        if dataset not in source_stats:
            source_stats[dataset] = {"scanned": 0, "valid": 0, "matched_target": 0}
        url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset={urllib.parse.quote(dataset, safe='/')}"
            f"&config=default&split={split}&offset={offset}&length={length}"
        )
        try:
            data = fetch_json(url)
        except Exception as e:
            print(f"[WARN] Failed batch {dataset} offset={offset}: {e}")
            continue

        rows = data.get("rows", [])
        for idx_in_batch, item in enumerate(rows):
            row = item.get("row", {})
            row_idx = item.get("row_idx", offset + idx_in_batch)
            total_scanned += 1
            source_stats[dataset]["scanned"] += 1

            # Extract raw_latex, sample_id, image_url depending on dataset schema
            if dataset == "deepcopy/MathWriting-human":
                raw_latex = row.get("latex", "")
                sample_id = str(row.get("sample_id") or f"mw_human_{row_idx}")
                img_obj = row.get("image")
                image_url = img_obj.get("src") if isinstance(img_obj, dict) else None
            elif dataset == "andito/mathwriting-google":
                raw_latex = row.get("normalized_label") or row.get("label") or ""
                sample_id = str(row.get("sample_id") or f"mw_google_{row_idx}")
                img_obj = row.get("image")
                image_url = img_obj.get("src") if isinstance(img_obj, dict) else None
            else:  # VLM-Perception/HME100k-400
                raw_latex = row.get("answer", "")
                meta = row.get("meta_info") or {}
                sample_id = str(meta.get("id") or f"hme100k_{row_idx}")
                img_obj = row.get("image")
                image_url = img_obj.get("src") if isinstance(img_obj, dict) else None

            tokens = tokenize_and_validate(raw_latex, vocab)
            if tokens is None:
                continue

            total_valid += 1
            source_stats[dataset]["valid"] += 1

            matched_targets = sorted(set(tokens) & TARGET_SET)
            if not matched_targets:
                continue

            norm_str = " ".join(tokens)
            if norm_str in seen_expressions:
                continue
            seen_expressions.add(norm_str)

            total_matched += 1
            source_stats[dataset]["matched_target"] += 1
            for t in matched_targets:
                token_coverage[t] += 1

            candidates.append(
                {
                    "source": dataset,
                    "split": split,
                    "row_idx": row_idx,
                    "id": sample_id,
                    "raw_latex": raw_latex,
                    "normalized_tokens": norm_str,
                    "num_tokens": len(tokens),
                    "matched_target_tokens": matched_targets,
                    "image_url": image_url,
                    "local_image": None,
                }
            )

    # Select ~25-30 diverse representative images covering as many target tokens as possible
    # Greedy set-cover selection first, then fill up to 30
    selected_indices: list[int] = []
    covered_tokens: set[str] = set()
    remaining = set(range(len(candidates)))

    while remaining and len(selected_indices) < 30:
        best_idx = None
        best_gain = -1
        for i in remaining:
            if not candidates[i].get("image_url"):
                continue
            gain = len(set(candidates[i]["matched_target_tokens"]) - covered_tokens)
            if gain > best_gain:
                best_gain = gain
                best_idx = i
        if best_idx is None or (best_gain == 0 and len(selected_indices) >= 24):
            break
        selected_indices.append(best_idx)
        remaining.remove(best_idx)
        covered_tokens.update(candidates[best_idx]["matched_target_tokens"])

    downloaded_count = 0
    for rank, idx in enumerate(selected_indices):
        cand = candidates[idx]
        url = cand["image_url"]
        if not url:
            continue
        safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", cand["id"])[:40]
        img_name = f"{rank:02d}_{safe_id}.jpg"
        img_path = IMAGES_DIR / img_name
        if download_image(url, img_path):
            cand["local_image"] = f"data/extra_candidates/images/{img_name}"
            downloaded_count += 1

    # Write samples.jsonl
    samples_path = OUT_DIR / "samples.jsonl"
    with samples_path.open("w", encoding="utf-8") as f:
        for cand in candidates:
            f.write(json.dumps(cand, ensure_ascii=False) + "\n")

    # Build summary.json
    coverage_full = {tok: int(token_coverage.get(tok, 0)) for tok in TARGET_TOKENS}
    summary = {
        "total_scanned": total_scanned,
        "total_valid_dict_and_length": total_valid,
        "total_matched_target_tokens_unique": total_matched,
        "downloaded_sample_images": downloaded_count,
        "images_covered_target_tokens": sorted(covered_tokens),
        "source_breakdown": source_stats,
        "target_token_coverage": coverage_full,
        "uncovered_target_tokens": [t for t in TARGET_TOKENS if coverage_full[t] == 0],
    }
    summary_path = OUT_DIR / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
