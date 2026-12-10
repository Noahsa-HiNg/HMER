"""Chạy PosFormer trên Modal.

Chuẩn bị (một lần):
    pip install modal && modal setup
    modal volume create crohme-data
    modal volume put crohme-data ./CROHME /CROHME        # thư mục có train/ 2014/ 2016/ 2019/ (mỗi split: img/ + caption.txt)

Chạy:
    modal run modal_app.py --mode smoke                              # thử nhanh (vài phút) để kiểm tra pipeline
    modal run --detach modal_app.py --mode train --run-name posformer     # huấn luyện đầy đủ rồi tự đánh giá
    modal run modal_app.py --mode eval --run-name posformer          # chỉ đánh giá lại checkpoint tốt nhất
    modal run --detach modal_app.py --mode train --run-name comer_baseline --pos-forest 0 --iac 0   # baseline CoMER

Lấy kết quả:
    modal volume ls posformer-out /posformer
    modal volume get posformer-out /posformer ./out_posformer

Đổi GPU:  POSFORMER_GPU=L4 modal run modal_app.py ...     (mặc định A10G; có thể dùng A100, L40S, H100...)
"""
import os
from pathlib import Path
import modal

DATA_DIR, OUT_DIR = "/data", "/out"
GPU = os.environ.get("POSFORMER_GPU", "A100")
_REPO_ROOT = Path(__file__).resolve().parents[1]

app = modal.App("posformer-crohme")
data_vol = modal.Volume.from_name("crohme-data", create_if_missing=True)
out_vol = modal.Volume.from_name("posformer-out", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.4.1", "numpy==1.26.4", "pillow", "kagglehub", "pyyaml", "tqdm", "opencv-python-headless")
    .add_local_python_source("posformer", "forest")
    .add_local_dir(str(_REPO_ROOT / "src"), remote_path="/root/src")
    .add_local_dir(str(_REPO_ROOT / "configs"), remote_path="/root/configs")
)

common = dict(image=image, volumes={DATA_DIR: data_vol, OUT_DIR: out_vol}, cpu=8, memory=32768)


def _local_data():
    """Giải nén hoặc copy dữ liệu từ Volume sang đĩa cục bộ của container cho đọc ảnh nhanh."""
    import shutil
    import tarfile
    import posformer as pf
    dst = "/tmp/crohme"
    if not os.path.exists(dst):
        tgz = os.path.join(DATA_DIR, "crohme.tar.gz")
        if os.path.exists(tgz):
            tmp_extract = "/tmp/_crohme_extract"
            with tarfile.open(tgz, "r:gz") as tf:
                tf.extractall(tmp_extract)
            shutil.move(pf.find_data_root(tmp_extract), dst)
            shutil.rmtree(tmp_extract, ignore_errors=True)
        else:
            shutil.copytree(pf.find_data_root(DATA_DIR), dst)
    extra_dst = "/tmp/extra_train"
    extra_tgz = os.path.join(DATA_DIR, "extra_train.tar.gz")
    if not os.path.exists(extra_dst) and os.path.exists(extra_tgz):
        tmp_ex = "/tmp/_extra_extract"
        with tarfile.open(extra_tgz, "r:gz") as tf:
            tf.extractall(tmp_ex)
        shutil.move(os.path.join(tmp_ex, "extra_train"), extra_dst)
        shutil.rmtree(tmp_ex, ignore_errors=True)
    return dst


@app.function(timeout=3600, **common)
def download_data():
    """(Tuỳ chọn) tải thẳng dataset Kaggle `namphanvanhai/crohme` vào Volume. Chưa kiểm chứng: nếu lỗi, dùng `modal volume put`."""
    import shutil, kagglehub
    import posformer as pf
    path = kagglehub.dataset_download("namphanvanhai/crohme")
    shutil.copytree(pf.find_data_root(path), f"{DATA_DIR}/CROHME", dirs_exist_ok=True)
    data_vol.commit()
    return f"{DATA_DIR}/CROHME"


@app.function(
    gpu=GPU, timeout=24 * 3600,
    retries=modal.Retries(max_retries=3, initial_delay=0.0, backoff_coefficient=1.0),   # restart/preempt -> tự resume
    **common,
)
def train(run_name: str, overrides: dict, eval_after: bool = True):
    import posformer as pf
    root = _local_data()
    out_dir = f"{OUT_DIR}/{run_name}"
    best = pf.run_training(root, out_dir, overrides, on_checkpoint=out_vol.commit)
    res = pf.run_eval(root, out_dir, overrides, on_done=out_vol.commit) if eval_after else None
    return dict(best_val_2014_greedy=best, test=res)


@app.function(gpu=GPU, timeout=4 * 3600, **common)
def evaluate(run_name: str, overrides: dict):
    import posformer as pf
    out_vol.reload()
    return pf.run_eval(_local_data(), f"{OUT_DIR}/{run_name}", overrides, on_done=out_vol.commit)


@app.function(gpu=GPU, timeout=4 * 3600, **common)
def detailed_evaluate(run_name: str, overrides: dict):
    import json, time, torch
    import posformer as pf
    out_vol.reload()
    cfg = {**pf.CFG, **(overrides or {})}
    data_root = _local_data()
    out_dir = f"{OUT_DIR}/{run_name}"
    device, use_amp, data = pf._setup(data_root, cfg, ["2014", "2016", "2019"])
    autocast = pf.make_autocast(device, use_amp)
    itos = json.load(open(f"{out_dir}/vocab.json"))
    stoi = {t: i for i, t in enumerate(itos)}
    struct_ids = [stoi[t] for t in pf.STRUCT_SYMBOLS if t in stoi]
    model = pf.PosFormer(len(itos), cfg, struct_ids).to(device)
    model.load_state_dict(torch.load(f"{out_dir}/posformer_best.pt", map_location=device))
    model.eval()

    def balanced_braces(toks):
        d = 0
        for t in toks:
            if t == "{": d += 1
            elif t == "}":
                d -= 1
                if d < 0: return False
        return d == 0

    ex_names = {"27_em_120", "RIT_2014_228", "513_em_311", "RIT_2014_101"}
    examples = {}
    results = {}
    for y in ("2014", "2016", "2019"):
        import csv as _csv
        loader = pf.make_loader(data[y], stoi, cfg, False, 1, device)
        t0 = time.time()
        n = ok = le1 = le2 = le3 = unbal = tot_ed = tot_len = 0
        bins = {"<=10": [0, 0], "11-20": [0, 0], "21-50": [0, 0], ">50": [0, 0]}
        pred_rows = []
        with torch.no_grad():
            for x, mask, toks, _, names in loader:
                x, mask = x.to(device), mask.to(device)
                with autocast():
                    pred_ids = pf.beam_search(model, x[0:1], mask[0:1], cfg["beam"], cfg["max_len"])
                tgt_ids = toks[0]
                pred_str = [itos[i] for i in pred_ids]
                tgt_str = [itos[i] for i in tgt_ids]
                pred_rows.append([names[0], " ".join(tgt_str), " ".join(pred_str)])
                d = pf.edit_distance(pred_ids, tgt_ids)
                L = len(tgt_ids)
                n += 1; ok += int(d == 0); le1 += int(d <= 1); le2 += int(d <= 2); le3 += int(d <= 3)
                tot_ed += d; tot_len += L
                if not balanced_braces(pred_str):
                    unbal += 1
                bk = "<=10" if L <= 10 else ("11-20" if L <= 20 else ("21-50" if L <= 50 else ">50"))
                bins[bk][0] += int(d == 0); bins[bk][1] += 1
                if y == "2014" and names[0] in ex_names:
                    examples[names[0]] = {
                        "label": " ".join(tgt_str),
                        "pred": " ".join(pred_str),
                        "correct": d == 0,
                        "edit_distance": d,
                    }
        dt = time.time() - t0
        with open(f"{out_dir}/{y}_predictions.csv", "w", newline="", encoding="utf-8") as _pf:
            _w = _csv.writer(_pf)
            _w.writerow(["name", "label", "pred"])
            _w.writerows(pred_rows)
        results[y] = {
            "n": n,
            "ok": ok,
            "exprate": 100.0 * ok / n,
            "le1": 100.0 * le1 / n,
            "le2": 100.0 * le2 / n,
            "le3": 100.0 * le3 / n,
            "ter": 100.0 * tot_ed / tot_len,
            "unbalanced_braces": 100.0 * unbal / n,
            "time_s": dt,
            "by_len": {k: {"ok": v[0], "n": v[1], "exprate": (100.0 * v[0] / v[1] if v[1] else 0.0)} for k, v in bins.items()},
        }
    out = {"results": results, "examples_2014": examples}
    json.dump(out, open(f"{out_dir}/detailed_results.json", "w"), indent=2, ensure_ascii=False)
    out_vol.commit()
    return out


@app.function(
    gpu=GPU, timeout=12 * 3600,
    retries=modal.Retries(max_retries=2, initial_delay=0.0, backoff_coefficient=1.0),
    **common,
)
def comer_finetune(run_name: str = "comer_finetune", epochs: int = 15, lr: float = 0.003, extra_repeat: int = 2):
    """Finetune CoMER Fusion từ checkpoint best trên dữ liệu CROHME + extra_train."""
    import json, shutil, sys, torch
    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    from src.config import load_config
    from src.evaluate import evaluate_split
    from src.train import Trainer

    out_vol.reload()
    crohme_root = _local_data()
    extra_root = "/tmp/extra_train"
    merged_root = "/tmp/crohme_comer_ft"
    if not os.path.exists(merged_root):
        os.makedirs(f"{merged_root}/train/img", exist_ok=True)
        for sp in ("2014", "2016", "2019"):
            os.symlink(f"{crohme_root}/{sp}", f"{merged_root}/{sp}")
        for fn in os.listdir(f"{crohme_root}/train/img"):
            os.symlink(f"{crohme_root}/train/img/{fn}", f"{merged_root}/train/img/{fn}")
        lines = open(f"{crohme_root}/train/caption.txt", encoding="utf-8").read().splitlines()
        if os.path.isdir(extra_root):
            from PIL import Image
            for fn in os.listdir(f"{extra_root}/img"):
                stem = os.path.splitext(fn)[0]
                dst_bmp = f"{merged_root}/train/img/{stem}.bmp"
                if fn.endswith(".bmp"):
                    os.symlink(f"{extra_root}/img/{fn}", dst_bmp)
                else:
                    Image.open(f"{extra_root}/img/{fn}").convert("L").save(dst_bmp)
            ex_lines = open(f"{extra_root}/caption.txt", encoding="utf-8").read().splitlines()
            lines = lines + ex_lines * int(extra_repeat)
        with open(f"{merged_root}/train/caption.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    cfg = load_config("/root/configs/comer_fusion.yaml")
    cfg["data"]["root"] = merged_root
    cfg["data"]["dict_path"] = "/root/configs/dictionary.txt"
    cfg["train"]["epochs"] = int(epochs)
    cfg["train"]["lr"] = float(lr)
    cfg["train"]["lr_factor"] = 0.5
    cfg["train"]["lr_patience"] = 4
    cfg["train"]["val_every"] = 1
    cfg["train"]["amp"] = False  # fp32 ổn định trên A100 như cấu hình CoMER gốc
    cfg["train"]["tensorboard"] = False

    out_dir = Path(f"{OUT_DIR}/{run_name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trainer = Trainer(cfg, out_dir, device)

    last_ckpt = out_dir / "last.pt"
    init_ckpt = Path(f"{OUT_DIR}/comer_init/e4_fusion_ep121_exprate61.46.pt")
    if last_ckpt.exists():
        trainer.load(last_ckpt)
    elif init_ckpt.exists():
        ck = torch.load(init_ckpt, map_location=device, weights_only=False)
        trainer.model.load_state_dict(ck["model"])
        print(f"[CoMER FT] Loaded init weights from {init_ckpt} (lr={lr}, epochs={epochs})", flush=True)
    else:
        raise FileNotFoundError(f"Missing init ckpt: {init_ckpt}")

    trainer.fit(None)
    out_vol.commit()

    best_ckpt = out_dir / "best.pt"
    if best_ckpt.exists():
        trainer.model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=False)["model"])
    trainer.model.eval()
    eval_res = {}
    for sp in ("2014", "2016", "2019"):
        eval_res[sp] = evaluate_split(trainer.model, cfg, trainer.vocab, sp, device, out_dir)
    (out_dir / "results.json").write_text(json.dumps(eval_res, indent=2), encoding="utf-8")
    out_vol.commit()
    return dict(best_val=trainer.best, test=eval_res)


@app.local_entrypoint()
def main(
    mode: str = "train",             # download | smoke | train | spawn_train | eval | finetune_posformer | finetune_comer | finetune_both
    run_name: str = "posformer_v3_8k",
    epochs: int = 240,
    batch_size: int = 16,
    accum: int = 2,
    pos_forest: int = 1,             # 0 = tắt Position Forest
    iac: int = 1,                    # 0 = tắt Implicit Attention Correction (pos_forest=0 & iac=0 -> CoMER)
    pos_input: str = "identifier",   # identifier | symbol
    lambda2: float = 1.0,
    beam: int = 10,
    eval_after: int = 1,
    lr: float = 0.003,
    extra_repeat: int = 2,
):
    import json
    if mode == "download":
        print(download_data.remote()); return

    ov = dict(epochs=epochs, batch_size=batch_size, accum=accum, pos_forest=bool(pos_forest), iac=bool(iac),
              pos_input=pos_input, lambda2=lambda2, beam=beam)
    if mode == "smoke":
        ov.update(epochs=1, train_limit=96, test_limit=16, beam=3, val_every=1, num_workers=2)
        out = train.remote(run_name + "_smoke", ov, True)
    elif mode == "train":
        out = train.remote(run_name, ov, bool(eval_after))
    elif mode == "spawn_train":
        fc = train.spawn(run_name, ov, bool(eval_after))
        out = {"spawned_function_call_id": fc.object_id, "run_name": run_name}
    elif mode == "eval":
        out = evaluate.remote(run_name, ov)
    elif mode == "detailed_eval":
        out = detailed_evaluate.remote(run_name, ov)
    elif mode == "finetune_posformer":
        pf_ov = dict(
            epochs=epochs, batch_size=batch_size, accum=accum, pos_forest=True, iac=True,
            pos_input=pos_input, lambda2=lambda2, beam=beam, lr=lr,
            sched_factor=0.5, sched_patience=4, val_every=1,
            init_ckpt="/out/posformer_v3_8k/posformer_best.pt",
            extra_dir="/tmp/extra_train", extra_repeat=extra_repeat,
        )
        out = train.remote("posformer_v3_10k_ft", pf_ov, True)
    elif mode == "spawn_10k_ft":
        pf_ov = dict(
            epochs=epochs, batch_size=batch_size, accum=accum, pos_forest=True, iac=True,
            pos_input=pos_input, lambda2=lambda2, beam=beam, lr=lr,
            sched_factor=0.5, sched_patience=4, val_every=1,
            init_ckpt="/out/posformer_v3_8k/posformer_best.pt",
            extra_dir="/tmp/extra_train", extra_repeat=extra_repeat,
        )
        fc = train.spawn(run_name, pf_ov, True)
        out = {"spawned_function_call_id": fc.object_id, "run_name": run_name}
    elif mode == "finetune_comer":
        out = comer_finetune.remote("comer_finetune", epochs=epochs, lr=lr, extra_repeat=extra_repeat)
    elif mode == "finetune_both":
        pf_ov = dict(
            epochs=epochs, batch_size=batch_size, accum=accum, pos_forest=True, iac=True,
            pos_input=pos_input, lambda2=lambda2, beam=beam, lr=lr,
            sched_factor=0.5, sched_patience=4, val_every=1,
            init_ckpt="/out/posformer_v2/posformer_best.pt",
            extra_dir="/tmp/extra_train", extra_repeat=extra_repeat,
        )
        pf_call = train.spawn("posformer_finetune", pf_ov, True)
        cm_call = comer_finetune.spawn("comer_finetune", epochs=epochs, lr=lr, extra_repeat=extra_repeat)
        out = {"posformer_finetune": pf_call.get(), "comer_finetune": cm_call.get()}
    else:
        raise SystemExit("mode phải là download | smoke | train | eval | detailed_eval | finetune_posformer | finetune_comer | finetune_both")
    print(json.dumps(out, indent=2))
