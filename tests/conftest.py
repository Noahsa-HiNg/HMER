from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "crohme"
DICT_PATH = ROOT / "configs" / "dictionary.txt"


@pytest.fixture(scope="session")
def vocab():
    from src.data import Vocab

    return Vocab(DICT_PATH)


@pytest.fixture(scope="session")
def data_root():
    if not (DATA_ROOT / "train" / "caption.txt").exists():
        pytest.skip("không có dữ liệu CROHME ở data/crohme")
    return DATA_ROOT


@pytest.fixture(scope="session")
def data_cfg():
    from src.config import load_config

    cfg = load_config(ROOT / "configs" / "base.yaml")["data"]
    cfg["root"] = str(DATA_ROOT)
    cfg["dict_path"] = str(DICT_PATH)
    cfg["num_workers"] = 0
    return cfg
