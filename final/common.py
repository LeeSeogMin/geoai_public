"""기말고사 공통 도구: 학번 시드, 자료 경로, 채점용 키 출력."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

FINAL = Path(__file__).resolve().parent
REPO = FINAL.parent
DATA_ROOT = FINAL / "data"
FIG_ROOT = FINAL / "figures"


def parse_id() -> str:
    p = argparse.ArgumentParser()
    p.add_argument("--id", required=True, help="학번")
    return p.parse_args().id


def seed_of(student_id: str) -> int:
    return int(hashlib.sha256(student_id.encode("utf-8")).hexdigest()[:8], 16)


def rng_of(student_id: str, salt: int) -> np.random.Generator:
    return np.random.default_rng(seed_of(student_id) + salt)


def data_dir(student_id: str) -> Path:
    """make_data.py 가 내 학번 자료를 저장한 폴더."""
    d = DATA_ROOT / student_id
    if not (d / "grid.parquet").exists():
        raise SystemExit(
            f"자료가 없다: {d}\n먼저 make_data.py --id {student_id} 를 실행한다 (README.md 4절)."
        )
    return d


def fig_dir(student_id: str) -> Path:
    """그림을 저장할 폴더. submit_final.py 가 이 폴더의 png 를 제출 묶음에 넣는다."""
    d = FIG_ROOT / student_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def key(name: str, value) -> None:
    """채점기가 읽는 줄. 이 줄의 이름을 바꾸거나 지우지 않는다."""
    if isinstance(value, (float, np.floating)):
        value = round(float(value), 4)
    elif isinstance(value, np.integer):
        value = int(value)
    print(f"@@KEY {name}={value}")
