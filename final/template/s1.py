"""
과제 1. 수요 예측과 검증 (4·7·10·11장)
복사해서 쓴다:  final/template/s1.py  ->  final/s1.py
실행:  Windows  .venv\\Scripts\\python final\\s1.py --id 학번
       macOS    .venv/bin/python final/s1.py --id 학번

할 일과 각 키의 정의는 final/시험지.md 의 「과제 1」에 있다.
맨 아래 key(...) 줄의 이름은 바꾸지 않는다. 값은 손으로 적지 말고 계산한 변수를 넣는다.
"""

import pandas as pd

from common import data_dir, fig_dir, key, parse_id

sid = parse_id()
D = data_dir(sid)        # 내 학번 자료 폴더
FIG = fig_dir(sid)       # 그림은 여기에 png 로 저장한다 (예: FIG / "s1_map.png")

grid = pd.read_parquet(D / "grid.parquet")
req = pd.read_parquet(D / "requests_panel.parquet")   # cell, month(1~36), requests
print(grid.head())
print(req.head())

# ------------------------------------------------------------
# 여기부터 분석 코드를 쓴다. 단계마다 중간 결과를 print 해 두면
# 제출 파일의 출력란에 그대로 붙어 채점자가 과정을 볼 수 있다.
# ------------------------------------------------------------
# TODO: 과제 1 의 분석
ratio_near_far = None
leak_column = None
r2_random_with_leak = None
r2_random = None
r2_block = None
r2_block_fold_sd = None
moran_resid = None
pi_coverage = None

# ------------------------------------------------------------
# 채점용 출력 (이름을 바꾸지 않는다)
# ------------------------------------------------------------
key("ratio_near_far", ratio_near_far)
key("leak_column", leak_column)
key("r2_random_with_leak", r2_random_with_leak)
key("r2_random", r2_random)
key("r2_block", r2_block)
key("r2_block_fold_sd", r2_block_fold_sd)
key("moran_resid", moran_resid)
key("pi_coverage", pi_coverage)
