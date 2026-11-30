"""
과제 2. 입지 선택과 순증 (10·13장)
복사해서 쓴다:  final/template/s2.py  ->  final/s2.py
실행:  Windows  .venv\\Scripts\\python final\\s2.py --id 학번
       macOS    .venv/bin/python final/s2.py --id 학번

할 일과 각 키의 정의는 final/시험지.md 의 「과제 2」에 있다.
맨 아래 key(...) 줄의 이름은 바꾸지 않는다. 값은 손으로 적지 말고 계산한 변수를 넣는다.
"""

import pandas as pd

from common import data_dir, fig_dir, key, parse_id

sid = parse_id()
D = data_dir(sid)        # 내 학번 자료 폴더
FIG = fig_dir(sid)       # 그림은 여기에 png 로 저장한다 (예: FIG / "s2_map.png")

grid = pd.read_parquet(D / "grid.parquet")
req = pd.read_parquet(D / "requests_panel.parquet")
centers = pd.read_csv(D / "centers.csv", encoding="utf-8-sig")
cand = pd.read_csv(D / "candidates.csv", encoding="utf-8-sig")
print(centers.head())
print(cand.head())

# ------------------------------------------------------------
# 여기부터 분석 코드를 쓴다. 단계마다 중간 결과를 print 해 두면
# 제출 파일의 출력란에 그대로 붙어 채점자가 과정을 볼 수 있다.
# ------------------------------------------------------------
# TODO: 과제 2 의 분석
top_by_requests = None
cannib_top_by_requests = None
pick_1 = None
pick_2 = None
pick_3 = None
net_gain = None
cannib_pct = None
picks_stable = None

# ------------------------------------------------------------
# 채점용 출력 (이름을 바꾸지 않는다)
# ------------------------------------------------------------
key("top_by_requests", top_by_requests)
key("cannib_top_by_requests", cannib_top_by_requests)
key("pick_1", pick_1)
key("pick_2", pick_2)
key("pick_3", pick_3)
key("net_gain", net_gain)
key("cannib_pct", cannib_pct)
key("picks_stable", picks_stable)
