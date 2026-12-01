"""
과제 3. 시범사업 효과 평가 (9·12장)
복사해서 쓴다:  final/template/s3.py  ->  final/s3.py
실행:  Windows  .venv\\Scripts\\python final\\s3.py --id 학번
       macOS    .venv/bin/python final/s3.py --id 학번

할 일과 각 키의 정의는 final/시험지.md 의 「과제 3」에 있다.
맨 아래 key(...) 줄의 이름은 바꾸지 않는다. 값은 손으로 적지 말고 계산한 변수를 넣는다.
"""

import pandas as pd

from common import data_dir, fig_dir, key, parse_id

sid = parse_id()
D = data_dir(sid)        # 내 학번 자료 폴더
FIG = fig_dir(sid)       # 그림은 여기에 png 로 저장한다 (예: FIG / "s3_map.png")

panel = pd.read_parquet(D / "pilot_panel.parquet")   # cell, month(1~24), gap_children
sites = pd.read_csv(D / "pilot_sites.csv", encoding="utf-8-sig")
print(sites)

# ------------------------------------------------------------
# 여기부터 분석 코드를 쓴다. 단계마다 중간 결과를 print 해 두면
# 제출 파일의 출력란에 그대로 붙어 채점자가 과정을 볼 수 있다.
# ------------------------------------------------------------
# TODO: 과제 3 의 분석
att_naive = None
att_did = None
att_donut = None
donut_ci_lo = None
donut_ci_hi = None
pretrend_p = None

# ------------------------------------------------------------
# 채점용 출력 (이름을 바꾸지 않는다)
# ------------------------------------------------------------
key("att_naive", att_naive)
key("att_did", att_did)
key("att_donut", att_donut)
key("donut_ci_lo", donut_ci_lo)
key("donut_ci_hi", donut_ci_hi)
key("pretrend_p", pretrend_p)
