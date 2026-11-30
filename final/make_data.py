"""
기말고사 자료 만들기
====================
    Windows : .venv\\Scripts\\python final\\make_data.py --id 학번
    macOS   : .venv/bin/python final/make_data.py --id 학번

내 학번으로 새솔시 자료 6개를 final/data/학번/ 에 만든다.
같은 학번이면 몇 번을 돌려도 같은 자료가 나온다. 이 파일과 _dgp.py 는 고치지 않는다.
"""

from _dgp import generate
from common import DATA_ROOT, parse_id, seed_of


def main() -> None:
    sid = parse_id()
    if not sid.isalnum():
        raise SystemExit("학번은 숫자나 영문자만 쓴다.")
    out = DATA_ROOT / sid
    out.mkdir(parents=True, exist_ok=True)
    d = generate(seed_of(sid))["data"]

    d["grid"].to_parquet(out / "grid.parquet", index=False)
    d["centers"].to_csv(out / "centers.csv", index=False, encoding="utf-8-sig")
    d["requests_panel"].to_parquet(out / "requests_panel.parquet", index=False)
    d["candidates"].to_csv(out / "candidates.csv", index=False, encoding="utf-8-sig")
    d["pilot_panel"].to_parquet(out / "pilot_panel.parquet", index=False)
    d["pilot_sites"].to_csv(out / "pilot_sites.csv", index=False, encoding="utf-8-sig")

    print(f"자료 폴더: {out}")
    for p in sorted(out.iterdir()):
        print(f"  {p.name:24s} {p.stat().st_size / 1024:8.1f} KB")
    print(f"격자 {len(d['grid'])}칸, 운영 센터 {len(d['centers'])}곳, 신청 패널 {len(d['requests_panel'])}행, "
          f"후보지 {len(d['candidates'])}곳, 시범사업 패널 {len(d['pilot_panel'])}행")


if __name__ == "__main__":
    main()
