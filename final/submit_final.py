"""
기말고사 제출 파일 만들기
=========================
    Windows : .venv\\Scripts\\python final\\submit_final.py --id 학번 --name 이름
    macOS   : .venv/bin/python final/submit_final.py --id 학번 --name 이름

하는 일
1. 학생이 만든 final/s1.py ~ final/s3.py 를 내 학번으로 실행해 출력을 모은다.
2. 출력, 코드 전문, 그림 목록, 답 칸을 붙인 submissions/기말고사_학번.md 를 만든다.
3. 위 md 파일, 코드, 그림(final/figures/학번/*.png)을 submissions/기말고사_학번.zip 으로 묶는다.

학생이 할 일: md 파일의 ">> 답:" 아래를 채운 뒤, 이 도구를 다시 실행하지 말고
zip 을 직접 만들지도 말고, 아래 「답을 쓴 뒤」 순서를 따른다 (README.md 6절).
"""

import argparse
import hashlib
import os
import platform
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path

FINAL = Path(__file__).resolve().parent
REPO = FINAL.parent
OUT_DIR = REPO / "submissions"
TIMEOUT = 900

TASKS = {
    1: ("수요 예측과 검증 (4·7·10·11장)", 9, [
        ("1-1", 2, "누수 열의 이름과 누수인 이유, 그 열을 넣었을 때와 뺐을 때의 무작위 분할 R2"),
        ("1-2", 2, "기록 편향: ratio_near_far 의 값과, 신청 기록을 수요로 그대로 쓰면 생기는 문제"),
        ("1-3", 3, "무작위 분할과 블록 분할의 R2, 블록 폴드 표준편차, 4장의 규칙을 적용한 결론"),
        ("1-4", 2, "블록 분할 잔차의 Moran's I 와 예측구간 포착률의 해석"),
    ]),
    2: ("입지 선택과 순증 (10·13장)", 8, [
        ("2-1", 3, "흡인 모형에 넣은 수요 D 를 무엇으로 정했고 왜 그렇게 정했는가 (과제 1 의 기록 편향과 연결)"),
        ("2-2", 3, "우선순위표(후보 20곳의 신청 합계, 단독 순증, 단독 잠식률)와 선택한 3곳"),
        ("2-3", 2, "신청 1위 후보에 대한 판단과 거리 저항 값(0.5, 1, 2km)을 바꿨을 때 결론의 견고성"),
    ]),
    3: ("시범사업 효과 평가 (9·12장)", 8, [
        ("3-1", 2, "단순 비교가 틀린 이유를 내 수치로 쓴다"),
        ("3-2", 2, "이중차분 추정값과 사전추세 점검 결과"),
        ("3-3", 2, "도넛 추정값과 95% 구간, 링 1~2 칸을 대조군에서 뺀 이유"),
        ("3-4", 2, "시장에게 보고할 효과 문장 한두 개 (구간과 한계 포함)"),
    ]),
}
FIXED = ["_dgp.py", "make_data.py", "common.py"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def run(py: Path, sid: str) -> dict:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    try:
        proc = subprocess.run(
            [sys.executable, str(py), "--id", sid], cwd=str(REPO), capture_output=True,
            text=True, encoding="utf-8", errors="replace", timeout=TIMEOUT, env=env,
        )
        return {"ok": proc.returncode == 0, "stdout": proc.stdout, "stderr": proc.stderr,
                "code": proc.returncode}
    except subprocess.TimeoutExpired:
        return {"ok": False, "stdout": "", "stderr": f"[시간 초과] {TIMEOUT}초", "code": -1}


def block(res: dict) -> str:
    text = res["stdout"].rstrip()
    if not res["ok"]:
        text += "\n[오류 종료 코드 %s]\n%s" % (res["code"], res["stderr"].rstrip()[-3000:])
    return "```text\n" + text + "\n```\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True, help="학번")
    ap.add_argument("--name", required=True, help="이름")
    ap.add_argument("--zip-only", action="store_true",
                    help="답을 쓴 md 를 그대로 두고 zip 만 다시 만든다")
    a = ap.parse_args()
    if not a.id.isalnum():
        print("학번은 숫자나 영문자만 써야 한다.")
        return 2
    OUT_DIR.mkdir(exist_ok=True)
    md = OUT_DIR / f"기말고사_{a.id}.md"
    figs = sorted((FINAL / "figures" / a.id).glob("*.png"))
    scripts = [FINAL / f"s{n}.py" for n in TASKS if (FINAL / f"s{n}.py").exists()]

    if not a.zip_only:
        if md.exists():
            backup = md.with_suffix(f".backup_{datetime.now():%m%d_%H%M}.md")
            md.rename(backup)
            print(f"이전 제출 파일을 {backup.name} 로 옮겨 두었다 (쓴 답이 있으면 거기서 옮겨 온다).")
        parts = [
            f"# 기말고사 제출 -- {a.id} {a.name}\n",
            f"- 생성 시각: {datetime.now():%Y-%m-%d %H:%M}",
            f"- 실행 환경: Python {sys.version.split()[0]} / {platform.platform()}",
            "- 고정 파일 지문: " + ", ".join(f"`{f}` {sha(FINAL / f)}" for f in FIXED),
            f"- 그림 {len(figs)}개: " + (", ".join(p.name for p in figs) if figs else "(없음)"),
            "- `>> 답:` 아래만 채운다. 채운 뒤 `--zip-only` 로 zip 을 만들어 zip 하나를 올린다.\n",
        ]
        status = []
        for n, (title, pts, items) in TASKS.items():
            py = FINAL / f"s{n}.py"
            parts.append(f"\n---\n\n## 과제 {n} ({pts}점). {title}\n")
            if py.exists():
                res = run(py, a.id)
                parts.append("### 출력\n")
                parts.append(block(res))
                parts.append(f"### 코드 (`s{n}.py`)\n")
                parts.append("```python\n" + py.read_text(encoding="utf-8").rstrip() + "\n```\n")
                n_key = res["stdout"].count("@@KEY")
                n_none = res["stdout"].count("=None")
                note = f", @@KEY {n_key}줄"
                if n_none:
                    note += f", 그 가운데 값이 None 인 줄 {n_none}개"
                status.append(f"과제 {n}: 실행 {'성공' if res['ok'] else '실패'}{note}")
            else:
                parts.append(f"(s{n}.py 가 없다. 막힌 곳을 아래 답에 적는다.)\n")
                status.append(f"과제 {n}: s{n}.py 없음")
            parts.append("### 답안\n")
            for code, p, desc in items:
                parts.append(f"**{code}** ({p}점) {desc}\n\n>> 답:\n\n")
        parts.append("\n---\n\n## 선택: 사용한 AI 도구와 도움을 받은 부분 (감점 없음)\n\n>> 답:\n")
        md.write_text("\n".join(parts), encoding="utf-8")
        print("\n".join(status))
        print(f"제출 파일: {md}")
        print("열어서 '>> 답:' 아래를 채운 뒤 다음 명령으로 zip 을 만든다:")
        print(f"  python final/submit_final.py --id {a.id} --name {a.name} --zip-only")
        return 0

    if not md.exists():
        print("제출 md 가 없다. 먼저 --zip-only 없이 실행한다.")
        return 2
    zp = OUT_DIR / f"기말고사_{a.id}.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(md, md.name)
        for p in scripts:
            z.write(p, f"code/{p.name}")
        for p in figs:
            z.write(p, f"figures/{p.name}")
    print(f"zip: {zp}  (md 1개, 코드 {len(scripts)}개, 그림 {len(figs)}개)")
    print("이 zip 하나를 LMS 에 올린다.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
