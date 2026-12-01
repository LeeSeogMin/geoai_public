# 기말고사 작성 방법 안내

이 폴더에는 기말고사의 자료 생성기, 분석 틀, 제출 도구가 들어 있다. **문제는 [시험지.md](시험지.md)에 있고, 이 파일은 실행 순서와 제출 방법만 안내한다.** 시험지를 먼저 읽는다.

## 1. 한눈에 보기

1. 최신 자료를 받는다.
2. 내 학번으로 자료를 만든다 (`make_data.py`).
3. 틀 `template/s1.py`, `s2.py`를 `final/`로 복사하고 분석 코드를 채운다.
4. 두 과제를 마치면 제출 파일을 만든다 (`submit_final.py`).
5. `submissions/기말고사_학번.md`의 `>> 답:` 아래에 답을 쓴다.
6. zip을 만들어(`--zip-only`) `기말고사_학번.zip` **하나**를 LMS에 올린다.

## 2. 최신 자료 받기

내가 고친 실습 코드를 지키면서 새 자료를 받는다.

```text
git stash
git pull origin main
git stash pop
```

받은 뒤 저장소 루트에 `final/` 폴더가 있고 그 안에 `make_data.py`가 있는지 확인한다.

## 3. VS Code에서 여는 위치

**저장소 루트(`geoai_public`)를 연다.** 아래 명령은 모두 저장소 루트에서 실행하는 것으로 썼다.

| 할 일 | Windows | macOS |
|---|---|---|
| 자료 만들기 | `.venv\Scripts\python final\make_data.py --id 학번` | `.venv/bin/python final/make_data.py --id 학번` |
| 틀 복사 | `copy final\template\s1.py final\s1.py` | `cp final/template/s1.py final/s1.py` |
| 과제 실행 | `.venv\Scripts\python final\s1.py --id 학번` | `.venv/bin/python final/s1.py --id 학번` |

`학번`에는 내 학번을 그대로 쓴다. **모든 과제에서 같은 학번을 쓴다.**

## 4. 자료가 제대로 만들어졌는지 확인

`make_data.py`를 실행하면 마지막에 다음과 같은 줄이 나온다.

```text
격자 900칸, 신청 패널 32400행, 시범사업 패널 ...행
```

`final/data/학번/` 안에 파일 4개(`grid.parquet`, `requests_panel.parquet`, `pilot_panel.parquet`, `pilot_sites.csv`)가 있으면 성공이다. 12월 1일 변경 전에 만든 폴더에는 `centers.csv`, `candidates.csv`가 더 있을 수 있는데, 쓰지 않으므로 그대로 두어도 된다. 같은 학번으로 다시 돌려도 같은 자료가 나온다.

## 5. 과제 하나를 푸는 순서

1. 틀을 복사한다 (위 표).
2. `final/s1.py`를 열고 `# TODO` 아래에 분석 코드를 쓴다. 두 과제는 서로 다른 자료를 쓰므로 따로 풀면 된다.
3. 돌려서 맨 아래 `@@KEY` 줄에 값이 나오는지 본다. `None`이 남아 있으면 아직 계산하지 않은 키다.
4. 한 번에 한 단계씩 고치고 돌린다. 중간 결과를 `print`로 남기면 제출 파일에 그대로 붙어 채점자가 과정을 볼 수 있다.
5. 그림을 그렸다면 `FIG / "s1_map.png"`처럼 저장한다(선택). 한글 글꼴은 `AppleGothic`(맥)과 `Malgun Gothic`(윈도우)를 모두 후보에 넣는다.

## 6. 제출 파일 만들기

**① 제출 파일을 만든다.** 두 과제를 마친 뒤 실행한다. 과제를 다시 돌리므로 1~2분 걸릴 수 있다.

```text
.venv\Scripts\python final\submit_final.py --id 학번 --name 이름
```

macOS는 `.venv/bin/python final/submit_final.py --id 학번 --name 이름`이다. `submissions/기말고사_학번.md`가 생기고, 과제마다 출력과 코드 전문이 이미 붙어 있다.

**② `>> 답:` 아래에 답을 쓴다.**

**③ zip을 만든다.** 답을 쓴 md는 그대로 두고 zip만 만든다.

```text
.venv\Scripts\python final\submit_final.py --id 학번 --name 이름 --zip-only
```

`submissions/기말고사_학번.zip` 안에 md, 코드, 그림이 들어간다. 이 zip 하나를 올린다.

> **주의**: ①을 다시 실행하면 제출 md가 새로 만들어진다. 이미 쓴 답은 `기말고사_학번.backup_날짜_시각.md`로 옮겨 두므로, 거기서 답을 다시 옮겨 온다.

## 7. 올리기 전 점검

- [ ] 과제 1·2의 출력에 `@@KEY` 줄이 있다 (못 한 키는 `None`과 답에 이유)
- [ ] ①을 **마지막으로 실행한 뒤에** 답을 썼다
- [ ] ③으로 zip을 만들었다
- [ ] 올리는 파일은 `기말고사_학번.zip` **하나**다

## 8. 자주 막히는 곳

| 증상 | 원인과 처리 |
|---|---|
| `자료가 없다: final/data/학번` | `make_data.py`를 아직 돌리지 않았거나 다른 학번으로 돌렸다 |
| `ModuleNotFoundError: No module named 'common'` | 과제 파일을 `final/` 밖에 두었다. `final/s1.py` 위치에 둔다 |
| `ModuleNotFoundError` (sklearn, esda 등) | `.venv`가 아닌 파이썬으로 실행했다. 명령 맨 앞이 `.venv\Scripts\python` 또는 `.venv/bin/python`인지 본다. 그래도 안 되면 `python lecture_practice/check_env.py` |
| 제출 파일에 「s2.py 가 없다」 | 틀을 `final/`로 복사하지 않았거나 이름이 다르다 |
| 실행이 오래 걸린다 | 랜덤 포레스트를 여러 번 학습하는 과제 1이 가장 오래 걸린다. `n_jobs=-1`을 넣는다 |
| 같은 오류로 계속 막힌다 | 오류 메시지 전체와 시도한 것을 정리해 수업 게시판에 올린다. 시험의 정답을 묻는 글은 올리지 않는다 |

## 9. 규칙

- AI(코딩 에이전트 포함)를 써도 된다.
- 제출 파일의 출력은 **내 학번으로 실제로 돌려 나온 값**이어야 한다.
- `_dgp.py`, `make_data.py`, `common.py`, `submit_final.py`는 고치지 않는다.
- 기한은 12월 1일(화) 00:00부터 12월 13일(일) 23:59까지이다.
