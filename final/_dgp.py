"""
기말고사 「새솔시 다함께돌봄센터 확충」의 합성 자료 생성 모듈
================================================================
이 파일은 분석 코드가 아니라 **자료 생성 모듈**이다. `make_data.py` 가 불러 쓴다.
학생은 이 파일을 고치지 않는다. 고치면 자료가 학번과 맞지 않게 되어 채점에서 드러난다.

왜 합성 자료인가
----------------
시범사업의 참 효과와 실제 돌봄 수요를 알아야 추정이 맞았는지 채점할 수 있다.
실제 행정 자료에는 이 정답이 없다. 이 자료는 국내 어느 도시의 실증이 아니다.

공간 구성
---------
- 격자 30 x 30 = 900칸, 칸 한 변 500m (15km x 15km), 좌표는 EPSG:5186(미터)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage

# ===========================================================
# 설계 파라미터
# ===========================================================
N = 30                     # 격자 한 변 칸 수
CELL_M = 500.0             # 칸 한 변(m)
X0, Y0 = 195_000.0, 545_000.0   # 격자 왼쪽 아래 모서리(EPSG:5186)

MONTHS = 36                # 신청 패널 개월 수
FORECAST_FROM = 24         # 0부터 센 달 번호. 24~35 가 예측 대상 기간(마지막 12개월)

PILOT_MONTHS = 24          # 시범사업 패널 개월 수
PILOT_START = 12           # 시범 거점 개소 달(0부터)
N_PILOT = 6


def _smooth(rng: np.random.Generator, sigma: float) -> np.ndarray:
    """평균 0, 표준편차 1 인 공간적으로 매끈한 마당(30 x 30)."""
    z = ndimage.gaussian_filter(rng.standard_normal((N, N)), sigma, mode="reflect")
    return (z - z.mean()) / z.std()


def _cell_xy() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows, cols = np.divmod(np.arange(N * N), N)
    x = X0 + (cols + 0.5) * CELL_M
    y = Y0 + (rows + 0.5) * CELL_M
    return rows, cols, x, y


def generate(seed: int) -> dict:
    """학번 시드 하나로 모든 자료와 숨은 참값을 만든다."""
    rng = np.random.default_rng(seed)
    rows, cols, x, y = _cell_xy()
    cell = np.arange(N * N)

    # ---------- 1. 도시 구조와 격자 속성 ----------
    n_core = 3
    cores = rng.uniform(4, N - 4, size=(n_core, 2))
    widths = rng.uniform(3.0, 6.0, n_core)
    u = np.zeros(N * N)
    for (cr, cc), w in zip(cores, widths):
        u += np.exp(-((rows - cr) ** 2 + (cols - cc) ** 2) / (2 * w ** 2))
    u = u / u.max()
    children = rng.poisson(15 + 320 * u).astype(float)
    dual = np.clip(0.48 + 0.08 * _smooth(rng, 3).ravel() + 0.06 * u, 0.25, 0.75)
    old_field = _smooth(rng, 4).ravel()
    old_housing = np.clip(0.35 + 0.18 * old_field - 0.10 * u, 0.02, 0.9)
    basic = np.clip(0.06 + 0.025 * old_field + 0.012 * rng.standard_normal(N * N), 0.005, 0.2)

    # ---------- 2. 운영 중 센터 ----------
    n_active = int(rng.integers(13, 17))
    weight = (children * dual) ** 1.5
    picked: list[int] = []
    order = rng.choice(cell, size=N * N, replace=False, p=weight / weight.sum())
    for c in order:
        if all(max(abs(rows[c] - rows[p]), abs(cols[c] - cols[p])) >= 3 for p in picked):
            picked.append(int(c))
        if len(picked) == n_active:
            break
    picked = np.array(picked)
    jit = rng.uniform(-200, 200, size=(n_active, 2))
    cx = x[picked] + jit[:, 0]
    cy = y[picked] + jit[:, 1]
    capacity = rng.choice([20, 25, 30, 40], size=n_active)
    centers = pd.DataFrame({
        "center_id": [f"C{i + 1:02d}" for i in range(n_active)],
        "x": np.round(cx, 1), "y": np.round(cy, 1), "capacity": capacity,
    })
    near_km = (np.hypot(x[:, None] - cx[None, :], y[:, None] - cy[None, :]) / 1000.0).min(axis=1)

    # ---------- 3. 신규 개발지(위성영상 변화탐지로 확인한 면적, ha) ----------
    n_dev = int(rng.integers(9, 13))
    mid = np.where((u > 0.15) & (u < 0.6))[0]
    dev_cells = rng.choice(mid if len(mid) >= n_dev else cell, size=n_dev, replace=False)
    dev_ha = np.zeros(N * N)
    dev_ha[dev_cells] = np.round(rng.uniform(2.5, 9.0, n_dev), 2)

    # ---------- 4. 돌봄 수요(참)와 신청 기록 ----------
    latent = 0.30 * _smooth(rng, 2.5).ravel()           # 관측되지 않는 지역 특성
    shock = 0.35 * _smooth(rng, 2.0).ravel()            # 예측 대상 기간에만 생기는 변화(학군 조정 등)
    month = np.arange(MONTHS)
    season = 1 + 0.25 * np.cos(2 * np.pi * (month - 2) / 12)   # 3월 개학기에 많다
    base = 0.20 * children * dual * (1 + 2.0 * basic) * np.exp(latent)
    ramp = np.clip((month - 12) / 18, 0, 1)             # 개발지 입주가 13개월째부터 늘어난다
    demand = (base[:, None] + 9.0 * dev_ha[:, None] * ramp[None, :]) * season[None, :]
    demand[:, FORECAST_FROM:] *= np.exp(shock)[:, None]
    p_record = 0.20 + 0.80 * np.exp(-near_km / 1.5)     # 센터가 가까울수록 신청이 더 기록된다
    requests = rng.poisson(demand * 0.35 * p_record[:, None])
    waitlist = np.round(0.22 * requests[:, FORECAST_FROM:].sum(axis=1)
                        + rng.normal(0, 3, N * N)).clip(0).astype(int)

    grid = pd.DataFrame({
        "cell": cell, "row": rows, "col": cols, "x": x, "y": y,
        "children": children,
        "dual_income": np.round(dual, 3),
        "basic_ratio": np.round(basic, 4),
        "old_housing": np.round(old_housing, 3),
        "near_km": np.round(near_km, 3),
        "dev_ha": dev_ha,
        "waitlist_dec": waitlist,
    })
    req_long = pd.DataFrame({
        "cell": np.repeat(cell, MONTHS),
        "month": np.tile(month + 1, N * N),
        "requests": requests.ravel(),
    })

    # ---------- 5. 후보지 20곳 ----------
    req_total = requests[:, :FORECAST_FROM].sum(axis=1)
    near_cells = np.where((near_km < 0.8) & ~np.isin(cell, picked))[0]
    trap = int(near_cells[np.argmax(req_total[near_cells])])
    true_level = demand[:, -12:].mean(axis=1)
    far = np.where((near_km > 2.5) & ~np.isin(cell, picked))[0]
    far_good = far[np.argsort(-true_level[far])][:12]
    under = list(rng.choice(far_good, size=min(5, len(far_good)), replace=False))
    pool = np.setdiff1d(np.where((children > np.median(children)) & (req_total < req_total[trap]))[0],
                        np.r_[picked, trap, under])
    rest = list(rng.choice(pool, size=20 - 1 - len(under), replace=False))
    cand_cells = np.array([trap] + under + rest)
    cand_cells = cand_cells[rng.permutation(len(cand_cells))]
    candidates = pd.DataFrame({
        "cand_id": [f"S{k + 1:02d}" for k in range(len(cand_cells))],
        "cell": cand_cells,
        "x": x[cand_cells], "y": y[cand_cells],
        "capacity": 40,
    })

    # ---------- 6. 시범사업 패널 ----------
    # 칸마다 다른 사정(통학 거리, 학원가 등)이 공백 수준에 더해진다. 시는 공백이 큰 칸을 골랐다
    level = 0.35 * children * dual * (1 + 2.0 * basic) + rng.gamma(2.0, 4.0, N * N)
    inner = (rows >= 4) & (rows <= N - 5) & (cols >= 4) & (cols <= N - 5)
    pilots: list[int] = []
    # 센터에서 1.5km 넘게 떨어진 칸에서 거점끼리 9칸 이상 띄워 고른다.
    # 도시 모양에 따라 6곳이 안 나오면 간격을 줄이고, 그래도 안 되면 센터 거리 조건을 늦춘다.
    for min_km, sep in [(1.5, 9), (1.5, 8), (1.5, 7), (1.0, 7), (1.0, 6), (0.5, 6), (0.0, 5)]:
        ok = inner & (near_km > min_km)
        ranked = cell[ok][np.argsort(-level[ok])]
        pilots = []
        for c in ranked:
            if all(max(abs(rows[c] - rows[p]), abs(cols[c] - cols[p])) >= sep for p in pilots):
                pilots.append(int(c))
            if len(pilots) == N_PILOT:
                break
        if len(pilots) == N_PILOT:
            break
    assert len(pilots) == N_PILOT, "시범 거점 6곳을 고르지 못했다"
    pilots = np.array(pilots)
    tau = -rng.uniform(6.0, 12.0, N_PILOT)               # 거점 칸의 월 감소량(참)
    cheb = np.stack([np.maximum(abs(rows - rows[p]), abs(cols - cols[p])) for p in pilots])
    near_pilot = cheb.argmin(axis=0)
    ring = cheb.min(axis=0)
    in_panel = ring <= 4
    spill = np.select([ring == 0, ring == 1, ring == 2], [1.0, 0.6, 0.35], 0.0)
    effect_cell = spill * tau[near_pilot]                 # 링 칸은 이용자가 거점으로 옮겨 공백이 줄어든다
    pm = np.arange(PILOT_MONTHS)
    trend = 0.08 * pm
    pseason = 2.0 * np.cos(2 * np.pi * (pm - 2) / 12)
    post = (pm >= PILOT_START).astype(float)
    gap = (level[:, None] + trend[None, :] + pseason[None, :]
           + effect_cell[:, None] * post[None, :]
           + rng.normal(0, 3.0, (N * N, PILOT_MONTHS)))
    gap = np.round(gap.clip(0), 1)
    pc = cell[in_panel]
    pilot_panel = pd.DataFrame({
        "cell": np.repeat(pc, PILOT_MONTHS),
        "month": np.tile(pm + 1, len(pc)),
        "gap_children": gap[in_panel].ravel(),
    })
    pilot_sites = pd.DataFrame({
        "pilot_id": [f"G{k + 1}" for k in range(N_PILOT)],
        "cell": pilots, "x": x[pilots], "y": y[pilots],
        "open_month": PILOT_START + 1,
    })

    data = {
        "grid": grid,
        "centers": centers,
        "requests_panel": req_long,
        "candidates": candidates,
        "pilot_panel": pilot_panel,
        "pilot_sites": pilot_sites,
    }
    truth = {
        "center_xy": np.c_[cx, cy], "center_cap": capacity,
        "demand": demand, "p_record": p_record, "trap_cell": trap, "under_cells": np.array(under),
        "pilots": pilots, "tau": tau, "att_true": float(tau.mean()), "ring": ring,
    }
    return {"data": data, "truth": truth}
