"""탐색 그래프 2개를 그려 figures/ 에 저장하는 코드.

[중요] train.csv 만 쓴다. valid.csv, test.csv 는 읽지 않는다.
       (탐색하면서 본 것이 Valid/Test 점수에 섞여 들어가지 않게 하기 위해)
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 화면에 띄우지 않고 파일로만 저장
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from features import TARGET

# ── 그래프 기본 설정 ──────────────────────────────────────────
plt.rcParams["font.family"] = "AppleGothic"  # 맥 한글 폰트
plt.rcParams["axes.unicode_minus"] = False   # 한글 폰트에서 '−' 기호가 깨지지 않게

BLUE = "#257de0"    # 정상 (색 1번)
ORANGE = "#f47230"  # 연체 (색 2번) — 색약인 사람도 구별하기 쉬운 조합
INK = "#191919"     # 글자 색
INK2 = "#666666"    # 보조 글자 색 (축, 범례)
GRID = "#e7e7e7"    # 격자선


def tidy(ax):
    """눈에 덜 띄는 축과 격자로 정리한다. (데이터가 주인공이 되도록)"""
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)

train = pd.read_csv("data/train.csv")
overall = train[TARGET].mean()  # Train 전체 연체 비율 (기준선으로 씀)

# ── 그래프 1: PAY_0 값별 연체 비율 ─────────────────────────────
# PAY_0 = 지난달 상환 상태 (-2, -1, 0 = 설명서와 다른 값 포함, 1~8 = 연체 개월 수)
by_pay = train.groupby("PAY_0")[TARGET].agg(rate="mean", n="size")

fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)
x = np.arange(len(by_pay))
ax.bar(x, by_pay["rate"], width=0.7, color=BLUE)
for xi, (rate, n) in zip(x, by_pay.itertuples(index=False)):
    # 막대 위에: 연체 비율 (굵게) + 사람 수
    # 흰 바탕(bbox)을 깔아 평균 점선이 글자 위로 지나가지 않게 한다.
    white = dict(facecolor="white", edgecolor="none", pad=0.3)
    ax.text(xi, rate + 0.035, f"{rate:.0%}", ha="center", va="bottom",
            fontsize=10, fontweight="bold", color=INK, bbox=white, zorder=3)
    ax.text(xi, rate + 0.012, f"{n:,}명", ha="center", va="bottom",
            fontsize=8, color=INK2, bbox=white, zorder=3)
ax.axhline(overall, color=INK2, linestyle="--", linewidth=1, zorder=2,
           label=f"Train 전체 연체 비율 {overall:.1%}")
ax.legend(frameon=False, labelcolor=INK2, loc="upper left")
ax.set_xticks(x, by_pay.index.astype(str))
ax.set_ylim(0, 1.05)
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.set_xlabel("PAY_0 (지난달 상환 상태: -2·-1·0 = 연체 아님 쪽, 1~8 = 연체 개월 수)", color=INK2)
ax.set_ylabel("다음 달 연체 비율", color=INK2)
ax.set_title("PAY_0 값별 다음 달 연체 비율 (Train 18,000명)", color=INK, loc="left", pad=12)
tidy(ax)
fig.tight_layout()
fig.savefig(FIG_DIR / "01_pay0_default_rate.png")
plt.close(fig)

# ── 그래프 2: 연체/정상별 한도 사용률 분포 ───────────────────────
# 한도 사용률 = 이번 달 청구액 / 카드 한도. 1(=100%)이면 한도를 꽉 채워 쓴 것.
# 청구액이 음수(환불 등)이거나 한도를 넘는 사람도 있어서,
# 그래프는 -20% ~ 150% 구간만 그리고 바깥 사람 수는 따로 적는다.
train["util"] = train["BILL_AMT1"] / train["LIMIT_BAL"]
LO, HI = -0.2, 1.5
bins = np.linspace(LO, HI, 69)  # 2.5%p 간격

fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)
for label, value, color in [("정상", 0, BLUE), ("연체", 1, ORANGE)]:
    u = train.loc[train[TARGET] == value, "util"]
    # 두 그룹 사람 수가 달라서(정상이 약 3.5배) '그룹 안에서의 비율'로 맞춰 그린다.
    weights = np.full(len(u), 1 / len(u))
    ax.hist(u.clip(LO, HI), bins=bins, weights=weights, histtype="step",
            linewidth=2, color=color, label=f"{label} ({len(u):,}명)")
    med = u.median()
    ax.axvline(med, color=color, linestyle=":", linewidth=1.5)
    print(f"[그래프 2] {label}: 한도 사용률 중앙값 {med:.1%}, 평균 {u.mean():.1%}, "
          f"그래프 밖(<{LO:.0%} 또는 >{HI:.0%}) {((u < LO) | (u > HI)).sum()}명")

# 중앙값 글자는 위쪽에 나란히 표시 (겹치지 않게)
top = ax.get_ylim()[1]
for label, value, color, dy in [("정상", 0, BLUE, 0.93), ("연체", 1, ORANGE, 0.85)]:
    med = train.loc[train[TARGET] == value, "util"].median()
    ax.text(med + 0.015, top * dy, f"{label} 중앙값 {med:.0%}", color=INK, fontsize=9)

ax.set_xlim(LO - 0.04, HI)  # 왼쪽에 살짝 여백 (축 숫자끼리 겹치지 않게)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.set_xlabel("한도 사용률 (BILL_AMT1 ÷ LIMIT_BAL)  ※ 양 끝 막대에 범위 밖 사람 포함", color=INK2)
ax.set_ylabel("그룹 안에서의 비율", color=INK2)
ax.set_title("연체 / 정상 고객의 한도 사용률 분포 (Train 18,000명)", color=INK, loc="left", pad=12)
ax.legend(frameon=False, labelcolor=INK2, loc="upper right")
tidy(ax)
fig.tight_layout()
fig.savefig(FIG_DIR / "02_utilization_by_default.png")
plt.close(fig)

# ── 예상과 비교할 숫자 ────────────────────────────────────────
print("\n[그래프 1] PAY_0 값별 연체 비율")
print(by_pay.assign(rate=lambda d: (d["rate"] * 100).round(1)).rename(
    columns={"rate": "연체비율(%)", "n": "사람 수"}).to_string())
ge2 = train[train["PAY_0"] >= 2]
print(f"\nPAY_0 ≥ 2 전체: {len(ge2):,}명 중 연체 {int(ge2[TARGET].sum()):,}명 → {ge2[TARGET].mean():.1%}")
