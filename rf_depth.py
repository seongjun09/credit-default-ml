"""랜덤 포레스트의 max_depth(나무 깊이)만 바꿔 가며 과적합을 살펴보는 코드.

[중요] train.csv 로 학습, valid.csv 로만 평가한다. test.csv 는 읽지 않는다.
       max_depth 말고 다른 설정은 모두 기본값, random_state=42.

[주의] train_models.py 를 import 하지 않는다.
       (import 하면 그 파일이 통째로 실행되어 scoreboard.csv 에 줄이 또 추가된다)
       그래서 필요한 함수만 이 파일에 다시 적었다. 계산 방법은 train_models.py 와 같다.
"""
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 화면에 띄우지 않고 파일로만 저장
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from features import CATEGORICAL, FEATURES, NUMERIC, TARGET

RANDOM_STATE = 42
K_RATIO = 0.10
DEPTHS = [2, 3, 4, 6, 8, 10, 15, None]  # None = 끝까지 자람 (기본값)
SCOREBOARD = Path("scoreboard.csv")
FIG_PATH = Path("figures/03_overfit_rf_depth.png")

train = pd.read_csv("data/train.csv")
valid = pd.read_csv("data/valid.csv")
X_train, y_train = train[FEATURES], train[TARGET].to_numpy()
X_valid, y_valid = valid[FEATURES], valid[TARGET].to_numpy()
K_TRAIN = int(len(train) * K_RATIO)  # 1,800
K_VALID = int(len(valid) * K_RATIO)  # 600


# ── 점수 계산 함수 (train_models.py 와 같은 방법) ─────────────────
def top_k_order(score):
    """위험 점수가 높은 순서. 점수가 같으면 원래 줄 순서 유지(stable)."""
    return np.argsort(-np.asarray(score), kind="stable")


def precision_at_k(y, score, k):
    """점수 상위 k명 중 실제 연체자 비율."""
    return y[top_k_order(score)[:k]].mean()


def ties_at_cut(score, k):
    """k번째 사람과 점수가 같은 사람 수."""
    s = np.asarray(score)
    return int((s == s[top_k_order(s)[k - 1]]).sum())


def human_rule_score(df):
    """사람 규칙: PAY_0 큰 순, 같으면 한도 사용률 큰 순 → 순위를 점수로."""
    util = df["BILL_AMT1"] / df["LIMIT_BAL"]
    order = np.lexsort((util.to_numpy(), df["PAY_0"].to_numpy()))
    score = np.empty(len(df))
    score[order] = np.arange(len(df))
    return score


# 사람 규칙과 목표는 숫자를 손으로 적지 않고 Valid 에서 다시 계산한다.
HUMAN = precision_at_k(y_valid, human_rule_score(valid), K_VALID)
GOAL = HUMAN + 0.03


# ── 깊이별 학습 ──────────────────────────────────────────────
def make_pipeline(depth):
    """FEATURES 만 사용, EDUCATION 원-핫, 숫자 열은 그대로(나무 모델은 스케일링 불필요)."""
    pre = ColumnTransformer(
        [
            ("num", "passthrough", NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ],
        remainder="drop",
    )
    model = RandomForestClassifier(max_depth=depth, random_state=RANDOM_STATE)
    return Pipeline([("pre", pre), ("model", model)])


results = []
for depth in DEPTHS:
    pipe = make_pipeline(depth).fit(X_train, y_train)
    s_tr = pipe.predict_proba(X_train)[:, 1]
    s_va = pipe.predict_proba(X_valid)[:, 1]
    results.append({
        "max_depth": "None" if depth is None else str(depth),
        "Train P@1800": precision_at_k(y_train, s_tr, K_TRAIN),
        "Valid P@600": precision_at_k(y_valid, s_va, K_VALID),
        "600번째 동점자": ties_at_cut(s_va, K_VALID),
    })
res = pd.DataFrame(results)
res["차이(Train-Valid)"] = res["Train P@1800"] - res["Valid P@600"]
res["사람 규칙 대비"] = res["Valid P@600"] - HUMAN

# ── scoreboard.csv 에 추가 (이미 있는 줄은 건너뜀 → 중복 방지) ─────────
now = datetime.now().strftime("%Y-%m-%d %H:%M")
existing = pd.read_csv(SCOREBOARD, encoding="utf-8-sig") if SCOREBOARD.exists() else None
new_rows, skipped = [], []
for r in res.itertuples(index=False):
    name = "랜덤 포레스트"
    setting = f"max_depth={r[0]}, 그 외 기본 설정, 특성 {len(FEATURES)}개, EDUCATION 원-핫"
    if existing is not None and ((existing["모델"] == name) & (existing["설정"] == setting)).any():
        skipped.append(r[0])
        continue
    memo = (f"깊이 실험(rf_depth.py); Train-Valid 차이={r[4]:.4f}; "
            f"사람 규칙 대비 {r[5]:+.4f}; 600번째 동점자 {r[3]}명")
    if r[0] == "None":
        memo += "; max_depth=None 은 기본 설정이라 앞의 '랜덤 포레스트' 줄과 같은 모델"
    new_rows.append({
        "시각": now, "모델": name, "설정": setting,
        "Train 점수": round(r[1], 4), "Valid Precision@K": round(r[2], 4), "메모": memo,
    })
if new_rows:
    pd.DataFrame(new_rows).to_csv(SCOREBOARD, mode="a", header=existing is None,
                                  index=False, encoding="utf-8-sig")

# ── 그래프 ───────────────────────────────────────────────────
plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE = "#257de0", "#f47230"  # Train, Valid
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"

fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)
x = np.arange(len(res))  # 깊이 값 간격이 고르지 않아(2,3,4,6…) 칸을 같은 간격으로 놓음
ax.plot(x, res["Train P@1800"], color=BLUE, linewidth=2, marker="o", markersize=7,
        label="Train P@1800 (학습에 쓴 데이터)")
ax.plot(x, res["Valid P@600"], color=ORANGE, linewidth=2, marker="o", markersize=7,
        label="Valid P@600 (처음 보는 데이터)")
ax.axhline(GOAL, color=INK, linestyle=":", linewidth=1.2, label=f"목표 {GOAL:.3f} (사람 규칙 + 0.03)")
ax.axhline(HUMAN, color=INK2, linestyle="--", linewidth=1.2, label=f"사람 규칙 {HUMAN:.3f}")

# Valid 가 가장 높은 깊이에만 숫자를 붙인다 (모든 점에 붙이면 복잡해짐)
best = int(res["Valid P@600"].idxmax())
ax.annotate(f"Valid 최고 {res.loc[best, 'Valid P@600']:.3f}\n(max_depth={res.loc[best, 'max_depth']})",
            xy=(best, res.loc[best, "Valid P@600"]), xytext=(0, -42),
            textcoords="offset points", ha="center", fontsize=9, color=INK,
            arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.8))

ax.set_xticks(x, res["max_depth"])
ax.set_ylim(0.6, 1.02)
ax.set_xlabel("max_depth (나무 최대 깊이, None = 제한 없음)", color=INK2)
ax.set_ylabel("Precision@K (상위 10% 중 실제 연체자 비율)", color=INK2)
ax.set_title("랜덤 포레스트 깊이에 따른 과적합: Train vs Valid", color=INK, loc="left", pad=12)
for side in ["top", "right"]:
    ax.spines[side].set_visible(False)
for side in ["left", "bottom"]:
    ax.spines[side].set_color(GRID)
ax.tick_params(colors=INK2, length=0)
ax.yaxis.grid(True, color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
ax.legend(frameon=False, labelcolor=INK2, loc="upper left")
fig.tight_layout()
FIG_PATH.parent.mkdir(exist_ok=True)
fig.savefig(FIG_PATH)
plt.close(fig)

# ── 화면 출력 ─────────────────────────────────────────────────
pd.set_option("display.width", 200)
print(f"사람 규칙 Valid P@600 = {HUMAN:.4f}, 목표 = {GOAL:.4f}")
print(res.round(4).to_string(index=False))
print(f"\nscoreboard.csv: {len(new_rows)}줄 추가, {len(skipped)}줄 건너뜀(이미 있음) {skipped}")
