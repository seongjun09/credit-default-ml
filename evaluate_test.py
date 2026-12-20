"""최종 판정: Test 6,000명으로 최종 모델을 '한 번만' 평가하는 코드.

[중요] 이 파일은 프로젝트에서 test.csv 를 읽는 유일한 곳이다.
       이미 Test 결과가 scoreboard.csv 에 있으면 test.csv 를 열기 전에 멈춘다.
       (Test 를 여러 번 보면서 모델을 고치면 Test 점수를 믿을 수 없게 되기 때문)

최종 모델: 랜덤 포레스트 max_depth=8, random_state=42, train.csv 로만 학습
           (깊이 8은 rf_depth.py 에서 Valid P@600 이 가장 높았던 값)
"""
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from features import CATEGORICAL, FEATURES, NUMERIC, TARGET

RANDOM_STATE = 42
MAX_DEPTH = 8
K_RATIO = 0.10
SCOREBOARD = Path("scoreboard.csv")
MODEL_NAME = "[최종 Test] 랜덤 포레스트"

# ── 0. 이미 평가했는지 먼저 확인 (test.csv 를 열기 전에!) ─────────────
if SCOREBOARD.exists():
    board = pd.read_csv(SCOREBOARD, encoding="utf-8-sig")
    if (board["모델"] == MODEL_NAME).any():
        sys.exit("이미 Test 평가 기록이 있습니다. Test 는 한 번만 평가하므로 멈춥니다.")


# ── 점수 계산 함수 (train_models.py, rf_depth.py 와 같은 방법) ──────
def top_k_order(score):
    """위험 점수가 높은 순서. 점수가 같으면 원래 줄 순서 유지(stable)."""
    return np.argsort(-np.asarray(score), kind="stable")


def precision_at_k(y, score, k):
    return y[top_k_order(score)[:k]].mean()


def human_rule_score(df):
    """사람 규칙: PAY_0 큰 순, 같으면 한도 사용률 큰 순 → 순위를 점수로."""
    util = df["BILL_AMT1"] / df["LIMIT_BAL"]
    order = np.lexsort((util.to_numpy(), df["PAY_0"].to_numpy()))
    score = np.empty(len(df))
    score[order] = np.arange(len(df))
    return score


# ── 1. Train 으로만 학습 ───────────────────────────────────────
train = pd.read_csv("data/train.csv")
valid = pd.read_csv("data/valid.csv")
pipe = Pipeline([
    ("pre", ColumnTransformer(
        [("num", "passthrough", NUMERIC),
         ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)],
        remainder="drop",
    )),
    ("model", RandomForestClassifier(max_depth=MAX_DEPTH, random_state=RANDOM_STATE)),
])
pipe.fit(train[FEATURES], train[TARGET])

# 학습이 rf_depth.py 와 똑같이 되었는지 확인용 (Train·Valid 점수가 같아야 함)
y_tr, y_va = train[TARGET].to_numpy(), valid[TARGET].to_numpy()
p_train = precision_at_k(y_tr, pipe.predict_proba(train[FEATURES])[:, 1], int(len(train) * K_RATIO))
p_valid = precision_at_k(y_va, pipe.predict_proba(valid[FEATURES])[:, 1], int(len(valid) * K_RATIO))

# ── 2. Test 평가 (여기서 처음이자 마지막으로 test.csv 를 읽는다) ───────
test = pd.read_csv("data/test.csv")
y = test[TARGET].to_numpy()
K = int(len(test) * K_RATIO)  # 600

prob = pipe.predict_proba(test[FEATURES])[:, 1]
top = top_k_order(prob)[:K]
hits_model = int(y[top].sum())
p_model = hits_model / K

h_score = human_rule_score(test)
hits_human = int(y[top_k_order(h_score)[:K]].sum())
p_human = hits_human / K

# ── 3. 혼동행렬: 600번째 사람의 확률을 임계값으로 ────────────────────
threshold = prob[top[-1]]
pred = (prob >= threshold).astype(int)  # 임계값 이상 = '연체'로 예측
TP = int(((pred == 1) & (y == 1)).sum())
FP = int(((pred == 1) & (y == 0)).sum())
FN = int(((pred == 0) & (y == 1)).sum())
TN = int(((pred == 0) & (y == 0)).sum())
ties = int((prob == threshold).sum())

# ── 4. scoreboard.csv 에 한 줄만 추가 ──────────────────────────
memo = (f"Test P@600={p_model:.4f} ({hits_model}/600); "
        f"사람 규칙 Test P@600={p_human:.4f} ({hits_human}/600); "
        f"차이 {p_model - p_human:+.4f} ({hits_model - hits_human:+d}명); "
        f"임계값={threshold:.4f} TP={TP} FP={FP} FN={FN} TN={TN}; Test 1회 평가")
pd.DataFrame([{
    "시각": datetime.now().strftime("%Y-%m-%d %H:%M"),
    "모델": MODEL_NAME,
    "설정": f"max_depth={MAX_DEPTH}, 그 외 기본 설정, 특성 {len(FEATURES)}개, EDUCATION 원-핫, Train 으로 학습",
    "Train 점수": round(p_train, 4),
    "Valid Precision@K": round(p_valid, 4),
    "메모": memo,
}]).to_csv(SCOREBOARD, mode="a", header=not SCOREBOARD.exists(), index=False, encoding="utf-8-sig")

# ── 화면 출력 ─────────────────────────────────────────────────
print(f"[확인] Train P@1800={p_train:.4f}, Valid P@600={p_valid:.4f} (rf_depth.py 깊이 8과 같아야 함)")
print(f"\nTest {len(test):,}명, 실제 연체자 {y.sum():,}명 ({y.mean():.2%}), K={K}")
print(f"1) 모델     : 상위 600명 중 연체자 {hits_model}명 → Precision@600 = {p_model:.4f}")
print(f"2) 사람 규칙: 상위 600명 중 연체자 {hits_human}명 → Precision@600 = {p_human:.4f}")
print(f"   차이     : {p_model - p_human:+.4f} ({hits_model - hits_human:+d}명), 목표 +0.03 (+18명)")
print(f"3) 임계값(600번째 확률) = {threshold:.4f}, 임계값과 같은 확률의 사람 {ties}명, "
      f"'연체' 예측 {pred.sum()}명")
print(f"   TP={TP}  FP={FP}")
print(f"   FN={FN}  TN={TN}")
print(f"   재현율 = {TP}/{TP + FN} = {TP / (TP + FN):.4f}")
