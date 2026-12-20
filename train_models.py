"""기준선 2개 + 기본 모델 4개를 Train 으로 학습하고 Valid 로 평가하는 코드.

[중요] train.csv 와 valid.csv 만 읽는다. test.csv 는 읽지 않는다.
       튜닝은 하지 않는다. 모든 모델은 기본 설정 + random_state=42.

점수 기준
- Precision@K : 위험 점수가 높은 순으로 K명을 골랐을 때, 그중 실제 연체자 비율
                K = 세트 크기의 10% (Valid 600명, Train 1,800명)
- 정밀도·재현율·F1 : 모델이 '연체(1)' 라고 예측한 사람 기준 (확률 0.5 이상 = 연체)
- AUC : 순서를 얼마나 잘 세웠는지 (0.5 = 무작위, 1 = 완벽)
"""
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import CATEGORICAL, FEATURES, NUMERIC, TARGET

RANDOM_STATE = 42
K_RATIO = 0.10  # 상위 10% 를 점검
SCOREBOARD = Path("scoreboard.csv")

train = pd.read_csv("data/train.csv")
valid = pd.read_csv("data/valid.csv")
X_train, y_train = train[FEATURES], train[TARGET].to_numpy()
X_valid, y_valid = valid[FEATURES], valid[TARGET].to_numpy()
K_TRAIN = int(len(train) * K_RATIO)  # 1,800
K_VALID = int(len(valid) * K_RATIO)  # 600


# ── 점수 계산 함수 ────────────────────────────────────────────
def top_k_order(score):
    """위험 점수가 높은 순서의 줄 번호.
    점수가 같으면 원래 줄 순서를 유지한다(stable). → 실행할 때마다 같은 결과."""
    return np.argsort(-np.asarray(score), kind="stable")


def precision_at_k(y, score, k):
    """점수 상위 k명 중 실제 연체자 비율."""
    return y[top_k_order(score)[:k]].mean()


def ties_at_cut(score, k):
    """k번째 사람과 점수가 같은 사람 수. 많으면 '누가 600명 안에 드는지'가
    점수가 아니라 줄 순서로 정해진다는 뜻이라 주의가 필요하다."""
    s = np.asarray(score)
    cut = s[top_k_order(s)[k - 1]]
    return int((s == cut).sum())


# ── 기준선 ①: 무작위 순서 ─────────────────────────────────────
def random_score(df):
    # 세트마다 다른 난수를 쓰되, random_state=42 로 고정
    return np.random.default_rng(RANDOM_STATE).random(len(df))


# ── 기준선 ②: 사람 규칙 ───────────────────────────────────────
def human_rule_score(df):
    """PAY_0 큰 순, 같으면 한도 사용률(BILL_AMT1/LIMIT_BAL) 큰 순.
    한 개의 점수로 만들기 위해: 순서대로 줄 세운 뒤, 그 순위를 점수로 쓴다."""
    util = df["BILL_AMT1"] / df["LIMIT_BAL"]
    # np.lexsort 는 '마지막 키'를 1순위로 정렬한다 → (사용률, PAY_0) 순서로 넣음
    order = np.lexsort((util.to_numpy(), df["PAY_0"].to_numpy()))  # 작은 → 큰
    score = np.empty(len(df))
    score[order] = np.arange(len(df))  # 뒤에 올수록(위험할수록) 점수가 큼
    return score


# ── 모델 Pipeline 만들기 ───────────────────────────────────────
def make_pipeline(model, scale):
    """FEATURES 만 쓰고(SEX·MARRIAGE·AGE 는 자동으로 빠짐),
    EDUCATION 은 원-핫 인코딩, 숫자 열은 scale=True 일 때만 표준화한다.
    모든 기준값(평균·표준편차·범주 목록)은 fit 할 때 Train 에서만 구해진다."""
    pre = ColumnTransformer(
        [
            ("num", StandardScaler() if scale else "passthrough", NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ],
        remainder="drop",  # FEATURES 에 없는 열은 버린다
    )
    return Pipeline([("pre", pre), ("model", model)])


MODELS = {
    "로지스틱 회귀": (LogisticRegression(random_state=RANDOM_STATE), True),
    "결정 트리": (DecisionTreeClassifier(random_state=RANDOM_STATE), False),
    "K-최근접 이웃": (KNeighborsClassifier(), True),  # 무작위 요소가 없어 random_state 없음
    "랜덤 포레스트": (RandomForestClassifier(random_state=RANDOM_STATE), False),
}

# ── 실행 ─────────────────────────────────────────────────────
rows = []      # 화면에 보여 줄 표
board = []     # scoreboard.csv 에 남길 줄
now = datetime.now().strftime("%Y-%m-%d %H:%M")


def record(name, setting, s_train, s_valid, y_pred=None, memo_extra=""):
    p_tr = precision_at_k(y_train, s_train, K_TRAIN)
    p_va = precision_at_k(y_valid, s_valid, K_VALID)
    auc = roc_auc_score(y_valid, s_valid)
    if y_pred is not None:
        prec = precision_score(y_valid, y_pred, zero_division=0)
        rec = recall_score(y_valid, y_pred)
        f1 = f1_score(y_valid, y_pred)
    else:
        prec = rec = f1 = np.nan  # 기준선은 '연체/정상' 예측을 하지 않아 계산 안 함
    ties = ties_at_cut(s_valid, K_VALID)
    rows.append({
        "모델": name, "Train P@1800": p_tr, "Valid P@600": p_va,
        "연체자 수(600명 중)": int(round(p_va * K_VALID)),
        "정밀도": prec, "재현율": rec, "F1": f1, "AUC": auc, "600번째 동점자": ties,
    })
    memo = (f"Valid 정밀도={prec:.4f} 재현율={rec:.4f} F1={f1:.4f} AUC={auc:.4f}; "
            f"600번째 동점자 {ties}명" + (f"; {memo_extra}" if memo_extra else ""))
    board.append({
        "시각": now, "모델": name, "설정": setting,
        "Train 점수": round(p_tr, 4), "Valid Precision@K": round(p_va, 4), "메모": memo,
    })


# 기준선 (학습하지 않음)
record("기준선①: 무작위", "random_state=42, 학습 없음",
       random_score(train), random_score(valid), memo_extra="기대값은 연체 비율 0.2212")
record("기준선②: 사람 규칙", "PAY_0 큰 순 → 같으면 BILL_AMT1/LIMIT_BAL 큰 순, 학습 없음",
       human_rule_score(train), human_rule_score(valid))

# 모델 (Train 으로 학습 → Valid 로 평가)
for name, (model, scale) in MODELS.items():
    pipe = make_pipeline(model, scale)
    pipe.fit(X_train, y_train)
    s_tr = pipe.predict_proba(X_train)[:, 1]  # 연체 확률 = 위험 점수
    s_va = pipe.predict_proba(X_valid)[:, 1]
    setting = f"기본 설정, 특성 {len(FEATURES)}개, EDUCATION 원-핫" + (", 숫자 표준화" if scale else "")
    record(name, setting, s_tr, s_va, y_pred=pipe.predict(X_valid))

# ── scoreboard.csv 에 한 줄씩 추가 ─────────────────────────────
pd.DataFrame(board).to_csv(
    SCOREBOARD, mode="a", header=not SCOREBOARD.exists(), index=False, encoding="utf-8-sig"
)

# ── 화면 출력 ─────────────────────────────────────────────────
result = pd.DataFrame(rows).set_index("모델")
human = result.loc["기준선②: 사람 규칙", "Valid P@600"]
result["사람 규칙 대비"] = result["Valid P@600"] - human
pd.set_option("display.width", 200)
print(f"Valid {len(valid):,}명 중 연체자 {y_valid.sum():,}명 ({y_valid.mean():.2%}), K={K_VALID}")
print(result.round(4).to_string())
print(f"\n목표: 사람 규칙 {human:.4f} + 0.03 = {human + 0.03:.4f} 이상")
