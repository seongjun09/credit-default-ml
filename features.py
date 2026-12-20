"""모델에 넣을 열과 뺄 열을 한곳에 정해 두는 파일.

모든 모델의 Pipeline 은 이 목록을 가져다 쓴다.
(모델마다 따로 적으면 실수로 빠지거나 들어갈 수 있기 때문)
"""

TARGET = "default payment next month"  # 정답 열 (1 = 다음 달 연체)

# 공정성 이유로 모델 특성에서 빼는 열.
# CSV 파일에는 남아 있지만, Pipeline 에서는 쓰지 않는다.
EXCLUDED = ["SEX", "MARRIAGE", "AGE"]

# 숫자 크기에 뜻이 없는 범주 열 → Pipeline 에서 원-핫 인코딩
CATEGORICAL = ["EDUCATION"]

# 숫자 그대로 쓰는 열
# PAY_ 열(-2·0 포함)은 그대로 둔다. (사용자 결정)
NUMERIC = (
    ["LIMIT_BAL"]
    + ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    + [f"BILL_AMT{i}" for i in range(1, 7)]
    + [f"PAY_AMT{i}" for i in range(1, 7)]
)

# 모델에 실제로 들어가는 열 전체
FEATURES = NUMERIC + CATEGORICAL

# 실수 방지: 뺄 열이 특성 목록에 섞여 있으면 바로 멈춘다.
assert not set(EXCLUDED) & set(FEATURES), "뺄 열이 특성 목록에 들어 있음"
