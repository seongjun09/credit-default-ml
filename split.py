"""데이터를 Train / Valid / Test (60 / 20 / 20) 로 나눠 data/ 폴더에 저장하는 코드.

[중요] 이 파일은 test.csv 를 '쓰기'만 한다. 다시 읽지 않는다.
       test.csv 는 '최종 판정' 때만, 따로 정한 한 곳에서만 읽는다.

macOS에서 SSL 인증서 오류가 나면, 실행 전에 아래처럼 인증서 위치를 알려 준다.
  export SSL_CERT_FILE=$(.venv/bin/python -c "import certifi; print(certifi.where())")
"""
from pathlib import Path

from sklearn.model_selection import train_test_split

from load_data import TARGET, load_data

RANDOM_STATE = 42
DATA_DIR = Path("data")

# ── 1. 데이터 불러오기 ─────────────────────────────────────────
df = load_data()

# ── 2. 설명서에 없는 코드 값 합치기 (사용자가 정한 방법) ──────────
# EDUCATION: 설명서에는 1=대학원, 2=대학, 3=고등학교, 4=기타 만 있다.
#            설명서에 없는 0·5·6 은 '기타(4)' 로 합친다.
# MARRIAGE : 설명서에는 1=기혼, 2=미혼, 3=기타 만 있다.
#            설명서에 없는 0 은 '기타(3)' 로 합친다.
# PAY_0 ~ PAY_6 열의 -2·0 은 바꾸지 않고 그대로 둔다.
#
# 이 작업은 '0이면 4로' 같은 고정 규칙이라 데이터에서 평균 같은 값을
# 배우지 않는다. 그래서 분할 전에 해도 정답 누수가 생기지 않는다.
#
# [나중에 할 일] EDUCATION 은 숫자 크기에 뜻이 없는 '범주'이다.
#   (예: 대학=2, 대학원=1 이라고 해서 대학이 대학원의 2배인 게 아니다)
#   그래서 모델을 만들 때 Pipeline 안에서 원-핫 인코딩한다.
#   원-핫 인코더도 Train 에서만 fit 한다.
#
# [결정] SEX, MARRIAGE, AGE 는 공정성 이유로 모델 특성에서 뺀다.
#   CSV 에는 그대로 남기고, Pipeline 에서만 뺀다. (features.py 참고)
#   MARRIAGE 0→3 합치기는 이 결정 전에 한 것이며, CSV 에만 남아 있다.
df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})

# ── 3. 층화 분할 (60 / 20 / 20) ──────────────────────────────
# '층화(stratify)' = 세 세트 모두 연체 비율이 원래(약 22%)와 같도록 나누기.
# 한 번에 세 개로 나눌 수 없어서 두 번 나눈다.
#   1단계: 전체 → (Train+Valid 80%) / Test 20%
#   2단계: Train+Valid 80% → Train 75% / Valid 25%  (전체 기준 60% / 20%)
train_valid, test = train_test_split(
    df, test_size=0.20, stratify=df[TARGET], random_state=RANDOM_STATE
)
train, valid = train_test_split(
    train_valid, test_size=0.25, stratify=train_valid[TARGET], random_state=RANDOM_STATE
)

# ── 4. 저장 ──────────────────────────────────────────────────
DATA_DIR.mkdir(exist_ok=True)
train.to_csv(DATA_DIR / "train.csv", index=False)
valid.to_csv(DATA_DIR / "valid.csv", index=False)
test.to_csv(DATA_DIR / "test.csv", index=False)  # 저장만 하고 다시 읽지 않는다

# ── 5. 확인 (파일을 다시 읽지 않고, 메모리에 있는 표로 확인) ─────────
print("합친 뒤 EDUCATION 값별 개수:", df["EDUCATION"].value_counts().sort_index().to_dict())
print("합친 뒤 MARRIAGE 값별 개수:", df["MARRIAGE"].value_counts().sort_index().to_dict())
print()
print(f"{'세트':<6}{'행 수':>8}{'비중':>8}{'연체 수':>8}{'정답 비율':>10}")
for name, part in [("Train", train), ("Valid", valid), ("Test", test)]:
    print(
        f"{name:<6}{len(part):>8,}{len(part) / len(df):>8.0%}"
        f"{int(part[TARGET].sum()):>8,}{part[TARGET].mean():>10.2%}"
    )
print(f"{'합계':<6}{len(train) + len(valid) + len(test):>8,}")
