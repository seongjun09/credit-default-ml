"""UCI 신용카드 연체 데이터(id=350)를 불러와 기본 정보를 확인하는 코드.

- 아직 Train/Valid/Test 로 나누지 않는다. (분할은 다음 단계)
- 원본 데이터 파일은 저장하지 않는다. (저장소에 올리지 않기 위해)

macOS에서 SSL 인증서 오류가 나면, 실행 전에 아래처럼 인증서 위치를 알려 준다.
  export SSL_CERT_FILE=$(.venv/bin/python -c "import certifi; print(certifi.where())")
"""
import pandas as pd
from ucimlrepo import fetch_ucirepo

TARGET = "default payment next month"  # 정답 열 (1 = 다음 달 연체)


def load_data() -> pd.DataFrame:
    """데이터를 받아서, X1~X23·Y 열 이름을 알아보기 쉬운 이름으로 바꿔 돌려준다."""
    dataset = fetch_ucirepo(id=350)

    # variables 표에는 'X1 → LIMIT_BAL' 같은 대응 관계가 들어 있다.
    # 이 표를 그대로 써서 이름을 바꾼다. (손으로 적으면 오타가 날 수 있으므로)
    var = dataset.variables.dropna(subset=["description"])
    rename_map = dict(zip(var["name"], var["description"]))

    X = dataset.data.features.rename(columns=rename_map)
    y = dataset.data.targets.rename(columns=rename_map)
    df = pd.concat([X, y], axis=1)

    # 이름이 바뀌지 않고 남은 열이 있는지 확인 (있으면 바로 멈춘다)
    leftover = [c for c in df.columns if c.startswith("X") or c == "Y"]
    assert not leftover, f"이름이 안 바뀐 열: {leftover}"
    return df


if __name__ == "__main__":
    df = load_data()

    print("=== 1. 크기 ===")
    print(f"행 {df.shape[0]:,}개, 열 {df.shape[1]}개 (특성 {df.shape[1] - 1}개 + 정답 1개)")

    print("\n=== 2. 정답 비율 ===")
    counts = df[TARGET].value_counts().sort_index()
    for value, n in counts.items():
        label = "연체" if value == 1 else "정상"
        print(f"{value} ({label}): {n:,}명 ({n / len(df):.2%})")

    print("\n=== 3. 결측 개수 ===")
    na = df.isna().sum()
    print(f"전체 결측 {na.sum()}개")
    if na.sum() > 0:
        print(na[na > 0])

    # 설명서에 없는 코드 값이 있는지 보려고 값별 개수를 센다.
    # (처리 방법은 아직 정하지 않는다. 개수만 보여 준다.)
    for col in ["PAY_0", "EDUCATION", "MARRIAGE"]:
        print(f"\n=== 4. {col} 값별 개수 ===")
        print(df[col].value_counts().sort_index().to_string())
