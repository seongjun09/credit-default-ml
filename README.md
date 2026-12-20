# credit-default-ml

카드사 심사역이 매달 점검하는 고객 600명(10%) 안에 실제 연체자를 최대한 많이 넣도록, 연체 위험 순서를 정하는 모델을 만들고 사람 규칙과 비교한 프로젝트입니다.

## 데이터 출처

- **Default of Credit Card Clients** — UCI Machine Learning Repository (id=350)
- https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
- 라이선스: **CC BY 4.0**
- 원본 데이터 파일은 저장소에 올리지 않습니다. `ucimlrepo` 로 실행할 때마다 받아 옵니다.

## 실행 환경

- Python 3.11.9

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

macOS에서 데이터를 받을 때 SSL 인증서 오류가 나면, 먼저 아래 줄을 실행합니다.

```bash
export SSL_CERT_FILE=$(.venv/bin/python -c "import certifi; print(certifi.where())")
```

## 실행 순서

0. **(처음 한 번) `split.py`**: 데이터를 받아 Train/Valid/Test(60/20/20)로 나누고 `data/` 에 저장합니다.
   `data/` 는 저장소에 없으므로 아래 단계 전에 꼭 실행해야 합니다.
1. **`train_models.py`**: 기준선 2개(무작위, 사람 규칙)와 기본 모델 4개를 Train 으로 학습하고 Valid 로 평가합니다.
2. **`rf_depth.py`**: 랜덤 포레스트의 `max_depth` 를 바꿔 가며 과적합을 확인합니다. (`figures/03_overfit_rf_depth.png`)
3. **`evaluate_test.py`**: 최종 모델(랜덤 포레스트 `max_depth=8`)을 Test 로 **한 번만** 평가합니다.

모든 결과는 `scoreboard.csv` 에 한 줄씩 남습니다.

- `train_models.py` 는 실행할 때마다 `scoreboard.csv` 에 6줄을 추가합니다.
- `evaluate_test.py` 는 `scoreboard.csv` 에 Test 기록이 이미 있으면 test.csv 를 열지 않고 멈춥니다.
  (이 저장소의 `scoreboard.csv` 에는 이미 기록이 있습니다.)

그 밖의 파일: `load_data.py`(데이터 불러오기·기본 확인), `eda.py`(탐색 그래프 2개), `features.py`(모델에 쓸 열 목록).
