# 프로젝트 규칙

## 목표
- 질문: 카드사 리스크관리팀 심사역이 매달 점검할 수 있는 고객 K명(전체의 10%, 테스트셋 기준 600명) 안에 실제 연체자를 최대한 많이 넣으려면, 누구부터 점검해야 하는가?
- 1순위 지표: Precision@K (테스트셋 기준 Precision@600)
- 목표: 사람 규칙보다 0.03 이상 높게 (600명 중 연체자 18명 이상 더 찾기)
- 사람 규칙(학생이 직접 정함): 지난달 연체 개월 수(PAY_0)가 큰 순, 같으면 한도 사용률(BILL_AMT1 / LIMIT_BAL)이 높은 순

## 데이터
- 출처: UCI Default of Credit Card Clients (id=350), CC BY 4.0
- 불러오기: `ucimlrepo`의 `fetch_ucirepo(id=350)` 사용. 원본 데이터 파일은 저장소에 올리지 않는다.
- 정답 열: default payment next month (1 = 연체)
- 분할: Train / Valid / Test, 정답 비율을 유지하는 층화 분할, random_state=42
- 분할 직후 data/train.csv, data/valid.csv, data/test.csv 로 저장한다.

## 절대 규칙
- data/test.csv 는 내가 '최종 판정'이라고 말하기 전까지 절대 읽지 않는다. test.csv 를 읽는 코드는 한 곳에만 둔다.
- 전처리는 Pipeline 으로 묶고, 기준값(평균, 중앙값, 스케일 등)은 Train 에서만 구한다.
- random_state=42 로 고정한다.
- SEX, MARRIAGE, AGE는 모델 특성에서 뺀다(공정성 이유)
- 설명서에 없는 코드 값(PAY_ 열의 -2·0, EDUCATION 0·5·6, MARRIAGE 0)은 처리하기 전에 개수를 먼저 보여 주고, 처리 방법은 내가 정한다.

## 작업 방식
- 모델 결과는 scoreboard.csv 에 한 줄씩 남긴다. (열: 시각, 모델, 설정, Train 점수, Valid Precision@K, 메모)
- 코드를 실행하기 전에 무엇을 할지 3줄로 먼저 설명한다.
- 주석과 설명은 한국어로, 고등학생이 이해할 수 있게 쓴다.
- 내가 요청하지 않은 모델이나 라이브러리를 추가하지 않는다.
- 점수 차이가 0.01보다 작으면 "우열을 가리기 어렵다"고 말하고, 필요하면 교차 검증을 제안한다.
- 점수가 지나치게 높게 나오면 먼저 정답 누수를 의심하고 알려 준다.
