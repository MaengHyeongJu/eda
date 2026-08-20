# Henry Hub 천연가스 가격 예측

Henry Hub 천연가스 현물가격의 향후 3개월(t+1, t+2, t+3) 추세를 예측하고,
가격을 움직이는 변수들의 물리적 관계를 분석하는 프로젝트입니다.

- **데이터**: 2003-09 ~ 2024-08, 월간, 114개 변수 (train 204개월 / test 48개월)
- **방법론**: EDA → 변곡점/lead-lag 분석 → 피처 엔지니어링 → 외부데이터 검토 →
  LASSO+RF 피처선택 → 하이퍼파라미터 튜닝 → 성능가중 앙상블 → walk-forward 검증
- **최종 성능 (test MAPE)**: h=1 **16.52%**, h=2 **22.18%**, h=3 **28.12%**

## 폴더 구성

```
.
├── main.py, config.py, eda.py, inflection_analysis.py, model.py, fetch_external_data.py
│                                  # 분석/모델링 소스코드 (config.py에 설정값이 모여 있음)
├── submission_notebook.ipynb     # 전체 과정을 정리한 노트북 (실행 완료 상태로 저장됨)
├── data/                         # 원본 데이터 (train/test/metadata/제출양식)
├── external_data/                # 외부데이터 6종 출처/채택-기각 근거 (README.md)
│                                  # csv 자체는 git에 올리지 않음 -> fetch_external_data.py로 생성
├── outputs/                      # 실행 결과물 (표/그래프) -- git에는 올리지 않음, 실행하면 생성됨
├── docker/, docker-compose.yml   # 재현 실행용 Docker 환경
└── requirements.txt              # Docker 없이 로컬 실행할 경우 필요한 패키지
```

## 실행 방법

### 1) Docker (권장)

```bash
docker compose up -d
```

브라우저에서 `http://localhost:8888` 접속 → 비밀번호 `1111` → JupyterLab에서
`submission_notebook.ipynb`를 열어 위에서부터 실행(Run All).

터미널에서 파이프라인만 실행하려면:

```bash
docker compose exec jupyter python main.py all
```

### 2) 로컬 Python

```bash
pip install -r requirements.txt
python fetch_external_data.py   # 최초 1회만 (외부데이터 수집, 인터넷 필요)
python main.py all              # EDA + 변곡점분석 + 모델링 전체 실행 (약 1~2분)
```

단계별 실행:

```bash
python main.py eda          # 결측치 처리 / 시계열 플롯 / 상관관계 분석
python main.py inflection   # 변곡점 탐지 / lead-lag 분석
python main.py model        # 피처엔지니어링 / 모델 학습 / 예측 제출
```

## 결과 확인

- 최종 예측 파일: `outputs/tables/submission.csv` (date, pred_1, pred_2, pred_3)
- 호라이즌별 MAPE: `outputs/tables/model_test_metrics.csv`
- 선택된 피처 목록: `outputs/tables/model_selected_features.csv`
- 분석 그래프: `outputs/figures/*.png`
- 실행 로그 + 해석 전체: `submission_notebook.ipynb`

## 주요 발견

- 목표변수는 원자재지수(원유 관련, corr 0.88)와 가장 강한 상관을 보이며, 원유·가스
  에너지시장의 동조화를 시사
- 레벨(level) 기준 상관관계 대부분은 두 시계열이 같은 추세를 공유해 생기는 착시이며,
  월간 변화량(diff) 기준으로는 대부분 사라짐 — `BCOMNG_INDX`만 실질적 선행성(lag=1, 0.46) 유지
- 52개 피처 중 LASSO+RF 컨센서스로 9~12개만 선택 (과적합 방지) — target lag, 계절성,
  재고 계절편차가 전 호라이즌에서 공통 선택됨
- 외부데이터 8개(GPR, TTF, LNG수출, 석탄가격, JKM, ONI 등)를 검토해 TTF(유럽 가스가격)
  하나만 채택 — 나머지는 이미 선택된 상위 피처가 설명력을 대부분 흡수해 한계기여도 소멸
- 2022년 에너지위기 같은 스파이크 구간은 21년 표본에서 사례가 2회(2008, 2022)뿐이라
  구조적으로 예측이 어려움 — 검토한 외부 레퍼런스 연구도 동일한 한계를 보고함
