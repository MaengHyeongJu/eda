"""
프로젝트 전역 설정 파일

경로, 목표변수명, 각 분석 단계(EDA/변곡점분석/모델링)에서 공통으로 쓰는 상수를
한 곳에서 관리합니다. 값을 바꾸고 싶을 때 이 파일만 수정하면 됩니다.
"""
import os

# ── 경로 ────────────────────────────────────────────────────────────────
DATA_DIR = "data"                   # 원본 데이터(train/test csv)가 있는 경로
FIG_DIR = "outputs/figures"         # 그래프(png) 저장 경로
TABLE_DIR = "outputs/tables"        # 표(csv) 저장 경로
EXTERNAL_DIR = "external_data"      # 외부 데이터(csv) 저장 경로

# outputs/는 결과물이라 저장소에는 올리지 않으므로, 처음 실행할 때 자동 생성한다.
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TABLE_DIR, exist_ok=True)

# ── 데이터 공통 ──────────────────────────────────────────────────────────
TARGET = "Natural_Gas_US_Henry_Hub_Gas"  # 예측 목표 변수명
HORIZONS = [1, 2, 3]                     # 예측 시계(몇 개월 후를 예측할지) 목록

# ── EDA(eda.py) 설정 ────────────────────────────────────────────────────
# 시계열 그래프를 그릴 때 묶어서 보여줄 변수 그룹
VAR_GROUPS = {
    "commodities": [
        "Brent_Crude_Oil", "WTI_Crude_Oil", "Heating_Oil_Price_USA",
        "Electricity_Price_USA",
    ],
    "ng_supply_demand": [
        "Natural_Gas_Imports_From_Canada_USA", "Natural_Gas_Imports_USA",
        "Natural_Gas_Rotary_Rig_Count_USA", "Natural_Gas_Total_Consumption_USA",
        "Total_Natural_Gas_Marketed_Production_USA",
        "Total_Natural_Gas_Underground_Storage_Volume_USA",
        "EU_Aggregated_Gas_Storage_Inventory", "EU_Aggregated_LNG_System_Inventory",
    ],
    "markets": [
        "BCOMNG_INDX", "DXY_INDX", "GSPC_INDX", "DJI_INDX", "USDEUR_FOREX",
    ],
    "macro": [
        "CPI_Energy_Seasonally_Adjusted_USA", "Fed_Fund_Effective_USA",
        "Kilian_Global_Economy_Index_WORLD", "PPI_Mining_Sector_USA",
    ],
    "climate": ["high_temperature", "low_temperature"],
}

# 목표변수 그래프에 음영으로 표시할 주요 위기 구간 (시작일, 종료일, 라벨)
CRISIS_PERIODS = [
    ("2008-07-01", "2009-06-30", "2008 Financial Crisis"),
    ("2020-02-01", "2020-06-30", "COVID-19 Shock"),
    ("2021-09-01", "2022-12-31", "2021-22 Energy Crisis"),
]

# ── 변곡점/lead-lag 분석(inflection_analysis.py) 설정 ─────────────────────
MAX_LAG = 6      # lead-lag 상관분석에서 확인할 최대 시차(개월)
N_DRIVERS = 12   # 변곡점 원인 후보로 살펴볼 상위 상관변수 개수
PRE_WINDOW = 3   # 변곡점 직전 몇 개월간의 변화를 "원인 후보"로 볼지

# ── 피처 엔지니어링(model.py) 설정 ─────────────────────────────────────────
# 상관관계 상위 변수 중, 서로 다중공선성이 크지 않도록 고른 거시/원자재 변수
# (lag0 및 변화량(diff1) 피처로 가공됨)
EXOG_DRIVERS = [
    "BCOMCL_INDX", "BCOMNG_INDX", "CLI_Comp_Construction_Production_CHN",
    "Kilian_Global_Economy_Index_WORLD", "Total_Natural_Gas_Marketed_Production_USA",
    "CPI_Index_Seasonally_Adjusted_USA", "DXY_INDX",
]

# 외부데이터 csv 파일 목록: (파일명, 날짜 컬럼명, 가져올 값 컬럼들)
# 출처/채택-기각 근거는 external_data/README.md 참고
EXTERNAL_SOURCES = [
    ("gpr_monthly.csv", "month", ["GPR", "GPRT", "GPRA"]),
    ("gpr_country_monthly.csv", "month", ["GPRC_SAU"]),
    ("ttf_eu_gas_price.csv", "month", ["ttf_eu_price"]),
    ("lng_export_monthly.csv", "month", ["lng_export_mmcf"]),
    ("coal_price_monthly.csv", "month", ["coal_price_aus"]),
    ("jkm_asia_lng_monthly.csv", "month", ["jkm_asia_lng_price"]),
    ("oni_monthly.csv", "month", ["oni"]),
]

# ── 모델 하이퍼파라미터(model.py) 설정 ─────────────────────────────────────
# GridSearchCV 탐색 전, 기본값으로 쓰이는 하이퍼파라미터
GBR_DEFAULTS = dict(max_depth=2, n_estimators=150, learning_rate=0.05,
                     subsample=0.8, min_samples_leaf=5)
XGB_DEFAULTS = dict(max_depth=2, n_estimators=150, learning_rate=0.05,
                     subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                     reg_lambda=1.0)

# GridSearchCV가 탐색할 하이퍼파라미터 후보 범위
GBR_GRID = {"max_depth": [1, 2], "n_estimators": [100, 200],
            "learning_rate": [0.03, 0.06], "min_samples_leaf": [3, 10]}
XGB_GRID = {"max_depth": [2, 3], "n_estimators": [100, 200],
            "learning_rate": [0.03, 0.06], "min_child_weight": [1, 5]}

# ── 외부데이터 수집(fetch_external_data.py) 설정 ───────────────────────────
FETCH_START, FETCH_END = "2003-01-01", "2024-12-31"  # 수집할 데이터 기간
