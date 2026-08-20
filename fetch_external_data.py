"""
외부 데이터 수집 스크립트 (재현용)
external_data/*.csv 는 이미 이 스크립트의 실행 결과가 저장되어 있으므로
다시 실행할 필요는 없지만, 데이터 출처와 수집 과정을 코드로 남겨 재현 가능하게 함.
각 소스의 채택/기각 사유는 external_data/README.md 참고.
"""
import urllib.request

import pandas as pd

from config import EXTERNAL_DIR, FETCH_END, FETCH_START

START, END = FETCH_START, FETCH_END


def fetch_gpr():
    """Caldara & Iacoviello Geopolitical Risk Index를 내려받는다 (월간).
    종합 지수(gpr_monthly.csv)와 국가별 세분화 지수(gpr_country_monthly.csv,
    러시아/우크라이나/사우디)를 각각 별도 csv로 저장한다."""
    url = "https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls"
    df = pd.read_excel(url, sheet_name="Sheet1")
    df = df[(df["month"] >= START) & (df["month"] <= END)].reset_index(drop=True)

    df[["month", "GPR", "GPRT", "GPRA"]].to_csv(f"{EXTERNAL_DIR}/gpr_monthly.csv", index=False)
    df[["month", "GPRC_RUS", "GPRC_UKR", "GPRC_SAU"]].to_csv(
        f"{EXTERNAL_DIR}/gpr_country_monthly.csv", index=False)


def fetch_ttf_eu_gas():
    """유럽 천연가스 가격을 내려받는다 (IMF Primary Commodity Price, FRED
    시리즈 PNGASEUUSDM). US-EU LNG 재정거래 신호(ttf_to_hh_ratio)의 원재료."""
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=PNGASEUUSDM"
    df = pd.read_csv(url, parse_dates=["observation_date"])
    df.columns = ["month", "ttf_eu_price"]
    df = df[(df["month"] >= START) & (df["month"] <= END)]
    df.to_csv(f"{EXTERNAL_DIR}/ttf_eu_gas_price.csv", index=False)


def fetch_lng_export():
    """미국 LNG 수출 물량(EIA, MMcf/월)을 내려받는다. 2016년 이후 수출 붐과
    2022년 6월 Freeport LNG 폭발사고로 인한 수출량 감소를 확인할 수 있다."""
    url = "https://www.eia.gov/dnav/ng/hist_xls/N9133US2m.xls"
    df = pd.read_excel(url, sheet_name="Data 1", skiprows=2)
    df.columns = ["month", "lng_export_mmcf"]
    df["month"] = df["month"].values.astype("datetime64[M]")
    df = df[(df["month"] >= START) & (df["month"] <= END)]
    df.to_csv(f"{EXTERNAL_DIR}/lng_export_monthly.csv", index=False)


def fetch_coal_price():
    """호주 석탄가격을 내려받는다 (IMF Primary Commodity Price, FRED 시리즈
    PCOALAUUSDM). 발전용 연료전환(coal↔gas) 신호로 시도했으나 최종 모델에는
    채택되지 않았다 (external_data/README.md 참고)."""
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=PCOALAUUSDM"
    df = pd.read_csv(url, parse_dates=["observation_date"])
    df.columns = ["month", "coal_price_aus"]
    df = df[(df["month"] >= START) & (df["month"] <= END)]
    df.to_csv(f"{EXTERNAL_DIR}/coal_price_monthly.csv", index=False)


def fetch_jkm_asia_lng():
    """아시아(일본) LNG 가격, JKM 프록시를 내려받는다 (IMF Primary Commodity
    Price, FRED 시리즈 PNGASJPUSDM). TTF와 상관 0.92로 중복 정보라 기각됐다."""
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=PNGASJPUSDM"
    df = pd.read_csv(url, parse_dates=["observation_date"])
    df.columns = ["month", "jkm_asia_lng_price"]
    df = df[(df["month"] >= START) & (df["month"] <= END)]
    df.to_csv(f"{EXTERNAL_DIR}/jkm_asia_lng_monthly.csv", index=False)


def fetch_oni():
    """ONI(Oceanic Nino Index, 엘니뇨/라니냐 지수)를 내려받는다 (NOAA PSL,
    고정폭 텍스트 형식). 결측값 표기(-99.9 등)는 걸러내고 연-월별 표로 정리한다."""
    url = "https://psl.noaa.gov/data/correlation/oni.data"
    text = urllib.request.urlopen(url, timeout=15).read().decode()

    rows = []
    for line in text.splitlines()[1:]:
        parts = line.split()
        if not parts or not parts[0].isdigit():
            continue
        year, values = int(parts[0]), parts[1:13]
        if len(values) < 12:
            continue
        for m, v in enumerate(values, start=1):
            v = float(v)
            if v < -90:  # missing-value sentinel
                continue
            rows.append({"month": pd.Timestamp(year=year, month=m, day=1), "oni": v})

    df = pd.DataFrame(rows)
    df = df[(df["month"] >= START) & (df["month"] <= END)].reset_index(drop=True)
    df.to_csv(f"{EXTERNAL_DIR}/oni_monthly.csv", index=False)


FETCHERS = {
    "gpr": fetch_gpr,
    "ttf_eu_gas": fetch_ttf_eu_gas,
    "lng_export": fetch_lng_export,
    "coal_price": fetch_coal_price,
    "jkm_asia_lng": fetch_jkm_asia_lng,
    "oni": fetch_oni,
}


def main():
    """FETCHERS에 등록된 6개 외부데이터 수집 함수를 순서대로 전부 실행한다."""
    for name, fn in FETCHERS.items():
        print(f"[fetch] {name} ...")
        fn()
    print("Done. See external_data/README.md for source/rationale per file.")


if __name__ == "__main__":
    main()
