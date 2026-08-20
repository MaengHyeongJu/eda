# External Data

## Geopolitical Risk Index (`gpr_monthly.csv`)

- **Source**: Caldara, D. and Iacoviello, M. (2022), "Measuring Geopolitical
  Risk," *American Economic Review*, 112(4), 1194-1225.
- **Download**: https://www.matteoiacoviello.com/gpr.htm
  (`data_gpr_export.xls`, retrieved 2026-07-30)
- **Frequency**: Monthly, 1900-present.
- **Columns used**:
  - `GPR` — headline Geopolitical Risk Index (avg=100 over 1985-2019)
  - `GPRT` — Threats sub-index
  - `GPRA` — Acts (materialized events) sub-index
- **Why**: none of the provided 113 variables capture geopolitical shocks.
  The 2022 Henry Hub spike coincides with the Russia-Ukraine war
  (GPR jumps from ~100 baseline to 319 in March 2022, near the series'
  all-time high) -- a real external driver missing from the given dataset,
  per guide.txt's note that external data may be added as input variables.
- **Result**: correlation with target is weak (r=0.06-0.10 across horizons) and
  it was NOT selected by the LASSO+RF consensus feature selection for any
  horizon. Kept in the pipeline (documented, available) but not used by the
  final model -- Henry Hub is a domestic US benchmark that's insensitive to
  most geopolitical risk events; only the 2022 war transmitted through the
  LNG-export channel, and one occurrence isn't enough signal to generalize.

## European Natural Gas Price / TTF proxy (`ttf_eu_gas_price.csv`)

- **Source**: IMF Primary Commodity Price System, "Global price of Natural
  gas, EU" via FRED.
- **Download**: https://fred.stlouisfed.org/series/PNGASEUUSDM
  (series ID `PNGASEUUSDM`, retrieved 2026-07-30)
- **Unit**: $/MMBtu, monthly.
- **Why**: the 2022 spike was driven by the US-Europe LNG arbitrage (US
  exporters redirecting cargoes to Europe as EU gas prices spiked well
  before the actual invasion -- EU price already at $30/MMBtu in Oct 2021
  vs ~$3.6/MMBtu Henry Hub at the time), so a European price series is a
  more market-specific, mechanistically-linked signal than a broad
  geopolitical index.
- **Result**: modest but real correlation (level r=0.24, MoM-diff r=0.18 at
  lag 0, decaying at longer lags -- i.e. mostly contemporaneous, not a clean
  leading indicator over the full 2003-2024 sample). See model.py output for
  whether it was selected by feature selection for the final model.

## Country-level Geopolitical Risk (`gpr_country_monthly.csv`)

- **Source**: same Caldara & Iacoviello dataset as above, country-specific
  sub-indices (`GPRC_RUS`, `GPRC_UKR`, `GPRC_SAU`).
- **Why revisited**: the aggregate GPR washes out into noise because most
  historical geopolitical risk spikes (many countries, many years) have
  nothing to do with gas markets. Isolating Russia/Ukraine risk was a
  natural next idea given the 2022 war was the actual driver.
- **Result**: `GPRC_RUS` and `GPRC_UKR` do spike dramatically in Feb-Mar 2022
  (from a baseline near 0.5-1 up to ~8.8, close to their series-max) but
  their correlation with the target is still ~0 (r=-0.03 to 0.04) across the
  full sample -- Russia/Ukraine risk has spiked many times since 2003 for
  reasons unrelated to gas (2008 war, 2014 Crimea, etc.), so even the
  country-specific series isn't a stable *statistical* predictor, only a
  good *narrative* explanation for this one episode. Kept for the report's
  inflection-point explanation, not fed into the forecasting model.
- **Interesting side-finding**: `GPRC_SAU` (Saudi Arabia risk) has a real
  correlation with the target (r=-0.31 to -0.35 across h=1..3) -- stronger
  than the European gas price's diff correlation. Plausibly an oil-market/
  demand-sentiment channel rather than a direct gas mechanism; tried as a
  model feature below.

## US LNG Export Volume (`lng_export_monthly.csv`)

- **Source**: EIA, "U.S. Liquefied Natural Gas Exports" (MMcf), monthly.
- **Download**: https://www.eia.gov/dnav/ng/hist_xls/N9133US2m.xls
- **Why**: the actual physical mechanism behind the EU/US arbitrage story --
  more direct than the TTF/HH price ratio. Also explains events a price-only
  model can't: e.g. the June 2022 Freeport LNG terminal explosion visibly
  drops export volume (~350k -> ~300k MMcf/month) *and* Henry Hub price,
  because export demand was suddenly cut -- the opposite sign from what a
  naive "supply shock = price up" prior would suggest.

## Coal Price (`coal_price_monthly.csv`)

- **Source**: IMF Primary Commodity Price System, Australian coal price via FRED.
- **Download**: https://fred.stlouisfed.org/series/PCOALAUUSDM
- **Why**: fuel-switching in power generation (coal vs. gas) is a textbook
  substitution channel; none of the provided 113 variables include a coal
  price (`BCOMGC_INDX` is gold, not coal).

## Asian LNG Price / JKM proxy (`jkm_asia_lng_monthly.csv`)

- **Source**: IMF Primary Commodity Price System, Japan LNG price via FRED.
- **Download**: https://fred.stlouisfed.org/series/PNGASJPUSDM
- **Why**: TTF only captures European demand pull; Asia (Japan/Korea, the
  JKM market) is the other major destination for US LNG cargoes. Together
  they triangulate global LNG demand tightness more completely than either
  alone.

## ONI - Oceanic Nino Index (`oni_monthly.csv`)

- **Source**: NOAA Climate Prediction Center / PSL, monthly ONI (El Nino/La
  Nina index, 3-month running mean of sea surface temp anomaly).
- **Download**: https://psl.noaa.gov/data/correlation/oni.data
- **Why**: unlike the temperature features already in the dataset (which are
  contemporaneous), ENSO phase is known months in advance and is a
  documented driver of US winter severity -- a genuine *leading* climate
  indicator rather than a same-month one.
