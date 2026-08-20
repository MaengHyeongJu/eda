"""
Henry Hub 천연가스 가격 baseline 예측 모델
- direct multi-step (h=1,2,3개월) 회귀 모델
- feature: target lag/rolling, 계절성, 기후, EDA에서 도출한 상위 원자재/거시 변수
- 학습: train 구간(~2020-08)까지, 평가: test 구간(2020-09~2024-08) walk-forward 방식
"""
import inspect

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LassoCV, Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from config import (
    EXOG_DRIVERS, EXTERNAL_DIR, EXTERNAL_SOURCES, FIG_DIR, GBR_DEFAULTS,
    GBR_GRID, HORIZONS, TABLE_DIR, TARGET, XGB_DEFAULTS, XGB_GRID,
)

sns.set_theme(style="whitegrid", font_scale=0.9)


def load_full():
    """정제된 train/test를 합치고, config.EXTERNAL_SOURCES에 정의된 외부데이터
    (GPR/TTF/LNG수출/석탄/JKM/ONI)를 월(year-month) 단위로 병합해 반환한다.
    함께 train 마지막 날짜와 test 날짜 목록도 반환한다 (train/test 구분에 사용)."""
    train = pd.read_csv(f"{TABLE_DIR}/train_cleaned.csv", parse_dates=["date"])
    test = pd.read_csv(f"{TABLE_DIR}/test_cleaned.csv", parse_dates=["date"])
    full = pd.concat([train, test], ignore_index=True).sort_values("date").reset_index(drop=True)

    full["period"] = full["date"].dt.to_period("M")
    for fname, date_col, cols in EXTERNAL_SOURCES:
        ext = pd.read_csv(f"{EXTERNAL_DIR}/{fname}", parse_dates=[date_col])
        ext["period"] = ext[date_col].dt.to_period("M")
        full = full.merge(ext[["period"] + cols], on="period", how="left")
    full = full.drop(columns="period")

    return full, train["date"].max(), test["date"]


def seasonal_anomaly(series, month):
    """계절성 편차(anomaly)를 계산한다: value(t) - 같은 달의 과거 연도 평균값.

    미래 데이터 누출을 막기 위해 "이전 연도까지"의 값만으로 평균을 계산한다
    (expanding().mean() 후 1년만큼 shift). 예: 이번 5월 재고량이 과거 5월 평균보다
    얼마나 높거나 낮은지를 나타내며, 이 자체가 가격에 선행하는 물리적 신호가 된다.
    """
    clim = series.groupby(month).apply(lambda s: s.expanding().mean().shift(1))
    clim = clim.reset_index(level=0, drop=True).sort_index()
    return series - clim


def build_features(full):
    """전체 시계열(full)로부터 예측에 쓸 피처와 라벨(y1/y2/y3)을 만든다.

    타겟의 lag/이동평균/모멘텀, 계절성(월 sin/cos), 기후(원시값·계절편차·HDD/CDD),
    수급(재고 계절편차·재고소비비율·리그카운트 증가율), 외부데이터(GPR·TTF·LNG수출
    ·석탄·JKM·ONI) 파생변수, 거시/원자재 상위변수(lag0·변화량)를 모두 포함한다.
    y{h} = t+h 시점의 타겟값 (h=1,2,3개월 후 예측용 라벨)."""
    df = pd.DataFrame(index=full.index)
    df["date"] = full["date"]
    t = full[TARGET]
    month = full["date"].dt.month

    df["target_lag0"] = t
    for lag in [1, 2, 3, 6, 12]:
        df[f"target_lag{lag}"] = t.shift(lag)
    df["target_roll_mean3"] = t.rolling(3).mean()
    df["target_roll_std3"] = t.rolling(3).std()
    df["target_mom_diff1"] = t.shift(1) - t.shift(2)

    # momentum / acceleration: is the recent trend speeding up or slowing down
    df["target_accel"] = t.diff() - t.diff().shift(1)
    df["target_roll_std6"] = t.diff().rolling(6).std()

    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)

    df["high_temperature"] = full["high_temperature"]
    df["low_temperature"] = full["low_temperature"]
    df["high_temp_anomaly"] = seasonal_anomaly(full["high_temperature"], month)
    df["low_temp_anomaly"] = seasonal_anomaly(full["low_temperature"], month)

    # heating/cooling degree days: a more physically direct demand proxy than
    # raw temperature (65F base, standard NOAA/utility convention)
    avg_temp = (full["high_temperature"] + full["low_temperature"]) / 2
    days = full["date"].dt.days_in_month
    df["hdd"] = (65 - avg_temp).clip(lower=0) * days
    df["cdd"] = (avg_temp - 65).clip(lower=0) * days

    # EU storage only starts ~2011; excluded here (rather than just from dropna)
    # so it doesn't cost us the 2003-2011 history, which includes the 2008 spike --
    # one of only two extreme spikes in the whole sample and too valuable to lose.
    storage = full["Total_Natural_Gas_Underground_Storage_Volume_USA"]
    consumption = full["Natural_Gas_Total_Consumption_USA"]
    df["storage_anomaly_us"] = seasonal_anomaly(storage, month)
    df["storage_to_consumption"] = storage / consumption

    rig = full["Natural_Gas_Rotary_Rig_Count_USA"]
    df["rig_count_yoy_pct"] = rig.pct_change(12)

    # geopolitical risk (external data, see external_data/README.md) -- not
    # seasonal, so anomaly is a trailing z-score rather than calendar-month based
    gpr = full["GPR"]
    df["gpr_lag0"] = gpr
    df["gpr_diff1"] = gpr.diff()
    gpr_roll_mean = gpr.rolling(24, min_periods=6).mean()
    gpr_roll_std = gpr.rolling(24, min_periods=6).std()
    df["gpr_zscore"] = (gpr - gpr_roll_mean) / gpr_roll_std

    ttf = full["ttf_eu_price"]
    df["ttf_eu_lag0"] = ttf
    df["ttf_eu_diff1"] = ttf.diff()
    df["ttf_to_hh_ratio"] = ttf / t.replace(0, np.nan)

    # Saudi-risk sub-index (see external_data/README.md) -- unlike the
    # aggregate/Russia/Ukraine GPR series, this one has real full-sample
    # correlation with the target, not just a single-episode spike.
    df["gpr_sau_lag0"] = full["GPRC_SAU"]

    # US LNG export volume: has a strong secular uptrend (2016+ export boom),
    # so trend/growth features matter more than the raw level; MoM diff also
    # catches sudden stops like the Jun-2022 Freeport LNG outage.
    lng = full["lng_export_mmcf"]
    df["lng_export_lag0"] = lng
    df["lng_export_diff1"] = lng.diff()
    df["lng_export_yoy_pct"] = lng.pct_change(12)

    coal = full["coal_price_aus"]
    df["coal_lag0"] = coal
    df["coal_diff1"] = coal.diff()

    jkm = full["jkm_asia_lng_price"]
    df["jkm_lag0"] = jkm
    df["jkm_diff1"] = jkm.diff()
    df["jkm_to_hh_ratio"] = jkm / t.replace(0, np.nan)

    # ONI (El Nino/La Nina): already a smoothed anomaly index, unlike raw
    # temperature it's a genuine leading indicator of US winter severity
    df["oni_lag0"] = full["oni"]

    for col in EXOG_DRIVERS:
        df[f"{col}_lag0"] = full[col]
        df[f"{col}_diff1"] = full[col].diff()

    for h in HORIZONS:
        df[f"y{h}"] = t.shift(-h)

    return df


def mape(y_true, y_pred):
    """MAPE(Mean Absolute Percentage Error, %)를 계산한다. NaN(실제값이 없는
    미래 시점 등)은 자동으로 제외하고 계산한다."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def fit_maybe_weighted(model, X, y, sample_weight=None):
    """model.fit()이 sample_weight 인자를 지원하면(GradientBoostingRegressor,
    XGBRegressor, WeightedEnsemble) 가중치를 적용해서, 지원하지 않으면
    (Pipeline으로 감싼 Ridge 등) 가중치 없이 그냥 학습시킨다.

    Pipeline은 sample_weight를 "스텝이름__sample_weight" 형태로 넘겨야 해서
    복잡해지므로, 이 함수에서는 일부러 지원 대상에서 제외하고 단순하게 처리한다."""
    accepts_weight = "sample_weight" in inspect.signature(model.fit).parameters
    if sample_weight is not None and accepts_weight:
        model.fit(X, y, sample_weight=sample_weight)
    else:
        model.fit(X, y)
    return model


def volatility_sample_weight(roll_std, max_boost=2.0):
    """변동성이 컸던(가격 급등기 등) 학습 표본에 더 큰 가중치를 부여한다.

    최근 6개월 변동성(target_roll_std6)을 0~1로 정규화한 뒤 1~(1+max_boost)
    배로 변환한다. 조용한 구간이 훨씬 많은 표본 특성상, 가중치가 없으면
    손실함수가 스파이크 구간을 무시하다시피 하게 되는 문제를 완화한다."""
    s = roll_std.fillna(roll_std.median())
    lo, hi = s.min(), s.max()
    norm = (s - lo) / (hi - lo + 1e-9)
    return (1.0 + max_boost * norm).to_numpy()


class WeightedEnsemble:
    """여러 회귀모델의 예측을 "역오차 가중평균"으로 합치는 앙상블.

    단순 평균은 성능이 나쁜 멤버 하나 때문에 전체 평균이 끌려 내려가는 문제가
    있었다(실제로 로그변환 Ridge가 그랬음). 대신 .fit() 내부에서 자체적으로 작은
    TimeSeriesSplit 교차검증을 돌려 각 멤버의 성능을 측정하고, 오차의 역수로
    가중치를 정해 나쁜 멤버의 영향력을 자동으로 줄인다 (이 검증은 항상 fit()에
    주어진 데이터 안에서만 이뤄지므로 외부 데이터 누출은 없다).
    """

    def __init__(self, models, n_splits=3):
        """앙상블에 포함할 모델 리스트와, 내부 검증에 쓸 분할 수(n_splits)를 저장한다."""
        self.models = models
        self.n_splits = n_splits
        self.weights_ = None

    def fit(self, X, y, sample_weight=None):
        """내부 TimeSeriesSplit로 멤버별 검증 MAPE를 구해 가중치를 정한 뒤,
        전체 데이터로 각 멤버를 다시 학습시킨다."""
        tscv = TimeSeriesSplit(n_splits=self.n_splits)
        errs = np.zeros(len(self.models))
        for tr_idx, val_idx in tscv.split(X):
            X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
            y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]
            sw_tr = sample_weight[tr_idx] if sample_weight is not None else None
            for i, m in enumerate(self.models):
                fit_maybe_weighted(m, X_tr, y_tr, sw_tr)
                errs[i] += mape(y_val.values, m.predict(X_val))
        errs /= self.n_splits
        inv = 1.0 / np.clip(errs, 1e-6, None)
        self.weights_ = inv / inv.sum()

        for m in self.models:
            fit_maybe_weighted(m, X, y, sample_weight)
        return self

    def predict(self, X):
        """멤버별 예측값을 fit()에서 구한 가중치로 가중평균해 반환한다."""
        preds = np.column_stack([m.predict(X) for m in self.models])
        return preds @ self.weights_


def _gbr(loss="squared_error", alpha=None, params=None):
    """GradientBoostingRegressor를 config.GBR_DEFAULTS 기본값 위에 params(튜닝
    결과)를 덮어써서 생성한다. loss="quantile"이면 alpha로 분위수를 지정한다."""
    kwargs = dict(GBR_DEFAULTS, random_state=0, loss=loss)
    if params:
        kwargs.update(params)
    if alpha is not None:
        kwargs["alpha"] = alpha
    return GradientBoostingRegressor(**kwargs)


def _xgb(params=None):
    """XGBRegressor를 config.XGB_DEFAULTS 기본값 위에 params(튜닝 결과)를
    덮어써서 생성한다."""
    kwargs = dict(XGB_DEFAULTS, random_state=0)
    if params:
        kwargs.update(params)
    return XGBRegressor(**kwargs)


def tune_hyperparams(X_tr, y_tr, sample_weight):
    """GBR/XGBoost의 하이퍼파라미터를 GridSearchCV(TimeSeriesSplit 4-fold)로
    탐색한다. 손으로 고정한 값 대신, 이 호라이즌의 실제 학습데이터 기준으로
    가장 좋은 max_depth/n_estimators/learning_rate 등을 찾아 반환한다."""
    tscv = TimeSeriesSplit(n_splits=4)

    gbr_search = GridSearchCV(
        GradientBoostingRegressor(subsample=0.8, random_state=0),
        GBR_GRID, cv=tscv, scoring="neg_mean_absolute_percentage_error", n_jobs=-1,
    )
    gbr_search.fit(X_tr, y_tr, sample_weight=sample_weight)

    xgb_search = GridSearchCV(
        XGBRegressor(subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, random_state=0),
        XGB_GRID, cv=tscv, scoring="neg_mean_absolute_percentage_error", n_jobs=-1,
    )
    xgb_search.fit(X_tr, y_tr, sample_weight=sample_weight)

    return gbr_search.best_params_, xgb_search.best_params_


def select_features(X_tr, y_tr, feature_cols, must_keep):
    """LASSO와 RandomForest 두 방법이 모두 동의하는(컨센서스) 피처만 선택한다.

    피처 대비 학습표본이 적어(~50개 피처, ~190행) 과적합이 심했던 문제를
    완화하기 위한 방법이다. 두 방법 중 하나만 쓰면 특정 모델 편향(예: LASSO는
    다중공선성에 취약, RF는 상관된 피처끼리 중요도를 나눠가짐)을 반영하게 되므로
    교집합으로 노이즈를 줄인다. 교집합이 8개 미만으로 너무 적으면 합집합으로
    완화한다. must_keep(핵심 자기회귀/계절성 피처)은 항상 포함시킨다."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_tr[feature_cols])
    lasso = LassoCV(cv=TimeSeriesSplit(5), random_state=0, max_iter=10000)
    lasso.fit(X_scaled, y_tr)
    lasso_selected = set(np.array(feature_cols)[lasso.coef_ != 0])

    rf = RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1)
    rf.fit(X_tr[feature_cols], y_tr)
    importances = pd.Series(rf.feature_importances_, index=feature_cols)
    rf_selected = set(importances[importances > importances.mean()].index)

    consensus = lasso_selected & rf_selected
    chosen = consensus | set(must_keep)
    if len(chosen) < 8:
        chosen = (lasso_selected | rf_selected) | set(must_keep)
    return sorted(c for c in chosen if c in feature_cols)


def build_candidates(gbr_params=None, xgb_params=None):
    """후보 모델 5종(ridge_level, gbr_sq, gbr_q50, xgb, ensemble_weighted)을
    새 인스턴스로 만들어 딕셔너리로 반환한다. 호출할 때마다 새로 생성하므로
    CV의 각 fold나 최종 재학습이 서로 상태를 공유하지 않는다."""
    ridge_level = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    gbr_sq = _gbr(loss="squared_error", params=gbr_params)
    # median (pinball) loss: more robust to outliers than squared error, which
    # can behave differently around the extreme 2021-22 spike. In diagnostics
    # this was consistently the best-generalizing individual model.
    gbr_q50 = _gbr(loss="quantile", alpha=0.5, params=gbr_params)
    xgb = _xgb(params=xgb_params)
    ensemble = WeightedEnsemble([
        make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        _gbr(loss="squared_error", params=gbr_params),
        _gbr(loss="quantile", alpha=0.5, params=gbr_params),
        _xgb(params=xgb_params),
    ])
    return {
        "ridge_level": ridge_level,
        "gbr_sq": gbr_sq,
        "gbr_q50": gbr_q50,
        "xgb": xgb,
        "ensemble_weighted": ensemble,
    }


def cv_select_model(X, y, feature_cols, gbr_params=None, xgb_params=None):
    """TimeSeriesSplit(5-fold) 교차검증으로 후보 모델들의 평균 MAPE를 구하고,
    가장 낮은(성능이 가장 좋은) 모델 이름과 전체 후보의 점수를 반환한다."""
    candidates = build_candidates(gbr_params, xgb_params)
    tscv = TimeSeriesSplit(n_splits=5)
    scores = {name: [] for name in candidates}
    for tr_idx, val_idx in tscv.split(X):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]
        sw = volatility_sample_weight(X_tr["target_roll_std6"])
        for name, model in candidates.items():
            fit_maybe_weighted(model, X_tr[feature_cols], y_tr, sw)
            pred = model.predict(X_val[feature_cols])
            scores[name].append(mape(y_val.values, pred))
    avg_scores = {name: float(np.mean(v)) for name, v in scores.items()}
    best_name = min(avg_scores, key=avg_scores.get)
    return best_name, avg_scores


def main():
    """모델링 전체 파이프라인 실행. 호라이즌(h=1,2,3)마다:
    피처엔지니어링 → 피처선택(LASSO+RF) → 하이퍼파라미터 튜닝(GridSearchCV)
    → 후보모델 CV 비교/선택 → 변동성가중 최종학습 → test 예측 및 MAPE 계산을
    수행하고, 제출파일(submission.csv)과 그래프/표를 저장한다."""
    full, train_end, test_dates = load_full()
    feat = build_features(full)
    feature_cols = [c for c in feat.columns if c not in ("date",) and not c.startswith("y")]

    valid_feat = feat.dropna(subset=feature_cols).copy()

    train_rows = valid_feat[(valid_feat["date"] <= train_end)]
    test_rows = valid_feat[valid_feat["date"].isin(test_dates)]

    print(f"[data] usable feature rows: {len(valid_feat)} "
          f"(train={len(train_rows)}, test={len(test_rows)}) "
          f"of {len(feat)} total months; features={len(feature_cols)}")

    must_keep = ["target_lag0", "target_lag1", "month_sin", "month_cos"]

    metrics = []
    predictions = {"date": test_rows["date"].values}
    cv_report = []
    feature_report = []

    for h in HORIZONS:
        y_col = f"y{h}"
        tr = train_rows.dropna(subset=[y_col])
        y_tr = tr[y_col]
        sw = volatility_sample_weight(tr["target_roll_std6"])

        selected = select_features(tr, y_tr, feature_cols, must_keep)
        print(f"[features h={h}] {len(selected)}/{len(feature_cols)} selected "
              f"(LASSO+RF consensus): {selected}")
        feature_report.append({"horizon": h, "n_selected": len(selected),
                                "features": ";".join(selected)})

        gbr_params, xgb_params = tune_hyperparams(tr[selected], y_tr, sw)
        print(f"[tuned h={h}] gbr={gbr_params}  xgb={xgb_params}")

        X_tr = tr[selected]
        best_name, avg_scores = cv_select_model(tr, y_tr, selected, gbr_params, xgb_params)
        cv_report.append({"horizon": h, **avg_scores, "selected": best_name})
        print(f"[cv h={h}] scores(MAPE%): "
              f"{ {k: round(v, 2) for k, v in avg_scores.items()} } -> selected={best_name}")

        final_model = build_candidates(gbr_params, xgb_params)[best_name]
        fit_maybe_weighted(final_model, X_tr, y_tr, sw)

        pred_test = final_model.predict(test_rows[selected])
        actual_test = test_rows[y_col].values
        test_mape = mape(actual_test, pred_test)

        predictions[f"pred_{h}"] = pred_test
        predictions[f"actual_{h}"] = actual_test
        metrics.append({"horizon": h, "model": best_name, "test_MAPE_%": test_mape,
                         "n_scored": int((~np.isnan(actual_test)).sum())})
        print(f"[test h={h}] model={best_name} MAPE={test_mape:.2f}% "
              f"(n_scored={int((~np.isnan(actual_test)).sum())})")

    pd.DataFrame(feature_report).to_csv(f"{TABLE_DIR}/model_selected_features.csv", index=False)
    pd.DataFrame(cv_report).to_csv(f"{TABLE_DIR}/model_cv_scores.csv", index=False)
    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(f"{TABLE_DIR}/model_test_metrics.csv", index=False)

    pred_df = pd.DataFrame(predictions)
    submission = pred_df[["date", "pred_1", "pred_2", "pred_3"]].round(5)
    submission.to_csv(f"{TABLE_DIR}/submission.csv", index=False)
    pred_df.to_csv(f"{TABLE_DIR}/predictions_with_actual.csv", index=False)

    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    for i, h in enumerate(HORIZONS):
        ax = axes[i]
        ax.plot(pred_df["date"], pred_df[f"actual_{h}"], label="actual", color="#4C72B0")
        ax.plot(pred_df["date"], pred_df[f"pred_{h}"], label="predicted", color="#DD8452",
                linestyle="--")
        ax.set_title(f"h={h} month ahead  (test MAPE={metrics_df.loc[i, 'test_MAPE_%']:.2f}%)")
        ax.legend()
    axes[-1].set_xlabel("as-of date")
    fig.suptitle("Walk-forward Test Predictions vs Actual", y=1.01)
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/model_predictions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("\nDone.")
    print(f" - submission -> {TABLE_DIR}/submission.csv")
    print(f" - metrics    -> {TABLE_DIR}/model_test_metrics.csv")
    print(f" - figure     -> {FIG_DIR}/model_predictions.png")


if __name__ == "__main__":
    main()
