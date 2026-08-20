"""
변곡점(inflection point) 탐지 및 원인 변수 분석
1) target 시계열에서 peak/trough 탐지
2) 상위 상관 변수들의 lead-lag(선행/후행) 상관분석 -> 어떤 변수가 며칠/몇개월 먼저 움직이는지
3) 각 변곡점 직전 구간에서 가장 크게 변한 변수를 후보 원인으로 도출
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.signal import find_peaks

from config import FIG_DIR, MAX_LAG, N_DRIVERS, PRE_WINDOW, TABLE_DIR, TARGET

sns.set_theme(style="whitegrid", font_scale=0.9)


def load_full():
    """EDA 단계에서 정제된 train/test csv를 합쳐 하나의 시계열(날짜순)로 반환한다."""
    train = pd.read_csv(f"{TABLE_DIR}/train_cleaned.csv", parse_dates=["date"])
    test = pd.read_csv(f"{TABLE_DIR}/test_cleaned.csv", parse_dates=["date"])
    full = pd.concat([train, test], ignore_index=True).sort_values("date").reset_index(drop=True)
    return full


def detect_inflection_points(full):
    """목표변수를 3개월 이동평균으로 완만화한 뒤 scipy.signal.find_peaks로
    peak(고점)/trough(저점)를 탐지한다. prominence(돌출 정도) 기준을 표준편차의
    0.6배로 두어 사소한 등락은 걸러내고, 결과를 csv로 저장 후 반환한다."""
    s = full[TARGET]
    smooth = s.rolling(3, center=True, min_periods=1).mean()
    prominence = smooth.std() * 0.6

    peaks, _ = find_peaks(smooth, prominence=prominence, distance=3)
    troughs, _ = find_peaks(-smooth, prominence=prominence, distance=3)

    points = pd.DataFrame({
        "idx": np.concatenate([peaks, troughs]),
        "type": ["peak"] * len(peaks) + ["trough"] * len(troughs),
    }).sort_values("idx").reset_index(drop=True)
    points["date"] = full["date"].iloc[points["idx"]].values
    points["value"] = full[TARGET].iloc[points["idx"]].values
    points.to_csv(f"{TABLE_DIR}/inflection_points.csv", index=False)
    print(f"[inflection] detected {len(points)} points ({len(peaks)} peaks, {len(troughs)} troughs)")
    print(points[["date", "type", "value"]].to_string(index=False))
    return points


def plot_inflection_points(full, points):
    """목표변수 시계열 위에 탐지된 변곡점을 표시한다 (▲빨강=peak, ▼초록=trough)."""
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(full["date"], full[TARGET], color="#4C72B0", lw=1.2, label=TARGET)
    for _, row in points.iterrows():
        color = "#C44E52" if row["type"] == "peak" else "#55A868"
        marker = "^" if row["type"] == "peak" else "v"
        ax.scatter(row["date"], row["value"], color=color, marker=marker, s=60, zorder=5)
    ax.set_title("Henry Hub Price with Detected Inflection Points (red=peak, green=trough)")
    ax.set_xlabel("date")
    ax.set_ylabel(TARGET)
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/inflection_points.png", dpi=150)
    plt.close(fig)


def top_driver_columns(full):
    """eda.py가 저장한 상관관계 표에서 목표변수와 절댓값 기준 상관이 가장 큰
    상위 N_DRIVERS개 변수명을 골라 반환한다 (lead-lag 분석 대상 후보)."""
    corr = pd.read_csv(f"{TABLE_DIR}/correlation_with_target.csv", index_col=0)
    ranked = corr["corr_level"].reindex(corr["corr_level"].abs().sort_values(ascending=False).index)
    drivers = [c for c in ranked.index if c in full.columns][:N_DRIVERS]
    return drivers


def lead_lag_analysis(full, drivers, mode="level"):
    """후보 변수들이 목표변수보다 몇 개월 먼저/나중에 움직이는지(lead-lag) 분석한다.

    mode="level"(원시값)은 두 시계열이 같은 추세를 공유해 모든 시차에서 상관이
    비슷하게 나오는 착시가 생길 수 있어, mode="diff"(월간 변화량)로도 계산해
    비교한다 (추세를 제거해야 진짜 선행성을 볼 수 있음). 결과는 히트맵으로 저장한다.
    """
    base = full[[TARGET] + drivers]
    base = base.diff() if mode == "diff" else base
    z = base.apply(lambda c: (c - c.mean()) / c.std())

    lags = range(0, MAX_LAG + 1)
    result = pd.DataFrame(index=drivers, columns=[f"lag_{l}" for l in lags], dtype=float)
    for d in drivers:
        for l in lags:
            result.loc[d, f"lag_{l}"] = z[TARGET].corr(z[d].shift(l))

    best_lag = result.abs().idxmax(axis=1).apply(lambda c: int(c.split("_")[1]))
    best_corr = result.apply(lambda r: r[f"lag_{best_lag[r.name]}"], axis=1)
    summary = pd.DataFrame({"best_lag_months": best_lag, "corr_at_best_lag": best_corr})
    summary = summary.reindex(summary["corr_at_best_lag"].abs().sort_values(ascending=False).index)
    summary.to_csv(f"{TABLE_DIR}/lead_lag_summary_{mode}.csv")
    result.to_csv(f"{TABLE_DIR}/lead_lag_full_{mode}.csv")

    print(f"\n[lead-lag/{mode}] variable leads target by N months (positive lag = variable moves first):")
    print(summary.round(3).to_string())

    fig, ax = plt.subplots(figsize=(9, max(4, len(drivers) * 0.4)))
    sns.heatmap(result.astype(float), annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                ax=ax, cbar_kws={"label": "correlation with target"})
    title_note = "raw level (trend-dominated, interpret with caution)" if mode == "level" \
        else "MoM diff (trend removed, more reliable for lead-lag)"
    ax.set_title(f"Cross-correlation: driver(t - lag) vs target(t) - {title_note}")
    ax.set_xlabel("lag (months, driver leads target)")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/lead_lag_heatmap_{mode}.png", dpi=150)
    plt.close(fig)
    return summary


def explain_inflection_causes(full, points, drivers):
    """각 변곡점 직전 PRE_WINDOW(3)개월 동안 후보 변수들이 얼마나 변했는지(z-score
    기준) 계산해, 가장 많이 움직인 상위 3개 변수를 "원인 후보"로 추출한다."""
    z = full[[TARGET] + drivers].apply(lambda c: (c - c.mean()) / c.std())
    rows = []
    for _, p in points.iterrows():
        idx = p["idx"]
        if idx < PRE_WINDOW:
            continue
        window_change = z.iloc[idx] - z.iloc[idx - PRE_WINDOW]
        top_movers = window_change[drivers].abs().sort_values(ascending=False).head(3)
        for var in top_movers.index:
            rows.append({
                "date": p["date"], "type": p["type"],
                "driver": var, "z_change_over_3m": window_change[var],
            })
    causes = pd.DataFrame(rows)
    causes.to_csv(f"{TABLE_DIR}/inflection_candidate_causes.csv", index=False)
    print("\n[inflection causes] top 3 movers in the 3 months before each turning point:")
    print(causes.to_string(index=False))
    return causes


def main():
    """변곡점 분석 전체 파이프라인 실행: 변곡점 탐지 → 시각화 → 상위 상관변수
    선정 → level/diff lead-lag 분석 → 변곡점별 원인 후보 변수 도출."""
    full = load_full()
    points = detect_inflection_points(full)
    plot_inflection_points(full, points)

    drivers = top_driver_columns(full)
    print(f"\n[drivers] using top {len(drivers)} correlated variables: {drivers}")
    lead_lag_analysis(full, drivers, mode="level")
    lead_lag_analysis(full, drivers, mode="diff")
    explain_inflection_causes(full, points, drivers)

    print("\nDone. See outputs/figures/inflection_points.png, lead_lag_heatmap_{level,diff}.png")


if __name__ == "__main__":
    main()
