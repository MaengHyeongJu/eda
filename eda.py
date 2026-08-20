"""
Henry Hub 천연가스 가격 예측 프로젝트 - EDA
1) 결측치 처리  2) 시계열 플롯  3) 상관관계 분석
결과물: outputs/figures/*.png, outputs/tables/*.csv
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import CRISIS_PERIODS, DATA_DIR, FIG_DIR, TABLE_DIR, TARGET, VAR_GROUPS

sns.set_theme(style="whitegrid", font_scale=0.9)


def load_data():
    """train/test 원본 csv를 읽어 날짜순으로 정렬해서 반환한다."""
    train = pd.read_csv(f"{DATA_DIR}/data_train.csv", parse_dates=["date"])
    test = pd.read_csv(f"{DATA_DIR}/data_test.csv", parse_dates=["date"])
    train = train.sort_values("date").reset_index(drop=True)
    test = test.sort_values("date").reset_index(drop=True)
    return train, test


def handle_missing(train, test):
    """결측치를 처리한다.

    100% 결측인 컬럼(무효 변수)은 제거하고, 나머지는 결측 위치에 따라 다르게 채운다:
    - 데이터 시작 전(leading) 구간: 실제로 존재하지 않았던 값이므로 채우지 않고 NaN 유지
    - 중간(interior) 구간: 시간 기반 선형보간으로 채움
    - 최신월(trailing) 구간: 아직 발표 전인 값이므로 직전 값으로 forward-fill
    처리 전 결측 비율은 그래프로 저장하고, 정제된 train/test를 반환한다.
    """
    n = len(train)
    missing = train.isna().sum().sort_values(ascending=False)
    missing_pct = (missing / n * 100).round(1)
    summary = pd.DataFrame({"missing_count": missing, "missing_pct": missing_pct})
    summary = summary[summary["missing_count"] > 0]
    summary.to_csv(f"{TABLE_DIR}/missing_summary_train.csv")
    print(f"[missing] columns with any NA in train: {len(summary)} / {train.shape[1]}")

    fully_missing = summary[summary["missing_pct"] == 100.0].index.tolist()
    print(f"[missing] fully-missing columns dropped: {fully_missing}")

    train_c = train.drop(columns=fully_missing)
    test_c = test.drop(columns=[c for c in fully_missing if c in test.columns])

    fig, ax = plt.subplots(figsize=(10, max(4, len(summary) * 0.25)))
    sns.barplot(x=summary["missing_pct"], y=summary.index, ax=ax, color="#4C72B0")
    ax.set_xlabel("Missing (%)")
    ax.set_ylabel("")
    ax.set_title("Missing Value Ratio by Column (train)")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/missing_ratio.png", dpi=150)
    plt.close(fig)

    def interpolate(df):
        """내부 결측은 시간기반 보간, 최신월 결측은 forward-fill로 채운다.

        - 중간(interior) 구간: 시간 간격을 고려한 선형보간(interpolate)으로 채움.
        - 시작 전(leading) 구간: 예) EU 재고 데이터는 2011년 이전엔 발표 자체가 없었음.
          여기를 채우면(backfill) 존재한 적 없는 가짜 과거를 만들게 되므로 NaN 그대로 둔다.
        - 최신월(trailing) 구간: 예) 중국 발표지표는 최근 1~2개월이 아직 발표 전인 경우가 많음.
          "아직 발표 안 된 값"이므로 직전 값으로 forward-fill 하는 것이 합리적인 nowcasting이다.
        """
        df = df.set_index("date")
        num_cols = df.select_dtypes(include=[np.number]).columns
        df[num_cols] = df[num_cols].interpolate(method="time", limit_area="inside")
        df[num_cols] = df[num_cols].ffill()
        return df.reset_index()

    train_filled = interpolate(train_c)
    test_filled = interpolate(test_c)

    remaining = train_filled.isna().sum()
    remaining = remaining[remaining > 0].sort_values(ascending=False)
    print(f"[missing] columns still with NA after interpolation+ffill "
          f"(leading gap, series not yet started): {len(remaining)}")
    if len(remaining):
        print(remaining.to_string())
    return train_filled, test_filled


def plot_target_timeseries(train, test):
    """목표변수(Henry Hub 가격)의 train/test 시계열을 그리고, 주요 위기 구간을
    음영으로 표시해 outputs/figures/target_timeseries.png 로 저장한다."""
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(train["date"], train[TARGET], label="train", color="#4C72B0")
    ax.plot(test["date"], test[TARGET], label="test", color="#DD8452")

    for start, end, label in CRISIS_PERIODS:
        ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color="grey", alpha=0.15)
        ax.text(pd.Timestamp(start), ax.get_ylim()[1] * 0.95, label,
                rotation=90, fontsize=7, va="top", color="dimgray")

    ax.set_title("Henry Hub Natural Gas Price ($/MMBtu)")
    ax.set_xlabel("date")
    ax.set_ylabel(TARGET)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/target_timeseries.png", dpi=150)
    plt.close(fig)


def plot_grouped_inputs(full):
    """VAR_GROUPS에 정의된 그룹(원자재/수급/시장지수/거시/기후)별로 입력변수
    시계열을 소그림(subplot) 격자로 그려 그룹당 하나의 png로 저장한다."""
    for group, cols in VAR_GROUPS.items():
        cols = [c for c in cols if c in full.columns]
        n = len(cols)
        ncols = 2
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(12, 2.6 * nrows), sharex=True)
        axes = np.array(axes).reshape(-1)
        for i, col in enumerate(cols):
            ax = axes[i]
            ax.plot(full["date"], full[col], color="#55A868")
            ax.set_title(col, fontsize=9)
            ax.tick_params(labelsize=7)
        for j in range(n, len(axes)):
            axes[j].axis("off")
        fig.suptitle(f"Input Variables - {group}", y=1.02)
        fig.tight_layout()
        fig.savefig(f"{FIG_DIR}/inputs_{group}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def correlation_analysis(train):
    """목표변수와 나머지 수치형 변수들의 상관관계를 원시값(level)과 월간
    변화량(diff) 기준으로 각각 계산하고, 상위 변수 히트맵/막대그래프를 저장한다.
    레벨 상관은 두 시계열이 같은 추세를 공유해 생기는 착시(spurious correlation)일
    수 있어, diff 기준도 함께 남겨 비교할 수 있게 한다."""
    num = train.select_dtypes(include=[np.number])

    corr_level = num.corr()[TARGET].drop(TARGET).sort_values(key=np.abs, ascending=False)
    diff = num.diff()
    corr_diff = diff.corr()[TARGET].drop(TARGET).sort_values(key=np.abs, ascending=False)

    out = pd.DataFrame({
        "corr_level": corr_level,
        "corr_mom_diff": corr_diff.reindex(corr_level.index),
    })
    out.to_csv(f"{TABLE_DIR}/correlation_with_target.csv")
    print("[corr] top 10 correlated with target (level):")
    print(corr_level.head(10).round(3).to_string())

    top15 = corr_level.head(15).index.tolist()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(num[top15 + [TARGET]].corr(), annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Correlation Heatmap: Top 15 Features vs Target (level)")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/correlation_heatmap_top15.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    top_abs = corr_level.head(20)
    colors = ["#C44E52" if v < 0 else "#4C72B0" for v in top_abs]
    sns.barplot(x=top_abs.values, y=top_abs.index, hue=top_abs.index,
                palette=colors, legend=False, ax=ax)
    ax.set_xlabel("Pearson correlation with target (level)")
    ax.set_ylabel("")
    ax.set_title("Top 20 Features Correlated with Henry Hub Price")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/correlation_top20_bar.png", dpi=150)
    plt.close(fig)

    return out


def main():
    """EDA 전체 파이프라인 실행: 데이터 로드 → 결측치 처리 → 정제 데이터 저장
    → 목표변수 시계열/그룹별 입력변수 시각화 → 상관관계 분석."""
    train, test = load_data()
    train_f, test_f = handle_missing(train, test)

    train_f.to_csv(f"{TABLE_DIR}/train_cleaned.csv", index=False)
    test_f.to_csv(f"{TABLE_DIR}/test_cleaned.csv", index=False)

    plot_target_timeseries(train_f, test_f)

    full = pd.concat([train_f, test_f], ignore_index=True).sort_values("date")
    plot_grouped_inputs(full)

    correlation_analysis(train_f)

    print("\nDone. Figures -> outputs/figures/, tables -> outputs/tables/")


if __name__ == "__main__":
    main()
