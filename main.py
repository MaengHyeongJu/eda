"""
Henry Hub 천연가스 가격 예측 프로젝트 - 실행 진입점

Usage:
    python main.py eda          # 결측치 처리 / 시계열 플롯 / 상관관계 분석
    python main.py inflection   # 변곡점 탐지 / lead-lag 분석
    python main.py model        # 피처엔지니어링 / 모델 학습 / 예측 제출
    python main.py all          # 위 세 단계를 순서대로 전부 실행 (기본값)
"""
import argparse

import eda
import inflection_analysis
import model

STEPS = {
    "eda": eda.main,
    "inflection": inflection_analysis.main,
    "model": model.main,
}


def main():
    """커맨드라인 인자(eda/inflection/model/all)를 받아 해당 단계의 main()을
    순서대로 실행한다. 인자를 생략하면 all(전체 파이프라인)이 기본값이다."""
    parser = argparse.ArgumentParser(description="Henry Hub 천연가스 가격 예측 파이프라인")
    parser.add_argument("step", nargs="?", default="all", choices=[*STEPS, "all"],
                         help="실행할 단계 (기본값: all)")
    args = parser.parse_args()

    steps = list(STEPS) if args.step == "all" else [args.step]
    for name in steps:
        print(f"\n{'=' * 60}\n[{name}] 시작\n{'=' * 60}")
        STEPS[name]()


if __name__ == "__main__":
    main()
