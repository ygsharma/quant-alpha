from pathlib import Path

import yaml

from quantalpha.analytics.performance import PerformanceAnalyzer
from quantalpha.data.loader import DataLoader


def main() -> None:
    with Path("configs/backtest.yaml").open() as file:
        config = yaml.safe_load(file)

    results = DataLoader("data/processed/backtest_results.parquet").load()

    analyzer = PerformanceAnalyzer(
        initial_capital=config["backtest"]["initial_capital"]
    )

    report = analyzer.summarize(results)

    output = Path("reports/strategy_performance.csv")

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report.to_csv(output, header=True)

    print(report.round(4))
    print(f"\nPerformance report saved to {output}")


if __name__ == "__main__":
    main()
