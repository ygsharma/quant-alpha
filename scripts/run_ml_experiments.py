import logging
from pathlib import Path

import pandas as pd
import yaml

from quantalpha.backtesting.engine import BacktestEngine
from quantalpha.data.loader import DataLoader
from quantalpha.models.base import BaseAlphaModel
from quantalpha.models.equal_weight import EqualWeightAlphaModel
from quantalpha.models.regression import RegressionAlphaModel
from quantalpha.portfolio.constructor import LongShortPortfolio
from quantalpha.portfolio.schedule import RebalanceSchedule
from quantalpha.research.experiment import ModelExperiment
from quantalpha.validation.splitter import ChronologicalSplitter

logger = logging.getLogger(__name__)


def load_config(path: str) -> dict:
    with Path(path).open() as file:
        return dict(yaml.safe_load(file))


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    config = load_config("configs/ml.yaml")
    feature_config = load_config("configs/features.yaml")
    portfolio_config = load_config("configs/portfolio.yaml")
    backtest_config = load_config("configs/backtest.yaml")

    baseline_config = load_config("data/processed/alpha_model.yaml")

    # 1. Load data
    df = DataLoader("data/processed/research_data.parquet").load()

    raw = DataLoader().load()

    features = [f"{factor}_z" for factor in feature_config["features"]]

    label = config["research"]["label"]
    periods = config["periods"]

    calendar = pd.DatetimeIndex(raw["date"].unique()).sort_values()

    splitter = ChronologicalSplitter(
        calendar,
        horizon=config["research"]["horizon"],
    )

    # 2. Prepare datasets
    train = splitter.split(
        df,
        start_date="2015-01-01",
        end_date=periods["train_end"],
        purge=True,
    )

    validation = splitter.split(
        df,
        start_date=periods["validation_start"],
        end_date=periods["validation_end"],
        purge=False,
    )

    evaluation = splitter.split(
        validation,
        start_date=periods["validation_start"],
        end_date=periods["validation_end"],
        purge=True,
    )

    logger.info("Training observations: %s", len(train))
    logger.info("Validation observations: %s", len(validation))

    # 3. Initialize models
    selected = baseline_config["factor_directions"]

    selected_features = [f"{factor}_z" for factor in selected]

    models: dict[str, BaseAlphaModel] = {
        "equal_weight": EqualWeightAlphaModel(selected),
        "linear": RegressionAlphaModel(
            "linear",
            features,
            config["models"]["linear"],
        ),
        "ridge": RegressionAlphaModel(
            "ridge",
            features,
            config["models"]["ridge"],
        ),
        "lightgbm": RegressionAlphaModel(
            "lightgbm",
            features,
            config["models"]["lightgbm"],
        ),
        "ridge_selected": RegressionAlphaModel(
            "ridge",
            selected_features,
            config["models"]["ridge"],
        ),
    }

    # 4. Prepare common backtesting inputs
    schedule = RebalanceSchedule(
        frequency=portfolio_config["rebalancing"]["frequency"]
    ).generate(calendar)

    start = pd.Timestamp(periods["validation_start"])
    end = pd.Timestamp(periods["validation_end"])

    schedule = schedule.loc[
        (schedule["signal_date"] >= start) & (schedule["execution_date"] <= end)
    ].reset_index(drop=True)

    market_data = raw.loc[raw["date"].between(start, end)].copy()

    portfolio = LongShortPortfolio(**portfolio_config["portfolio"])

    backtest = BacktestEngine(**backtest_config["backtest"])

    experiment = ModelExperiment(
        portfolio=portfolio,
        backtest=backtest,
        min_assets=config["research"]["min_assets"],
    )

    # 5. Train models and generate predictions
    predictions = validation.copy()

    importance: dict[str, pd.Series] = {}

    for name, model in models.items():
        logger.info("Preparing model: %s", name)

        if isinstance(model, RegressionAlphaModel):
            model.fit(train, label)
            importance[name] = model.feature_importance()

        predictions[name] = model.predict(validation)

    model_names = list(models)

    # Use the same eligible universe for every model.
    # Do not filter using future-return availability.
    common = predictions.dropna(subset=model_names).copy()

    # Signal evaluation uses only completed forward labels.
    evaluation_dates = evaluation["date"].unique()

    signal_sample = (
        common.loc[common["date"].isin(evaluation_dates)].dropna(subset=[label]).copy()
    )

    # 6. Evaluate and backtest each model
    reports: dict[str, pd.Series] = {}
    backtests: list[pd.DataFrame] = []

    for name, model in models.items():
        logger.info("Evaluating model: %s", name)

        signals = common.copy()
        signals["alpha"] = signals[name]

        labeled = signal_sample.copy()
        labeled["alpha"] = labeled[name]

        signal_metrics = experiment.evaluate_signal(labeled, label)

        results, performance = experiment.run_backtest(
            signals,
            market_data,
            schedule,
        )

        metrics = [signal_metrics, performance]

        if isinstance(model, RegressionAlphaModel):
            metrics.append(experiment.evaluate_regression(labeled, label))

        reports[name] = pd.concat(metrics)

        results["model"] = name
        backtests.append(results)

    # 7. Save experiment artifacts
    report = pd.DataFrame(reports).T
    report.index.name = "model"

    Path("reports").mkdir(exist_ok=True)

    report.to_csv("reports/ml_model_comparison.csv")

    pd.DataFrame(importance).to_csv("reports/ml_feature_importance.csv")

    DataLoader("data/processed/ml_predictions.parquet").save(common)

    DataLoader("data/processed/ml_backtests.parquet").save(
        pd.concat(backtests, ignore_index=True)
    )

    logger.info("ML experiments completed")

    print(
        report[
            [
                "mean_rank_ic",
                "rank_icir",
                "cagr",
                "sharpe_ratio",
                "maximum_drawdown",
            ]
        ].round(4)
    )


if __name__ == "__main__":
    main()
