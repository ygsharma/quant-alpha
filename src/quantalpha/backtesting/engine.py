import math

import numpy as np
import pandas as pd

from quantalpha.backtesting.costs import TransactionCostModel


class BacktestEngine:
    def __init__(
        self,
        initial_capital: float = 100_000.0,
        transaction_cost_bps: float = 10.0,
        liquidate_at_end: bool = True,
    ) -> None:
        if not math.isfinite(initial_capital) or initial_capital <= 0:
            raise ValueError("Invalid initial capital")

        self.initial_capital = initial_capital
        self.cost_model = TransactionCostModel(transaction_cost_bps)
        self.liquidate_at_end = liquidate_at_end

    def run(
        self,
        market_data: pd.DataFrame,
        weights: pd.DataFrame,
    ) -> pd.DataFrame:
        prices = self._prepare_prices(market_data)

        targets = (
            weights.pivot(
                index="execution_date",
                columns="symbol",
                values="weight",
            )
            .reindex(columns=prices.columns)
            .fillna(0.0)
            .sort_index()
        )

        self._validate_inputs(prices, weights)

        price_values = prices.to_numpy(dtype=float)

        # Initial portfolio state
        positions = np.zeros(len(prices.columns), dtype=float)
        cash = self.initial_capital
        previous_nav = self.initial_capital

        records: list[dict[str, object]] = []

        for i, date in enumerate(prices.index):
            current_prices = price_values[i]

            gross_pnl = 0.0
            traded_notional = 0.0
            turnover = 0.0
            transaction_cost = 0.0

            # 1. Mark existing positions to market
            if i > 0:
                previous_prices = price_values[i - 1]

                active = positions != 0.0

                self._validate_prices(previous_prices[active])
                self._validate_prices(current_prices[active])

                old_positions = positions.copy()

                positions[active] *= current_prices[active] / previous_prices[active]

                gross_pnl = float((positions - old_positions).sum())

            # 2. Calculate NAV before trading
            pretrade_nav = cash + float(positions.sum())

            if pretrade_nav <= 0:
                raise ValueError(f"Portfolio NAV exhausted on {date}")

            # 3. Determine whether to rebalance
            is_final_day = i == len(prices) - 1

            liquidation = is_final_day and self.liquidate_at_end

            is_rebalance = date in targets.index

            if liquidation or is_rebalance:
                if liquidation:
                    target_positions = np.zeros_like(positions)
                else:
                    target_weights = targets.loc[date].to_numpy(dtype=float)

                    target_positions = target_weights * pretrade_nav

                # Verify prices for positions being traded
                trades = target_positions - positions

                self._validate_prices(current_prices[trades != 0.0])

                # 4. Calculate turnover and transaction costs
                traded_notional = float(np.abs(trades).sum())

                turnover = traded_notional / pretrade_nav

                transaction_cost = self.cost_model.calculate(traded_notional)

                # 5. Execute trades and update cash
                cash -= float(trades.sum())
                cash -= transaction_cost

                positions = target_positions.copy()

            # 6. Calculate end-of-event portfolio NAV
            nav = cash + float(positions.sum())

            if nav <= 0:
                raise ValueError(f"Portfolio NAV exhausted on {date}")

            net_pnl = gross_pnl - transaction_cost

            gross_return = gross_pnl / previous_nav
            net_return = nav / previous_nav - 1.0

            long_value = float(positions[positions > 0].sum())
            short_value = float(positions[positions < 0].sum())

            # 7. Record daily portfolio state
            records.append(
                {
                    "date": date,
                    "nav": nav,
                    "cash": cash,
                    "gross_pnl": gross_pnl,
                    "net_pnl": net_pnl,
                    "gross_return": gross_return,
                    "net_return": net_return,
                    "transaction_cost": transaction_cost,
                    "traded_notional": traded_notional,
                    "turnover": turnover,
                    "long_exposure": long_value / nav,
                    "short_exposure": short_value / nav,
                    "gross_exposure": (long_value - short_value) / nav,
                    "net_exposure": (long_value + short_value) / nav,
                    "is_rebalance": is_rebalance,
                    "is_liquidation": liquidation,
                    "n_long": int((positions > 0).sum()),
                    "n_short": int((positions < 0).sum()),
                }
            )

            previous_nav = nav

        return pd.DataFrame(records)

    @staticmethod
    def _prepare_prices(
        market_data: pd.DataFrame,
    ) -> pd.DataFrame:
        df = market_data.copy()

        # Same corporate-action adjustment used in Phase 2
        df["adj_open"] = df["open"] * df["adj_close"] / df["close"]

        return (
            df.pivot(
                index="date",
                columns="symbol",
                values="adj_open",
            )
            .sort_index()
            .sort_index(axis=1)
        )

    @staticmethod
    def _validate_inputs(
        prices: pd.DataFrame,
        weights: pd.DataFrame,
    ) -> None:
        if prices.empty:
            raise ValueError("Empty market data")

        if weights.empty:
            raise ValueError("Empty portfolio weights")

        if not np.isfinite(weights["weight"].to_numpy(dtype=float)).all():
            raise ValueError("Invalid target weights")

        if not weights["symbol"].isin(prices.columns).all():
            raise ValueError("Unknown portfolio symbols")

        if not weights["execution_date"].isin(prices.index).all():
            raise ValueError("Execution dates outside market data")

        if (weights["execution_date"] <= weights["signal_date"]).any():
            raise ValueError("Invalid execution timing")

    @staticmethod
    def _validate_prices(prices: np.ndarray) -> None:
        if not np.isfinite(prices).all() or (prices <= 0).any():
            raise ValueError("Invalid price for active position")
