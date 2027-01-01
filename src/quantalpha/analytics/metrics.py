import math

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def total_return(returns: pd.Series) -> float:
    values = returns.to_numpy(dtype=float)
    return float(np.prod(1.0 + values) - 1.0)


def annualized_return(
    returns: pd.Series,
    periods: int = TRADING_DAYS,
) -> float:
    if returns.empty:
        return math.nan

    growth = 1.0 + total_return(returns)

    return float(growth ** (periods / len(returns)) - 1.0)


def annualized_volatility(
    returns: pd.Series,
    periods: int = TRADING_DAYS,
) -> float:
    return float(returns.std(ddof=1)) * math.sqrt(periods)


def sharpe_ratio(
    returns: pd.Series,
    periods: int = TRADING_DAYS,
) -> float:
    std = float(returns.std(ddof=1))

    if not math.isfinite(std) or std == 0:
        return math.nan

    return (float(returns.mean()) / std) * math.sqrt(periods)


def sortino_ratio(
    returns: pd.Series,
    periods: int = TRADING_DAYS,
) -> float:
    downside = returns.clip(upper=0.0)

    downside_std = float(np.sqrt((downside**2).mean()))

    if not math.isfinite(downside_std) or downside_std == 0:
        return math.nan

    return (float(returns.mean()) / downside_std) * math.sqrt(periods)


def drawdown(
    nav: pd.Series,
    initial_capital: float,
) -> pd.Series:
    peak = nav.cummax().clip(lower=initial_capital)

    return (nav / peak - 1.0).rename("drawdown")


def maximum_drawdown(
    nav: pd.Series,
    initial_capital: float,
) -> float:
    return float(drawdown(nav, initial_capital).min())


def calmar_ratio(
    cagr: float,
    max_drawdown: float,
) -> float:
    if max_drawdown == 0:
        return math.nan

    return cagr / abs(max_drawdown)


def win_rate(returns: pd.Series) -> float:
    return float((returns > 0).mean())
