import pandas as pd


def momentum(
    prices: pd.Series,
    window: int,
) -> pd.Series:
    return prices / prices.shift(window) - 1.0


def reversal(
    prices: pd.Series,
    window: int,
) -> pd.Series:
    return -momentum(prices, window)


def volatility(
    prices: pd.Series,
    window: int,
) -> pd.Series:
    returns = prices.pct_change(fill_method=None)

    return returns.rolling(window).std()


def liquidity(
    prices: pd.Series,
    volume: pd.Series,
    window: int,
) -> pd.Series:
    dollar_volume = prices * volume

    return dollar_volume.rolling(window).mean()


def volume_ratio(
    volume: pd.Series,
    window: int,
) -> pd.Series:
    average_volume = volume.rolling(window).mean()

    return volume / average_volume.replace(0, float("nan"))


def ma_deviation(
    prices: pd.Series,
    window: int,
) -> pd.Series:
    moving_average = prices.rolling(window).mean()

    return prices / moving_average - 1.0
