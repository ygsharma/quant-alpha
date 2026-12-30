# QuantAlpha — Multi-Factor Alpha Research Platform

A modular quantitative research platform for multi-factor alpha discovery, ML-based return prediction, portfolio construction, and systematic strategy backtesting.

## Overview

QuantAlpha explores the predictive power of traditional financial factors and machine learning models through a systematic, reproducible quantitative research framework.

## Research Pipeline

```text
Market Data → Feature Engineering → Factor Research
    → Alpha Generation → Portfolio Construction
    → Backtesting → Performance Evaluation
```

## Key Features

- Historical daily OHLCV data for 50 US equities.
- Momentum, reversal, volatility, liquidity, and volume-based factors.
- Cross-sectional feature normalization.
- Execution-aligned forward-return labels.
- Information coefficient, rank IC, and signal decay analysis (planned).
- Dollar-neutral long-short portfolio construction (planned).
- Transaction cost-aware backtesting (planned).
- ML-based alpha generation and walk-forward validation (planned).

## Project Structure

```text
quantalpha/
├── configs/          # Research configurations
├── data/             # Raw and processed market data
├── notebooks/        # Research and visualization
├── scripts/          # Pipeline execution
├── src/quantalpha/
│   ├── data/         # Data ingestion and validation
│   └── features/     # Factor and label engineering
├── tests/            # Unit tests
├── pyproject.toml
└── README.md
```

## Getting Started

**Install dependencies**

```bash
git clone <repository-url>
cd quantalpha
uv sync --dev
```

**Download historical data**

```bash
uv run python scripts/download_data.py
```

**Generate features and labels**

```bash
uv run python scripts/build_features.py
```

**Explore research notebooks**

```bash
uv run jupyter lab
```

**Run tests and code quality checks**

```bash
uv run pytest -v
uv run mypy src/
uv run ruff check .
```

## Research Configuration

| Parameter | Default |
|---|---|
| Asset class | US Equities |
| Universe | 50 stocks |
| Historical period | 2015–2025 |
| Frequency | Daily |
| Prediction horizon | 5 trading days |
| Factors | 7 |
| Normalization | Cross-sectional z-score |

## Development Roadmap

- [x] Phase 1 — Market data ingestion
- [x] Phase 2 — Feature and label engineering
- [ ] Phase 3 — Individual factor research
- [ ] Phase 4 — Multi-factor alpha generation
- [ ] Phase 5 — Portfolio construction
- [ ] Phase 6 — Strategy backtesting
- [ ] Phase 7 — Performance evaluation
- [ ] Phase 8 — Machine learning integration
- [ ] Phase 9 — Walk-forward validation
- [ ] Phase 10 — Advanced alpha research and optimization

## Technology Stack

Python, Pandas, NumPy, yfinance, PyArrow, JupyterLab, Matplotlib, Seaborn, Pytest, Ruff, mypy, uv.

**Planned:** Scikit-learn, LightGBM, XGBoost, PyTorch, CVXPY.

## Limitations

The initial implementation uses a fixed equity universe, simplified factor normalization, and adjusted opening prices as execution-return proxies. Future iterations will address survivorship bias, execution costs, and advanced risk management.

---

*Built for quantitative finance research and educational purposes.*