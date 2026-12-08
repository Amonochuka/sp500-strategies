# S&P 500 Quant Strategy Project

## Project Overview
This project applies machine learning to generate a trading strategy that aims to outperform the S&P 500 index.

## Directory Structure
```
sp500-strategies/
├── data/
│   ├── HistoricalPrices.csv        # SP500 index OHLC data
│   └── all_stocks_5yr.csv          # SP500 constituents OHLCV data
├── requirements.txt
├── scripts/
│   ├── create_signal.py
│   ├── features_engineering.py
│   ├── gridsearch.py
│   ├── model_selection.py
│   └── strategy.py
├── results/
│   ├── cross-validation/
│   │   ├── metric_train.png
│   │   ├── ml_metrics_train.csv
│   │   └── top_10_feature_importance.csv
│   ├── selected-model/
│   │   ├── ml_signal.csv
│   │   ├── selected_model.pkl
│   │   └── selected_model.txt
│   └── strategy/
│       ├── report.md
│       ├── results.csv
│       └── strategy.png
└── README.md
```

## How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Place data files in `data/` (`HistoricalPrices.csv`, `all_stocks_5yr.csv`)
3. Run scripts in order:
   - `python -m scripts.gridsearch`
   - `python -m scripts.model_selection`
   - `python -m scripts.create_signal`
   - `python -m scripts.strategy`

## Approach
- Features: Bollinger Bands, RSI, MACD (computed per ticker, no look-ahead)
- Target: `sign(return(D+1, D+2))` (shifted to avoid leakage)
- CV: Blocking Time Series Split (>=10 folds, first train fold > 2 years)
- Signal: train per fold on train split, predict on validation split, concatenate
- Strategy: proportional weighting, $1 invested per day, compared to SP500
