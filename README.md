# S&P 500 Quant Strategy Project

## Project Overview
This project applies machine learning to generate a trading strategy that aims to outperform the S&P 500 index.

## Directory Structure
```
sp500-strategies/
├── data/                           # Raw data files
│   ├── HistoricalData.csv          # SP500 index OHLC data
│   └── all_stocks_5yr.csv          # SP500 constituents OHLCV data
├── requirements.txt                # Python dependencies
├── scripts/                        # Python scripts (to be created)
│   ├── create_signal.py
│   ├── features_engineering.py
│   ├── gridsearch.py
│   ├── model_selection.py
│   └── strategy.py
├── results/                        # Generated results
│   ├── cross-validation/           # CV plots and metrics
│   │   ├── metric_train.png
│   │   ├── ml_metrics_train.csv
│   │   └── top_10_feature_importance.csv
│   ├── selected-model/             # Selected model and signals
│   │   ├── ml_signal.csv
│   │   ├── selected_model.pkl
│   │   └── selected_model.txt
│   └── strategy/                   # Backtest results
│       ├── report.md
│       ├── results.csv
│       └── strategy.png
└── README.md                       # This file
```

## How to Run
1. Place data files in `data/` directory
2. Install dependencies: `pip install -r requirements.txt`
3. Run scripts in order:
   - `scripts/features_engineering.py` - Feature computation
   - `scripts/model_selection.py` - Model training and CV
   - `scripts/create_signal.py` - Signal generation
   - `scripts/strategy.py` - Backtesting

## Data Files Needed
- `HistoricalData.csv`: SP500 index OHLC data
- `all_stocks_5yr.csv`: SP500 constituents OHLCV data

Place these files in the `data/` directory before running the pipeline.