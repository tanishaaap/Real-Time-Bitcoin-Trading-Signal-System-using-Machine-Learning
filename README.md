# 🚀 BTC ML Prediction System — v2

A production-ready Bitcoin price-direction classifier built with XGBoost, LightGBM, and a soft-voting ensemble. Signals are generated from 55+ technical indicators, lag features, market-regime detection, and live news sentiment.

---

## 📁 Project Structure

```
btc-ml-project/
├── src/
│   ├── data.py        # Live + historical data fetching
│   ├── features.py    # All feature engineering (55+ indicators)
│   ├── model.py       # Model definitions + Optuna HPO
│   ├── train.py       # Full training pipeline
│   ├── predict.py     # Live prediction + continuous loop
│   └── utils.py       # Walk-forward CV, targets, plotting
├── models/            # Saved model binaries (git-ignored)
├── config/
│   └── config.py      # All tunable constants in one place
├── main.py            # CLI entry point
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 📊 System Architecture

A[Historical Data (yfinance)] --> B[Feature Engineering]
B --> C[Training Pipeline]
C --> D[ML Models (XGBoost + LightGBM)]
D --> E[Ensemble Model]
E --> F[Saved Model]

F --> G[Real-Time Data (CoinGecko)]
G --> H[Feature Engineering (Same Pipeline)]
H --> I[News Sentiment (NewsAPI)]
I --> J[Prediction Engine]

J --> K[Trading Signal Output]
K --> L[BUY / SELL / HOLD]

J --> M[Model Explainability (SHAP)]

---

## ⚙️ Setup

```bash
# 1. Clone
git clone https://github.com/<your-username>/btc-ml-project.git
cd btc-ml-project

# 2. Create virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download NLTK lexicon (one-time)
python -c "import nltk; nltk.download('vader_lexicon')"

# 5. Set your NewsAPI key (get a free key at newsapi.org)
export NEWSAPI_KEY="your_key_here"
```

---

## 🚀 Usage

```bash
# Train models and save best to models/
python main.py --mode train

# Single live prediction (loads saved model)
python main.py --mode predict

# Hourly continuous loop (24 iterations by default)
python main.py --mode loop

# Train + render technical dashboard PNG
python main.py --mode dashboard
```

---

## 🧠 How It Works

| Step                     | What Happens                                                                 |
|--------------------------|------------------------------------------------------------------------------|
| Data                     | 730 days of hourly BTC-USD from yfinance for training; CoinGecko + yfinance for live price |
| Features                 | 55 features: momentum, trend, volatility, volume, returns, 12 lag features, cyclical calendar encoding |
| Target                   | ATR-adaptive 3-class label (BUY / SELL / HOLD) based on 24h forward return vs dynamic threshold |
| Validation (CV)          | 7-fold walk-forward validation (no data leakage) |
| Hyperparameter Tuning    | Optuna searches 40 XGBoost configurations using inner 3-fold walk-forward CV |
| Balancing                | compute_class_weight('balanced') to handle HOLD-dominant distribution |
| Ensemble                 | Soft-voting of XGBoost (tuned) + LightGBM |
| Live Pipeline            | CoinGecko → yfinance klines → feature engineering → NewsAPI sentiment → prediction → SHAP |

---

## 🔑 Key Improvements over v1

| Issue                          | Fix                                                                 |
|--------------------------------|----------------------------------------------------------------------|
| ~33% accuracy (random)         | Normalized price-based features as percentage of Close |
| No temporal memory             | Added RSI, MACD, and return lag features (1h, 3h, 6h, 12h) |
| Default hyperparameters        | Applied Optuna HPO (40 trials with walk-forward CV) |
| Class imbalance ignored        | Used balanced sample weights + scale_pos_weight |
| Feature mismatch (live vs train)| Unified pipeline using engineer_features() |
| Market regime ignored          | Added Signed ADX + rolling ATR percentile |

---

## ⚠️ Disclaimer

This project is for **educational purposes only**. It is not financial advice. Crypto markets are highly volatile — never risk money you cannot afford to lose.
