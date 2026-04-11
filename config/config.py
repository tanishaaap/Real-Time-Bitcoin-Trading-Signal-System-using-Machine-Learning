import os

# ── API Keys ──────────────────────────────────────────────────────────────────
NEWSAPI_KEY = os.getenv("NEWSAPI_KEY", "YOUR_NEWSAPI_KEY_HERE")

# ── Data Settings ─────────────────────────────────────────────────────────────
HISTORY_PERIOD   = "730d"   # yfinance lookback for training
HISTORY_INTERVAL = "1h"
LIVE_PERIOD      = "30d"    # yfinance lookback for live OHLCV

# ── Labelling ─────────────────────────────────────────────────────────────────
LABEL_MAP      = {0: "BUY", 1: "SELL", 2: "HOLD"}
ATR_MULTIPLIER = 1.2        # dynamic threshold = ATR% × this
ATR_CLIP_LOW   = 0.005
ATR_CLIP_HIGH  = 0.04
FUTURE_HORIZON = 24         # hours ahead for target label

# ── Walk-Forward ──────────────────────────────────────────────────────────────
N_SPLITS   = 7
MIN_TRAIN  = 0.5

# ── Optuna HPO ────────────────────────────────────────────────────────────────
N_OPTUNA_TRIALS = 40
OPTUNA_FOLDS    = 3

# ── Live Loop ─────────────────────────────────────────────────────────────────
LOOP_INTERVAL = 3600   # seconds
MAX_ITER      = 24

# ── Matplotlib dark theme ─────────────────────────────────────────────────────
MPL_STYLE = {
    "figure.facecolor": "#0d1117",
    "axes.facecolor":   "#161b22",
    "text.color":       "white",
    "axes.labelcolor":  "white",
    "xtick.color":      "white",
    "ytick.color":      "white",
    "axes.edgecolor":   "#30363d",
    "grid.color":       "#21262d",
}

# ── Model Save Path ───────────────────────────────────────────────────────────
MODEL_PATH = "models/xgb_model.pkl"