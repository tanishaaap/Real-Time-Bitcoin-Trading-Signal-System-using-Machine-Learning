"""
predict.py — Live prediction and continuous loop.

Provides:
  - realtime_predict()   : single prediction using CoinGecko + NewsAPI + SHAP
  - run_loop()           : hourly continuous prediction loop

Run as a script:  python -m src.predict
"""

import time
import shap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # headless-safe; swap to "TkAgg" for local display
import matplotlib.pyplot as plt
from datetime import datetime

from config.config import LABEL_MAP, MPL_STYLE, LOOP_INTERVAL, MAX_ITER, MODEL_PATH
from src.data import get_live_btc, get_news_sentiment
from src.features import engineer_features, FEATURES
from src.train import load_model

plt.rcParams.update(MPL_STYLE)

_EMOJI = {"BUY": "🟢", "SELL": "🔴", "HOLD": "🟡"}


# ── Single prediction ─────────────────────────────────────────────────────────

def realtime_predict(model, explainer=None) -> tuple[str, np.ndarray] | None:
    """
    Full live prediction pipeline:
      CoinGecko + yfinance  →  engineer_features  →  sentiment injection
      →  predict  →  optional SHAP waterfall

    Returns (label, proba) or None on data failure.
    """
    sep = "=" * 58
    print(f"\n{sep}\n {datetime.now().strftime('%Y-%m-%d  %H:%M:%S')}\n{sep}")

    # 1. Fetch
    live_raw = get_live_btc()
    if not live_raw:
        print("⚠️  Data fetch failed — check API connectivity.")
        return None

    price = live_raw["price"]
    chg   = live_raw["price_change"]

    # 2. Engineer features (identical path to training)
    live_df = engineer_features(live_raw["ohlcv"]).dropna().reset_index(drop=True)
    if live_df.empty:
        print("⚠️  Could not compute features — try again.")
        return None

    # 3. Inject live sentiment
    live_sent, live_news = get_news_sentiment()
    live_df["sentiment_score"] = live_sent

    # 4. Build feature row (fill any missing columns with 0)
    for f in FEATURES:
        if f not in live_df.columns:
            live_df[f] = 0.0
    latest = live_df[FEATURES].iloc[[-1]].fillna(0)

    # 5. Predict
    pred  = model.predict(latest)[0]
    proba = model.predict_proba(latest)[0]
    label = LABEL_MAP[pred]
    emoji = _EMOJI[label]

    print(f"  {emoji}  Signal     : {label}")
    print(f"  BTC Price  : ${price:,.2f}  ({chg:+.2f}%)")
    print(f"  Confidence : {proba[pred]*100:.1f}%")
    print(f"  Sentiment  : {live_sent:+.4f}")
    if live_news:
        print(f"  Headline   : {live_news[0][:65]}...")
    print(f"  {'─'*54}")
    print(f"  BUY {proba[0]*100:5.1f}%   SELL {proba[1]*100:5.1f}%   HOLD {proba[2]*100:5.1f}%")
    print(f"{sep}")

    # 6. SHAP explanation (optional)
    if explainer is not None:
        _shap_waterfall(explainer, latest, proba, pred, label, emoji)

    return label, proba


def _shap_waterfall(explainer, latest, proba, pred, label, emoji):
    """Print top-10 SHAP drivers and render a waterfall bar chart."""
    live_shap = explainer.shap_values(latest)

    if isinstance(live_shap, list):
        sv_row = live_shap[pred][0]
    else:
        sv_row = live_shap[0, :, pred]

    contrib = pd.Series(sv_row, index=FEATURES).sort_values(key=abs, ascending=False)

    print("\n  Why this signal? Top 10 SHAP drivers:")
    for feat, val in contrib.head(10).items():
        arrow = "⬆" if val > 0 else "⬇"
        raw   = float(latest.iloc[0][feat])
        print(f"    {arrow} {feat:22s}  SHAP={val:+.4f}  val={raw:.4f}")

    top10 = contrib.head(10)
    fig, ax = plt.subplots(figsize=(10, 4))
    bar_colors = ["#3fb950" if v > 0 else "#f78166" for v in top10.values]
    ax.barh(top10.index[::-1], top10.values[::-1], color=bar_colors[::-1], alpha=0.85)
    ax.axvline(0, color="white", lw=0.8)
    ax.set_title(f"{emoji} Live Signal: {label} ({proba[pred]*100:.1f}%)", fontsize=11)
    plt.tight_layout()
    plt.savefig("live_shap.png", dpi=100, bbox_inches="tight")
    plt.close()
    print("  SHAP chart saved → live_shap.png")


# ── Continuous loop ───────────────────────────────────────────────────────────

def run_loop(model, explainer=None):
    """Run realtime_predict() every LOOP_INTERVAL seconds for MAX_ITER iterations."""
    for i in range(MAX_ITER or 10 ** 9):
        print(f"\n[Iteration {i + 1}]")
        realtime_predict(model, explainer)
        if MAX_ITER and i + 1 >= MAX_ITER:
            print("Max iterations reached.")
            break
        print(f"Next update in {LOOP_INTERVAL // 60} min...")
        time.sleep(LOOP_INTERVAL)


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import shap as _shap

    model    = load_model(MODEL_PATH)
    explainer = _shap.TreeExplainer(model)
    realtime_predict(model, explainer)