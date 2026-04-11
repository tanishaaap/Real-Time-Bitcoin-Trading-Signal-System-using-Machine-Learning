"""
utils.py — Shared utilities used across the project.

Provides:
  - walk_forward_splits()    : time-series CV split generator
  - compute_targets()        : ATR-based dynamic label assignment
  - get_sample_weights()     : balanced class weights mapped to each row
  - plot_dashboard()         : multi-panel technical analysis chart
  - plot_model_comparison()  : accuracy bar + fold-by-fold + confusion matrix
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

from config.config import (
    ATR_MULTIPLIER, ATR_CLIP_LOW, ATR_CLIP_HIGH,
    FUTURE_HORIZON, N_SPLITS, MIN_TRAIN, LABEL_MAP, MPL_STYLE,
)

plt.rcParams.update(MPL_STYLE)


# ── Walk-forward CV ───────────────────────────────────────────────────────────

def walk_forward_splits(n, n_splits=N_SPLITS, min_train=MIN_TRAIN):
    """
    Produce (train_indices, test_indices) pairs for walk-forward CV.
    Each fold grows the training window while the test window slides forward.
    """
    min_train_size = int(n * min_train)
    step = (n - min_train_size) // n_splits
    splits = []
    for fold in range(n_splits):
        train_end = min_train_size + fold * step
        test_end  = min(train_end + step, n)
        splits.append((np.arange(train_end), np.arange(train_end, test_end)))
    return splits


# ── Target labelling ──────────────────────────────────────────────────────────

def compute_targets(df):
    """
    Attach an ATR-based dynamic 3-class target to df.
      0 = BUY, 1 = SELL, 2 = HOLD
    """
    df = df.copy()
    dynamic_thresh = (df["atr_pct"] * ATR_MULTIPLIER).clip(ATR_CLIP_LOW, ATR_CLIP_HIGH)
    future_ret     = df["Close"].shift(-FUTURE_HORIZON) / df["Close"] - 1

    df["target"] = np.where(
        future_ret >  dynamic_thresh, 0,
        np.where(future_ret < -dynamic_thresh, 1, 2)
    )
    df = df.dropna(subset=["target"]).copy()
    df["target"] = df["target"].astype(int)

    counts = df["target"].value_counts().sort_index()
    total  = len(df)
    print("Class distribution:")
    for k, v in counts.items():
        bar = "█" * int(v / total * 40)
        print(f"  {LABEL_MAP[k]:4s} ({k}): {v:6,}  {v/total*100:5.1f}%  {bar}")

    return df


# ── Class-balanced sample weights ─────────────────────────────────────────────

def get_sample_weights(y):
    """Compute per-sample balanced class weights."""
    classes       = np.array([0, 1, 2])
    class_weights = compute_class_weight("balanced", classes=classes, y=y)
    weight_dict   = dict(zip(classes, class_weights))
    print(
        f"Class weights — BUY: {weight_dict[0]:.2f}  "
        f"SELL: {weight_dict[1]:.2f}  HOLD: {weight_dict[2]:.2f}"
    )
    return y.map(weight_dict).values


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_dashboard(df, test_df, y_pred):
    """Render a 7-panel technical analysis dashboard and save to PNG."""
    plot_df = df.tail(500).copy()
    close_s = plot_df["Close"]

    fig = plt.figure(figsize=(20, 14))
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.4, wspace=0.35)

    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(plot_df["Datetime"], close_s, color="#58a6ff", lw=0.8, label="BTC")
    ax1.plot(plot_df["Datetime"], close_s * (1 + plot_df["ema20_pct"] / 100),
             color="#f78166", lw=0.7, label="EMA-20")
    ax1.plot(plot_df["Datetime"], close_s * (1 + plot_df["ema50_pct"] / 100),
             color="#d2a8ff", lw=0.7, label="EMA-50")
    tp = test_df.copy(); tp["pred"] = y_pred; tp = tp.tail(300)
    ax1.scatter(tp[tp.pred == 0]["Datetime"], tp[tp.pred == 0]["Close"],
                color="#3fb950", marker="^", s=20, zorder=5, label="BUY")
    ax1.scatter(tp[tp.pred == 1]["Datetime"], tp[tp.pred == 1]["Close"],
                color="#f78166", marker="v", s=20, zorder=5, label="SELL")
    ax1.set_title("BTC Price + EMA Bands + Predicted Signals"); ax1.legend(fontsize=7)

    ax2 = fig.add_subplot(gs[1, 0])
    ax2.plot(plot_df["Datetime"], plot_df["rsi"], color="#d2a8ff", lw=0.8)
    ax2.axhline(70, color="#f78166", lw=0.6, linestyle="--")
    ax2.axhline(30, color="#3fb950", lw=0.6, linestyle="--")
    ax2.set_title("RSI (14)"); ax2.set_ylim(0, 100)

    ax3 = fig.add_subplot(gs[1, 1])
    ax3.plot(plot_df["Datetime"], plot_df["macd"],        color="#58a6ff", lw=0.8, label="MACD")
    ax3.plot(plot_df["Datetime"], plot_df["macd_signal"], color="#f78166", lw=0.8, label="Signal")
    ax3.bar(plot_df["Datetime"],  plot_df["macd_hist"],
            color=np.where(plot_df["macd_hist"] >= 0, "#3fb950", "#f78166"), alpha=0.5)
    ax3.set_title("MACD (normalised %)"); ax3.legend(fontsize=7)

    ax4 = fig.add_subplot(gs[1, 2])
    ax4.plot(plot_df["Datetime"], plot_df["adx"],     color="#d2a8ff", lw=0.8, label="ADX")
    ax4.plot(plot_df["Datetime"], plot_df["adx_pos"], color="#3fb950", lw=0.6, label="+DI")
    ax4.plot(plot_df["Datetime"], plot_df["adx_neg"], color="#f78166", lw=0.6, label="-DI")
    ax4.axhline(25, color="white", lw=0.4, linestyle="--")
    ax4.set_title("ADX"); ax4.legend(fontsize=7)

    ax5 = fig.add_subplot(gs[2, 0])
    ax5.plot(plot_df["Datetime"], plot_df["atr_pct"], color="#ffa657", lw=0.8)
    ax5.set_title("ATR % (normalised volatility)")

    ax6 = fig.add_subplot(gs[2, 1])
    ax6.bar(plot_df["Datetime"], plot_df["vol_ratio"], color="#30363d", width=0.03)
    ax6b = ax6.twinx()
    ax6b.plot(plot_df["Datetime"], plot_df["cmf"], color="#58a6ff", lw=0.8)
    ax6b.axhline(0, color="white", lw=0.3)
    ax6.set_title("Volume Ratio + CMF")

    ax7 = fig.add_subplot(gs[2, 2])
    ax7.plot(plot_df["Datetime"], plot_df["stoch_k"], color="#3fb950", lw=0.8, label="%K")
    ax7.plot(plot_df["Datetime"], plot_df["stoch_d"], color="#f78166", lw=0.8, label="%D")
    ax7.axhline(80, color="white", lw=0.4, linestyle="--")
    ax7.axhline(20, color="white", lw=0.4, linestyle="--")
    ax7.set_title("Stochastic"); ax7.legend(fontsize=7)

    plt.suptitle("📊 BTC Advanced Analysis Dashboard", fontsize=15, y=1.01)
    plt.tight_layout()
    plt.savefig("dashboard.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("Dashboard saved → dashboard.png")


def plot_model_comparison(results, y_test, y_pred_best, best_name):
    """Accuracy bars, fold-by-fold lines, and confusion matrix."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    colors = ["#f78166", "#58a6ff", "#3fb950", "#d2a8ff"]

    ax    = axes[0]
    names = list(results.keys())
    means = [results[n]["mean_acc"] for n in names]
    stds  = [results[n]["std_acc"]  for n in names]
    bars  = ax.barh(names, means, xerr=stds, color=colors[: len(names)], alpha=0.85, capsize=5)
    for bar, m in zip(bars, means):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2,
                f"{m:.4f}", va="center", color="white", fontsize=9)
    ax.axvline(0.333, color="#ffa657", linestyle="--", lw=0.8, label="Random baseline")
    ax.axvline(0.600, color="#3fb950", linestyle="--", lw=0.8, label="Target (60%)")
    ax.set_title("Walk-Forward CV Accuracy"); ax.legend(fontsize=8)

    ax = axes[1]
    for (n, res), c in zip(results.items(), colors):
        ax.plot(range(1, len(res["fold_accs"]) + 1), res["fold_accs"],
                marker="o", label=n, color=c, lw=1.5)
    ax.axhline(0.6, color="#3fb950", linestyle="--", lw=0.8)
    ax.set_title("Accuracy per Fold"); ax.legend(fontsize=7)

    ax = axes[2]
    cm = confusion_matrix(y_test, y_pred_best)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1, 2]); ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(["BUY", "SELL", "HOLD"])
    ax.set_yticklabels(["BUY", "SELL", "HOLD"])
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=11,
                    color="white" if cm[i, j] > cm.max() / 2 else "#ccc")
    ax.set_title(f"Confusion Matrix — {best_name}")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    fig.colorbar(im, ax=ax)

    plt.suptitle("Multi-Model Comparison", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig("model_comparison.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("Comparison chart saved → model_comparison.png")