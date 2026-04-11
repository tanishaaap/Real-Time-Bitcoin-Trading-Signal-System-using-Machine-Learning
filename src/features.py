"""
features.py — Feature engineering and feature-list definition.

All price-scale values are expressed as % of Close so the model
learns patterns rather than absolute price levels.

Provides:
  - engineer_features(df)  : compute all indicators + lag + calendar features
  - FEATURES               : ordered list of feature names used for X
"""

import numpy as np
import pandas as pd
import ta

# ── Feature name list ─────────────────────────────────────────────────────────
# Keep this in sync with engineer_features(). Sentinel 'sentiment_score' is
# always last — it is filled with 0.0 during training and injected live.

FEATURES = [
    # Momentum
    "rsi", "stoch_k", "stoch_d", "williams_r", "roc_12",
    # Trend (all normalised %)
    "macd", "macd_signal", "macd_hist",
    "ema20_pct", "ema50_pct", "ema200_pct", "ema_cross",
    "adx", "adx_pos", "adx_neg", "di_diff",
    "ichi_a_pct", "ichi_b_pct", "ichi_base_pct",
    "trend_strength", "price_accel",
    # Volatility
    "bb_pct", "bb_width", "atr_pct", "kc_high_pct", "kc_low_pct", "atr_regime",
    # Volume
    "obv_pct", "cmf", "vwap_pct", "vol_ratio",
    # Returns
    "ret_1h", "ret_4h", "ret_24h", "ret_7d", "hl_pct", "co_pct",
    # Lags (RSI / MACD / return at 1, 3, 6, 12 h)
    "rsi_lag1",  "rsi_lag3",  "rsi_lag6",  "rsi_lag12",
    "macd_lag1", "macd_lag3", "macd_lag6", "macd_lag12",
    "ret_lag1",  "ret_lag3",  "ret_lag6",  "ret_lag12",
    # Calendar (cyclical encoding)
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    # Sentiment placeholder
    "sentiment_score",
]


# ── Core function ─────────────────────────────────────────────────────────────

def engineer_features(d: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all technical indicators and derived features on an OHLCV DataFrame.

    This function is intentionally called on BOTH the training DataFrame and
    the live klines so the feature vectors are always identical.

    Parameters
    ----------
    d : pd.DataFrame
        Must contain columns: Open, High, Low, Close, Volume, Datetime.

    Returns
    -------
    pd.DataFrame with all columns in FEATURES appended.
    Inf values are replaced with NaN (caller should dropna).
    """
    d = d.copy()
    c = d["Close"].squeeze()
    h = d["High"].squeeze()
    l = d["Low"].squeeze()
    v = d["Volume"].squeeze()

    # ── Momentum ──────────────────────────────────────────────────────────────
    d["rsi"]       = ta.momentum.RSIIndicator(c, 14).rsi()
    stoch          = ta.momentum.StochasticOscillator(h, l, c)
    d["stoch_k"]   = stoch.stoch()
    d["stoch_d"]   = stoch.stoch_signal()
    d["williams_r"]= ta.momentum.WilliamsRIndicator(h, l, c).williams_r()
    d["roc_12"]    = ta.momentum.ROCIndicator(c, 12).roc()

    # ── Trend ─────────────────────────────────────────────────────────────────
    macd           = ta.trend.MACD(c)
    d["macd"]      = macd.macd()        / c * 100
    d["macd_signal"]= macd.macd_signal()/ c * 100
    d["macd_hist"] = macd.macd_diff()   / c * 100

    ema20          = ta.trend.EMAIndicator(c, 20).ema_indicator()
    ema50          = ta.trend.EMAIndicator(c, 50).ema_indicator()
    ema200         = ta.trend.EMAIndicator(c, 200).ema_indicator()
    d["ema20_pct"] = (c - ema20)  / c * 100
    d["ema50_pct"] = (c - ema50)  / c * 100
    d["ema200_pct"]= (c - ema200) / c * 100
    d["ema_cross"] = (ema20 - ema50)    / c * 100

    adx            = ta.trend.ADXIndicator(h, l, c)
    d["adx"]       = adx.adx()
    d["adx_pos"]   = adx.adx_pos()
    d["adx_neg"]   = adx.adx_neg()
    d["di_diff"]   = d["adx_pos"] - d["adx_neg"]

    ichi           = ta.trend.IchimokuIndicator(h, l)
    d["ichi_a_pct"]    = (ichi.ichimoku_a()          - c) / c * 100
    d["ichi_b_pct"]    = (ichi.ichimoku_b()          - c) / c * 100
    d["ichi_base_pct"] = (ichi.ichimoku_base_line()  - c) / c * 100

    # ── Volatility ────────────────────────────────────────────────────────────
    bb             = ta.volatility.BollingerBands(c)
    d["bb_pct"]    = bb.bollinger_pband()
    d["bb_width"]  = bb.bollinger_wband()
    d["atr_pct"]   = ta.volatility.AverageTrueRange(h, l, c).average_true_range() / c * 100
    kc             = ta.volatility.KeltnerChannel(h, l, c)
    d["kc_high_pct"]= (kc.keltner_channel_hband() - c) / c * 100
    d["kc_low_pct"] = (kc.keltner_channel_lband() - c) / c * 100
    # Rolling ATR percentile rank (168 h ≈ 1 week) — market-regime signal
    d["atr_regime"]= d["atr_pct"].rolling(168).rank(pct=True)

    # ── Volume ────────────────────────────────────────────────────────────────
    obv_raw        = ta.volume.OnBalanceVolumeIndicator(c, v).on_balance_volume()
    d["obv_pct"]   = obv_raw.pct_change(24).fillna(0)
    d["cmf"]       = ta.volume.ChaikinMoneyFlowIndicator(h, l, c, v).chaikin_money_flow()
    tp             = (h + l + c) / 3
    vwap           = (tp * v).rolling(24).sum() / v.rolling(24).sum()
    d["vwap_pct"]  = (c - vwap) / c * 100
    d["vol_ratio"] = v / v.rolling(24).mean()

    # ── Price returns ─────────────────────────────────────────────────────────
    d["ret_1h"]  = c.pct_change(1)   * 100
    d["ret_4h"]  = c.pct_change(4)   * 100
    d["ret_24h"] = c.pct_change(24)  * 100
    d["ret_7d"]  = c.pct_change(168) * 100
    d["hl_pct"]  = (h - l) / c * 100
    d["co_pct"]  = (c - d["Open"]) / d["Open"] * 100

    # ── Lag features (add temporal memory, prevent look-ahead) ────────────────
    for lag in [1, 3, 6, 12]:
        d[f"rsi_lag{lag}"]  = d["rsi"].shift(lag)
        d[f"macd_lag{lag}"] = d["macd"].shift(lag)
        d[f"ret_lag{lag}"]  = d["ret_1h"].shift(lag)

    # ── Calendar features (cyclical encoding) ─────────────────────────────────
    dt            = pd.to_datetime(d["Datetime"])
    d["hour"]     = dt.dt.hour
    d["dow"]      = dt.dt.dayofweek
    d["hour_sin"] = np.sin(2 * np.pi * d["hour"] / 24)
    d["hour_cos"] = np.cos(2 * np.pi * d["hour"] / 24)
    d["dow_sin"]  = np.sin(2 * np.pi * d["dow"]  / 7)
    d["dow_cos"]  = np.cos(2 * np.pi * d["dow"]  / 7)

    # ── Market regime ─────────────────────────────────────────────────────────
    d["trend_strength"] = d["adx"] * np.sign(d["di_diff"])   # signed ADX
    d["price_accel"]    = d["ret_1h"] - d["ret_1h"].shift(1) # momentum change

    return d.replace([np.inf, -np.inf], np.nan)