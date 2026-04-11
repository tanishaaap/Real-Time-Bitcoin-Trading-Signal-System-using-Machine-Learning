"""
data.py — Live and historical data fetching.

Provides:
  - get_historical_data()   : 730-day hourly OHLCV from yfinance (training)
  - get_live_btc()          : current price/volume from CoinGecko + recent OHLCV from yfinance
  - get_news_sentiment()    : NewsAPI headlines → VADER compound score
"""

import requests
import numpy as np
import yfinance as yf
from nltk.sentiment.vader import SentimentIntensityAnalyzer

from config.config import (
    NEWSAPI_KEY, HISTORY_PERIOD, HISTORY_INTERVAL, LIVE_PERIOD
)

sia = SentimentIntensityAnalyzer()


# ── Helpers ───────────────────────────────────────────────────────────────────

def _flatten_columns(df):
    """Collapse a MultiIndex column to single level (yfinance quirk)."""
    if isinstance(df.columns, __import__("pandas").MultiIndex):
        df.columns = [c[0] for c in df.columns]
    return df


# ── Historical training data ──────────────────────────────────────────────────

def get_historical_data() -> __import__("pandas").DataFrame:
    """
    Download full hourly BTC-USD history for model training.
    Returns a clean DataFrame with a 'Datetime' column.
    """
    print(f"Downloading BTC-USD hourly ({HISTORY_PERIOD})...")
    df = yf.download("BTC-USD", period=HISTORY_PERIOD,
                     interval=HISTORY_INTERVAL, auto_adjust=True, progress=False)
    df = _flatten_columns(df).dropna().reset_index()
    print(f"  {len(df):,} rows  |  {df['Datetime'].iloc[0]} → {df['Datetime'].iloc[-1]}")
    return df


# ── Live data ─────────────────────────────────────────────────────────────────

def get_live_btc() -> dict | None:
    """
    Fetch live BTC data:
      - price, 24h-change, volume  → CoinGecko /coins/markets
      - recent OHLCV               → yfinance (last 30 days, 1h)

    Returns dict with keys: price, price_change, volume, ohlcv
    Returns None on failure.
    """
    try:
        resp = requests.get(
            "https://api.coingecko.com/api/v3/coins/markets",
            params={"vs_currency": "usd", "ids": "bitcoin"},
            timeout=8,
        ).json()

        if not resp or "current_price" not in resp[0]:
            raise ValueError(f"Unexpected CoinGecko response: {resp}")

        btc = resp[0]

        raw = yf.download(
            "BTC-USD", period=LIVE_PERIOD, interval="1h",
            auto_adjust=True, progress=False,
        )
        raw = _flatten_columns(raw).dropna().reset_index()

        return {
            "price":        btc["current_price"],
            "price_change": btc["price_change_percentage_24h"],
            "volume":       btc["total_volume"],
            "ohlcv":        raw,
        }

    except Exception as exc:
        print(f"⚠️  CoinGecko/yfinance failed: {exc}")
        return None


# ── Sentiment ─────────────────────────────────────────────────────────────────

def get_news_sentiment(n: int = 20) -> tuple[float, list[str]]:
    """
    Pull the latest BTC headlines from NewsAPI and score them with VADER.

    Returns:
        mean_score  : float  (compound sentiment, –1 .. +1)
        headlines   : list[str]
    """
    headlines = []
    try:
        resp = requests.get(
            "https://newsapi.org/v2/everything",
            params={
                "q":        "bitcoin OR BTC",
                "apiKey":   NEWSAPI_KEY,
                "language": "en",
                "pageSize": n,
                "sortBy":   "publishedAt",
            },
            timeout=8,
        )
        headlines = [
            a["title"]
            for a in resp.json().get("articles", [])
            if a.get("title")
        ]
        print(f"  NewsAPI: {len(headlines)} headlines fetched")
    except Exception as exc:
        print(f"  NewsAPI error: {exc}")

    if not headlines:
        return 0.0, []

    scores = [sia.polarity_scores(h)["compound"] for h in headlines]
    return float(np.mean(scores)), headlines