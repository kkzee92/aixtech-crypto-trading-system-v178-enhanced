"""Multi-factor adaptive strategies per asset class (enhanced v178)."""
import pandas as pd
import numpy as np
from typing import List, Dict, Any

def _rsi(close: pd.Series, period: int = 14) -> float:
    delta = close.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / (loss + 1e-8)
    rsi = 100 - (100 / (1 + rs))
    return float(rsi.iloc[-1]) if not pd.isna(rsi.iloc[-1]) else 50.0

def _macd_hist(close: pd.Series) -> float:
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    return float((macd - signal).iloc[-1]) if not pd.isna((macd - signal).iloc[-1]) else 0.0

def _tsi_proxy(close: pd.Series, r: int = 25, s: int = 13) -> float:
    """True Strength Index proxy."""
    diff = close.diff()
    abs_diff = diff.abs()
    ema1 = diff.ewm(span=r, adjust=False).mean()
    ema2 = ema1.ewm(span=s, adjust=False).mean()
    abs_ema1 = abs_diff.ewm(span=r, adjust=False).mean()
    abs_ema2 = abs_ema1.ewm(span=s, adjust=False).mean()
    tsi = 100 * ema2 / (abs_ema2 + 1e-8)
    return float(tsi.iloc[-1]) if not pd.isna(tsi.iloc[-1]) else 0.0

def _coppock_proxy(close: pd.Series, roc1: int = 14, roc2: int = 11, wma: int = 10) -> float:
    """Coppock Curve proxy for long-term momentum."""
    roc_long = close.pct_change(roc1) * 100
    roc_short = close.pct_change(roc2) * 100
    roc_sum = roc_long + roc_short
    coppock = roc_sum.ewm(span=wma, adjust=False).mean()
    return float(coppock.iloc[-1]) if not pd.isna(coppock.iloc[-1]) else 0.0

def _obv_proxy(close: pd.Series, volume: pd.Series) -> float:
    """On-Balance Volume proxy (normalized recent change)."""
    direction = np.sign(close.diff()).fillna(0)
    obv = (direction * volume).cumsum()
    recent = obv.iloc[-1] - obv.iloc[-20] if len(obv) > 20 else 0
    return float(np.tanh(recent / (volume.mean() + 1e-8) * 0.1))

def _williams_r(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> float:
    """Williams %R proxy."""
    hh = high.rolling(period).max()
    ll = low.rolling(period).min()
    wr = -100 * (hh - close) / (hh - ll + 1e-8)
    return float(wr.iloc[-1]) if not pd.isna(wr.iloc[-1]) else -50.0

def _mfi_proxy(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, period: int = 14) -> float:
    """Money Flow Index proxy."""
    typical = (high + low + close) / 3
    raw_mf = typical * volume
    pos_mf = raw_mf.where(typical > typical.shift(1), 0).rolling(period).sum()
    neg_mf = raw_mf.where(typical < typical.shift(1), 0).rolling(period).sum()
    mfi = 100 - (100 / (1 + pos_mf / (neg_mf + 1e-8)))
    return float(mfi.iloc[-1]) if not pd.isna(mfi.iloc[-1]) else 50.0

def _ema_crossover_score(close: pd.Series) -> float:
    """Multi-horizon EMA crossover score (short/medium/long)."""
    ema9 = close.ewm(span=9, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    ema55 = close.ewm(span=55, adjust=False).mean()
    short_cross = np.tanh((ema9.iloc[-1] - ema21.iloc[-1]) / (close.iloc[-1] * 0.01 + 1e-8))
    long_cross = np.tanh((ema21.iloc[-1] - ema55.iloc[-1]) / (close.iloc[-1] * 0.02 + 1e-8))
    return float(0.6 * short_cross + 0.4 * long_cross)

def _entropy_proxy(close: pd.Series, window: int = 20) -> float:
    """Simple entropy proxy on returns."""
    rets = close.pct_change().dropna().tail(window)
    if len(rets) < 5:
        return 0.0
    hist, _ = np.histogram(rets, bins=10)
    p = hist / hist.sum()
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p + 1e-8)))

def generate_signals(df: pd.DataFrame, asset_class: str = "major") -> List[Dict[str, Any]]:
    if len(df) < 60:
        return []
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]
    rsi_val = _rsi(close)
    macd_val = _macd_hist(close)
    tsi_val = _tsi_proxy(close)
    coppock_val = _coppock_proxy(close)
    obv_val = _obv_proxy(close, volume)
    wr_val = _williams_r(high, low, close)
    mfi_val = _mfi_proxy(high, low, close, volume)
    ema_cross_val = _ema_crossover_score(close)
    entropy_val = _entropy_proxy(close)

    # Multi-window regime
    vol_short = close.pct_change().rolling(10).std().iloc[-1] or 0.02
    vol_med = close.pct_change().rolling(20).std().iloc[-1] or 0.02
    vol_long = close.pct_change().rolling(50).std().iloc[-1] or 0.02 if len(close) > 50 else vol_med
    regime = "ranging"
    if vol_short > 0.05 and vol_med > 0.04:
        regime = "high_vol"
    elif vol_med > 0.025 and close.iloc[-1] > close.iloc[-20]:
        regime = "trending"
    elif vol_med > 0.03:
        regime = "volatile_trending"

    # Volume confirmation (recent volume vs average)
    vol_conf = volume.iloc[-5:].mean() / (volume.mean() + 1e-8)

    # Asset-class specific base weights
    weights = {
        "major": {"momentum": 0.28, "trend": 0.32, "vol": 0.12, "entropy": 0.08, "volume": 0.10, "mfi": 0.05, "ema": 0.05},
        "high_vol": {"momentum": 0.35, "trend": 0.18, "vol": 0.12, "entropy": 0.08, "volume": 0.12, "mfi": 0.08, "ema": 0.07},
        "meme": {"momentum": 0.40, "trend": 0.12, "vol": 0.12, "entropy": 0.08, "volume": 0.12, "mfi": 0.08, "ema": 0.08},
        "stable": {"momentum": 0.12, "trend": 0.22, "vol": 0.28, "entropy": 0.15, "volume": 0.12, "mfi": 0.06, "ema": 0.05},
        "defi": {"momentum": 0.32, "trend": 0.22, "vol": 0.12, "entropy": 0.08, "volume": 0.12, "mfi": 0.07, "ema": 0.07},
        "perp": {"momentum": 0.28, "trend": 0.28, "vol": 0.12, "entropy": 0.08, "volume": 0.12, "mfi": 0.06, "ema": 0.06},
        "layer1": {"momentum": 0.22, "trend": 0.38, "vol": 0.12, "entropy": 0.08, "volume": 0.10, "mfi": 0.05, "ema": 0.05},
        "layer2": {"momentum": 0.32, "trend": 0.22, "vol": 0.12, "entropy": 0.08, "volume": 0.12, "mfi": 0.07, "ema": 0.07},
        "options_proxy": {"momentum": 0.35, "trend": 0.18, "vol": 0.18, "entropy": 0.08, "volume": 0.10, "mfi": 0.06, "ema": 0.05},
        "yield": {"momentum": 0.18, "trend": 0.22, "vol": 0.22, "entropy": 0.15, "volume": 0.12, "mfi": 0.06, "ema": 0.05},
    }.get(asset_class, {"momentum": 0.28, "trend": 0.28, "vol": 0.12, "entropy": 0.08, "volume": 0.12, "mfi": 0.06, "ema": 0.06})

    # Scoring with volume and new indicators
    momentum_score = (np.tanh(rsi_val / 50 - 1) * 0.25 + np.tanh(tsi_val / 25) * 0.25 + np.tanh(coppock_val / 5) * 0.2 + np.tanh((wr_val + 50) / 50) * 0.15 + np.tanh(mfi_val / 50 - 1) * 0.15)
    trend_score = np.tanh(macd_val * 10) * 0.6 + ema_cross_val * 0.4
    vol_score = np.tanh((vol_med - 0.02) * 20) * -0.5
    entropy_score = np.tanh((entropy_val - 2.5) * 2) * -0.3
    volume_score = np.tanh((vol_conf - 1) * 2) * 0.4 + obv_val * 0.4 + np.tanh(mfi_val / 50 - 1) * 0.2
    mfi_score = np.tanh(mfi_val / 50 - 1)
    ema_score = ema_cross_val

    score = (
        weights["momentum"] * momentum_score +
        weights["trend"] * trend_score +
        weights["vol"] * vol_score +
        weights["entropy"] * entropy_score +
        weights["volume"] * volume_score +
        weights["mfi"] * mfi_score +
        weights["ema"] * ema_score
    )

    # Anomaly veto / dampen (expanded)
    if abs(tsi_val) > 40 or abs(coppock_val) > 10 or entropy_val > 3.5 or vol_short > 0.08 or abs(wr_val) > 90 or abs(obv_val) > 0.8 or mfi_val > 85 or mfi_val < 15 or abs(ema_cross_val) > 0.9:
        score *= 0.3

    adaptive_thresh = 0.08 if regime == "ranging" else 0.05 if regime == "trending" else 0.12

    signals = []
    last_close = float(close.iloc[-1])
    if score > adaptive_thresh:
        signals.append({
            "side": "buy",
            "asset_class": asset_class,
            "regime": regime,
            "price": last_close,
            "score": float(score),
            "rsi": float(rsi_val),
            "tsi": float(tsi_val),
            "coppock": float(coppock_val),
            "obv": float(obv_val),
            "williams_r": float(wr_val),
            "mfi": float(mfi_val),
            "ema_cross": float(ema_cross_val),
            "entropy": float(entropy_val),
            "vol_conf": float(vol_conf),
            "reason": "multi_factor_bullish_v178"
        })
    elif score < -adaptive_thresh:
        signals.append({
            "side": "sell",
            "asset_class": asset_class,
            "regime": regime,
            "price": last_close,
            "score": float(score),
            "rsi": float(rsi_val),
            "tsi": float(tsi_val),
            "coppock": float(coppock_val),
            "obv": float(obv_val),
            "williams_r": float(wr_val),
            "mfi": float(mfi_val),
            "ema_cross": float(ema_cross_val),
            "entropy": float(entropy_val),
            "vol_conf": float(vol_conf),
            "reason": "multi_factor_bearish_v178"
        })
    return signals
