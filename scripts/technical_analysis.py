"""
technical_analysis.py
---------------------
Calcul d'indicateurs techniques : RSI, MACD, Bandes de Bollinger, Moyennes mobiles.
Usage : python technical_analysis.py
"""

import yfinance as yf
import pandas as pd
import numpy as np


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """
    Relative Strength Index (RSI).
    Interprétation : > 70 = suracheté | < 30 = survendu
    """
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def compute_macd(series: pd.Series,
                 fast: int = 12, slow: int = 26, signal: int = 9
                 ) -> pd.DataFrame:
    """
    Moving Average Convergence Divergence (MACD).

    Returns:
        DataFrame avec colonnes : MACD, Signal, Histogram
    """
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return pd.DataFrame({"MACD": macd_line, "Signal": signal_line, "Histogram": histogram})


def compute_bollinger_bands(series: pd.Series,
                            period: int = 20, std_dev: float = 2.0
                            ) -> pd.DataFrame:
    """
    Bandes de Bollinger.

    Returns:
        DataFrame avec colonnes : BB_Middle, BB_Upper, BB_Lower, BB_Width
    """
    middle = series.rolling(window=period).mean()
    std = series.rolling(window=period).std()
    upper = middle + std_dev * std
    lower = middle - std_dev * std
    width = (upper - lower) / middle
    return pd.DataFrame({
        "BB_Middle": middle,
        "BB_Upper": upper,
        "BB_Lower": lower,
        "BB_Width": width
    })


def compute_moving_averages(series: pd.Series,
                            windows: list = [20, 50, 200]) -> pd.DataFrame:
    """Calcule plusieurs moyennes mobiles simples (SMA)."""
    result = pd.DataFrame(index=series.index)
    for w in windows:
        result[f"SMA_{w}"] = series.rolling(window=w).mean()
    return result


def full_technical_report(ticker: str, period: str = "1y") -> pd.DataFrame:
    """
    Rapport technique complet pour un titre.

    Returns:
        DataFrame avec prix + tous les indicateurs calculés
    """
    df = yf.Ticker(ticker).history(period=period)[["Open", "High", "Low", "Close", "Volume"]]

    # RSI
    df["RSI_14"] = compute_rsi(df["Close"])

    # MACD
    macd = compute_macd(df["Close"])
    df = pd.concat([df, macd], axis=1)

    # Bollinger Bands
    bb = compute_bollinger_bands(df["Close"])
    df = pd.concat([df, bb], axis=1)

    # Moving averages
    sma = compute_moving_averages(df["Close"])
    df = pd.concat([df, sma], axis=1)

    return df


# ─── Exemple d'utilisation ───────────────────────────────────────────────────
if __name__ == "__main__":
    ticker = "AAPL"
    print(f"=== Rapport technique — {ticker} ===\n")
    report = full_technical_report(ticker, period="6mo")

    last = report.iloc[-1]
    print(f"  Prix actuel   : {last['Close']:.2f} $")
    print(f"  RSI (14)      : {last['RSI_14']:.1f}  {'⚠️ Suracheté' if last['RSI_14'] > 70 else '⚠️ Survendu' if last['RSI_14'] < 30 else '✅ Neutre'}")
    print(f"  MACD          : {last['MACD']:.4f}")
    print(f"  Signal        : {last['Signal']:.4f}")
    print(f"  BB Upper      : {last['BB_Upper']:.2f}")
    print(f"  BB Lower      : {last['BB_Lower']:.2f}")
    print(f"  SMA 20        : {last['SMA_20']:.2f}")
    print(f"  SMA 50        : {last['SMA_50']:.2f}")
    print(f"  SMA 200       : {last['SMA_200']:.2f}")

    print("\n--- 5 dernières lignes du rapport ---")
    print(report[["Close", "RSI_14", "MACD", "BB_Upper", "BB_Lower", "SMA_20", "SMA_50"]].tail())
