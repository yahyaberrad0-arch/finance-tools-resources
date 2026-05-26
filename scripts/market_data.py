"""
market_data.py
--------------
Récupération de données de marché via yfinance.
Usage : python market_data.py
"""

import yfinance as yf
import pandas as pd

def get_stock_data(ticker: str, period: str = "1y", interval: str = "1d") -> pd.DataFrame:
    """
    Récupère les données historiques d'un titre boursier.

    Args:
        ticker   : Symbole boursier (ex: 'AAPL', 'IAM.CS' pour Maroc Telecom)
        period   : Période ('1d','5d','1mo','3mo','6mo','1y','2y','5y','10y','ytd','max')
        interval : Intervalle ('1m','2m','5m','15m','30m','60m','90m','1h','1d','5d','1wk','1mo','3mo')

    Returns:
        DataFrame avec colonnes : Open, High, Low, Close, Volume, Dividends, Stock Splits
    """
    stock = yf.Ticker(ticker)
    df = stock.history(period=period, interval=interval)
    return df


def get_stock_info(ticker: str) -> dict:
    """Retourne les informations fondamentales d'une action."""
    stock = yf.Ticker(ticker)
    info = stock.info
    keys = [
        "longName", "sector", "industry", "marketCap",
        "trailingPE", "forwardPE", "priceToBook",
        "dividendYield", "beta", "52WeekChange",
        "totalRevenue", "grossMargins", "operatingMargins", "returnOnEquity"
    ]
    return {k: info.get(k, "N/A") for k in keys}


def get_multiple_stocks(tickers: list, period: str = "1y") -> pd.DataFrame:
    """
    Récupère les cours de clôture ajustés de plusieurs titres.

    Args:
        tickers : Liste de symboles boursiers
        period  : Période

    Returns:
        DataFrame avec les prix de clôture de chaque titre
    """
    data = yf.download(tickers, period=period, auto_adjust=True)["Close"]
    return data


# ─── Exemple d'utilisation ───────────────────────────────────────────────────
if __name__ == "__main__":
    # Données historiques Apple sur 1 an
    print("=== Données historiques AAPL (1 an) ===")
    df = get_stock_data("AAPL", period="1y")
    print(df.tail(5))

    # Informations fondamentales
    print("\n=== Informations fondamentales AAPL ===")
    info = get_stock_info("AAPL")
    for k, v in info.items():
        print(f"  {k:25s}: {v}")

    # Comparaison de plusieurs titres
    print("\n=== Cours de clôture — Portefeuille exemple ===")
    portfolio = get_multiple_stocks(["AAPL", "MSFT", "GOOGL", "AMZN"], period="6mo")
    print(portfolio.tail(5))
