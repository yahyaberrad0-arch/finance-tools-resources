"""
portfolio_analysis.py
---------------------
Analyse de portefeuille : rendements, volatilité, Sharpe ratio, corrélations.
Usage : python portfolio_analysis.py
"""

import yfinance as yf
import pandas as pd
import numpy as np


def get_portfolio_data(tickers: list, period: str = "1y") -> pd.DataFrame:
    """Récupère les prix de clôture ajustés pour un portefeuille."""
    data = yf.download(tickers, period=period, auto_adjust=True)["Close"]
    return data


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Calcule les rendements journaliers logarithmiques."""
    return np.log(prices / prices.shift(1)).dropna()


def portfolio_stats(returns: pd.DataFrame,
                    weights: np.ndarray = None,
                    risk_free_rate: float = 0.03) -> dict:
    """
    Statistiques clés du portefeuille.

    Args:
        returns       : DataFrame de rendements journaliers
        weights       : Poids de chaque actif (équipondéré par défaut)
        risk_free_rate: Taux sans risque annuel (défaut 3%)

    Returns:
        dict avec rendement annuel, volatilité, Sharpe ratio
    """
    n = len(returns.columns)
    if weights is None:
        weights = np.array([1 / n] * n)

    port_return = np.sum(returns.mean() * weights) * 252
    port_volatility = np.sqrt(np.dot(weights.T, np.dot(returns.cov() * 252, weights)))
    sharpe_ratio = (port_return - risk_free_rate) / port_volatility

    return {
        "Rendement annuel (%)": round(port_return * 100, 2),
        "Volatilité annuelle (%)": round(port_volatility * 100, 2),
        "Sharpe Ratio": round(sharpe_ratio, 4),
    }


def individual_stats(returns: pd.DataFrame, risk_free_rate: float = 0.03) -> pd.DataFrame:
    """Statistiques individuelles de chaque actif."""
    stats = pd.DataFrame()
    stats["Rendement annuel (%)"] = returns.mean() * 252 * 100
    stats["Volatilité annuelle (%)"] = returns.std() * np.sqrt(252) * 100
    stats["Sharpe Ratio"] = (returns.mean() * 252 - risk_free_rate) / (returns.std() * np.sqrt(252))
    stats["Max Drawdown (%)"] = returns.apply(
        lambda r: ((1 + r).cumprod() / (1 + r).cumprod().cummax() - 1).min() * 100
    )
    return stats.round(4)


def correlation_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    """Matrice de corrélation entre les actifs."""
    return returns.corr().round(4)


# ─── Exemple d'utilisation ───────────────────────────────────────────────────
if __name__ == "__main__":
    tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "JPM"]
    weights = np.array([0.25, 0.25, 0.20, 0.15, 0.15])

    print("=== Analyse de Portefeuille ===\n")
    prices = get_portfolio_data(tickers, period="1y")
    returns = compute_returns(prices)

    print("--- Statistiques individuelles ---")
    print(individual_stats(returns))

    print("\n--- Statistiques du portefeuille pondéré ---")
    stats = portfolio_stats(returns, weights=weights)
    for k, v in stats.items():
        print(f"  {k}: {v}")

    print("\n--- Matrice de corrélation ---")
    print(correlation_matrix(returns))
