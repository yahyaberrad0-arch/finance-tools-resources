"""
var_calculator.py
-----------------
Calcul de la Value-at-Risk (VaR) : méthodes Historique et Monte Carlo.
Usage : python var_calculator.py
"""

import yfinance as yf
import pandas as pd
import numpy as np


def get_returns(ticker: str, period: str = "2y") -> pd.Series:
    """Récupère les rendements journaliers d'un titre."""
    prices = yf.Ticker(ticker).history(period=period)["Close"]
    return np.log(prices / prices.shift(1)).dropna()


def var_historical(returns: pd.Series, confidence: float = 0.95) -> float:
    """
    VaR historique.

    Args:
        returns    : Série de rendements journaliers
        confidence : Niveau de confiance (défaut 95%)

    Returns:
        VaR en pourcentage (valeur positive = perte potentielle)
    """
    return -np.percentile(returns, (1 - confidence) * 100)


def var_monte_carlo(returns: pd.Series,
                    confidence: float = 0.95,
                    n_simulations: int = 10_000,
                    horizon: int = 1) -> float:
    """
    VaR Monte Carlo.

    Args:
        returns       : Série de rendements journaliers
        confidence    : Niveau de confiance (défaut 95%)
        n_simulations : Nombre de simulations (défaut 10 000)
        horizon       : Horizon en jours (défaut 1)

    Returns:
        VaR en pourcentage
    """
    mu = returns.mean()
    sigma = returns.std()
    simulated = np.random.normal(mu * horizon, sigma * np.sqrt(horizon), n_simulations)
    return -np.percentile(simulated, (1 - confidence) * 100)


def cvar_historical(returns: pd.Series, confidence: float = 0.95) -> float:
    """
    Conditional VaR (Expected Shortfall) — moyenne des pertes au-delà de la VaR.
    Mesure plus conservative du risque extrême.
    """
    var = var_historical(returns, confidence)
    return -returns[returns < -var].mean()


def var_report(ticker: str, portfolio_value: float = 100_000,
               confidence: float = 0.95, period: str = "2y") -> None:
    """
    Rapport complet VaR pour un titre.

    Args:
        ticker          : Symbole boursier
        portfolio_value : Valeur du portefeuille en devises
        confidence      : Niveau de confiance
        period          : Période historique
    """
    returns = get_returns(ticker, period)

    var_hist = var_historical(returns, confidence)
    var_mc = var_monte_carlo(returns, confidence)
    cvar = cvar_historical(returns, confidence)

    print(f"{'='*50}")
    print(f"  Rapport VaR — {ticker}")
    print(f"  Portefeuille : {portfolio_value:,.0f} | Confiance : {confidence*100:.0f}%")
    print(f"{'='*50}")
    print(f"  VaR Historique  : {var_hist*100:.2f}%  →  {var_hist*portfolio_value:,.0f} €")
    print(f"  VaR Monte Carlo : {var_mc*100:.2f}%  →  {var_mc*portfolio_value:,.0f} €")
    print(f"  CVaR (ES)       : {cvar*100:.2f}%  →  {cvar*portfolio_value:,.0f} €")
    print(f"{'='*50}")
    print(f"  Interprétation : avec {confidence*100:.0f}% de confiance, la perte")
    print(f"  journalière ne dépassera pas {var_hist*portfolio_value:,.0f} €")
    print(f"  (méthode historique).")
    print(f"{'='*50}\n")


# ─── Exemple d'utilisation ───────────────────────────────────────────────────
if __name__ == "__main__":
    np.random.seed(42)

    var_report("AAPL", portfolio_value=100_000, confidence=0.95)
    var_report("JPM",  portfolio_value=100_000, confidence=0.99)
