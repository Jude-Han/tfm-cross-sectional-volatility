"""tfm_xs_vol: cross-sectional (panel) volatility forecasting with tabular foundation models.

Modules
-------
data       : loading the realized-measure panel (VOLARE) and FRED VIX
features   : HAR features, h-step targets, market/relative decomposition
contexts   : leakage-safe context sets for the four row layouts (ts / xs / panel / decomp)
baselines  : Log-HAR (per-asset and pooled) and the market-level model for decomp
tfm        : thin adapters for TabPFN / TabICL (+ an OLS stand-in for smoke tests)
metrics    : QLIKE, loss ratios, Diebold-Mariano with HAC variance
synthetic  : synthetic panel generator for tests and dry runs
"""

__version__ = "0.1.0"
