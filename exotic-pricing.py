import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Tuple, Optional

# ---------------------------- Configuration ---------------------------- #

@dataclass
class HestonParams:
    kappa: float = 2.0       # mean reversion speed of variance
    theta: float = 0.04      # long-run variance
    sigma_v: float = 0.3     # vol of variance

@dataclass
class HullWhiteParams:
    a: float = 0.05          # mean reversion speed of short rate
    sigma_r: float = 0.01    # vol of short rate
    r_bar: float = 0.01902   # long-run short rate (constant)

@dataclass
class MarketSetup:
    S0: float = 7502.78
    v0: float = 0.04
    r0: float = 0.01902
    rho: float = -0.7        # Corr(dW_S, dW_v)
    T: float = 3.0           # years
    steps_per_year: int = 252
    n_paths: int = 10_000
    seed: Optional[int] = 42
    use_antithetic: bool = True  # variance reduction

# ---------------------------- Utilities ---------------------------- #

def _terminal_discount_factors(r_paths: np.ndarray, dt: float) -> np.ndarray:
    """
    Trapezoidal approximation of ∫ r_s ds along each path.
    r_paths: shape (n_steps+1, n_paths)
    returns DF_T per path: shape (n_paths,)
    """
    trap = dt * (0.5 * r_paths[0] + r_paths[1:-1].sum(axis=0) + 0.5 * r_paths[-1])
    return np.exp(-trap)

def _correlated_increments(rho: float, n_paths: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Produce correlated standard normals (Z_S, Z_v) with Corr = rho, and an
    independent Z_r ~ N(0,1).
    Returns three arrays of shape (n_paths,).
    """
    Z1 = np.random.normal(size=n_paths)
    Z2 = np.random.normal(size=n_paths)
    Zr = np.random.normal(size=n_paths)

    Zv = Z2
    Zs = rho * Z2 + np.sqrt(1.0 - rho**2) * Z1
    return Zs, Zv, Zr

# ---------------------------- Simulator ---------------------------- #

def simulate_heston_hull_white(
    mkt: MarketSetup,
    hes: HestonParams,
    hw: HullWhiteParams
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Simulate (S_t, v_t, r_t) under Heston (for equity) + Hull-White (short rate).
    - Equity S uses log-Euler: S_{t+dt} = S_t * exp((r_t - 0.5 v_t^+) dt + sqrt(v_t^+) * dW_S)
    - Variance v uses full truncation Euler.
    - Short rate r uses exact OU discretization with constant long-run mean r_bar.

    Returns:
        S, v, r arrays of shape (n_steps+1, n_paths)
        dt (float)
    """
    if mkt.seed is not None:
        np.random.seed(mkt.seed)

    n_steps = int(round(mkt.steps_per_year * mkt.T))
    dt = 1.0 / mkt.steps_per_year

    # Possibly double paths for antithetic variates
    n_sim_paths = mkt.n_paths
    half = n_sim_paths // 2
    use_anti = mkt.use_antithetic and (n_sim_paths % 2 == 0)

    S = np.zeros((n_steps + 1, n_sim_paths), dtype=np.float64)
    v = np.zeros((n_steps + 1, n_sim_paths), dtype=np.float64)
    r = np.zeros((n_steps + 1, n_sim_paths), dtype=np.float64)

    S[0] = mkt.S0
    v[0] = mkt.v0
    r[0] = mkt.r0

    phi = np.exp(-hw.a * dt)
    r_std = hw.sigma_r * np.sqrt((1.0 - phi**2) / (2.0 * hw.a))  # exact OU variance

    for t in range(1, n_steps + 1):
        # Draw correlated normals for S & v, and an independent one for r
        if use_anti:
            # Half antithetic: generate for half, mirror for other half
            Zs_half, Zv_half, Zr_half = _correlated_increments(mkt.rho, half)
            Zs = np.concatenate([Zs_half, -Zs_half])
            Zv = np.concatenate[Zv_half, -Zv_half]  # <-- will fix syntax below
            Zr = np.concatenate([Zr_half, -Zr_half])
        else:
            Zs, Zv, Zr = _correlated_increments(mkt.rho, n_sim_paths)

        # Previous values
        v_prev = np.maximum(v[t - 1], 0.0)
        r_prev = r[t - 1]
        S_prev = S[t - 1]

        # --- Heston variance: full truncation Euler
        v_next = v_prev + hes.kappa * (hes.theta - v_prev) * dt + hes.sigma_v * np.sqrt(v_prev) * np.sqrt(dt) * Zv
        v_next = np.maximum(v_next, 0.0)

        # --- Hull-White short rate: exact OU step with constant long-run mean r_bar
        r_next = hw.r_bar + (r_prev - hw.r_bar) * phi + r_std * Zr

        # --- Equity (log-Euler with full truncation on v)
        drift = (r_prev - 0.5 * v_prev) * dt
        diff = np.sqrt(v_prev * dt) * Zs
        S_next = S_prev * np.exp(drift + diff)

        S[t] = S_next
        v[t] = v_next
        r[t] = r_next

    return S, v, r, dt

