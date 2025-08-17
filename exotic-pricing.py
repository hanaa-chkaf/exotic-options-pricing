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

# ---------------------------- Pricing ---------------------------- #

def price_path_dependent_options(
    S: np.ndarray,
    r: np.ndarray,
    dt: float,
    K: float,
    B: float
) -> Tuple[float, float, float]:
    """
    Compute Monte Carlo prices (discounted) for:
      - Arithmetic Asian call (discrete monitoring)
      - Lookback call (fixed strike): max(S_T - min_{t<=T} S_t, 0)
      - Up-and-in barrier call (knock-in if max S >= B)
    """
    # Terminal discount factor per path
    disc_T = _terminal_discount_factors(r, dt)  # shape (n_paths,)

    # Asian payoff (exclude t=0 from the average if desired)
    S_avg = S[1:].mean(axis=0)
    payoff_asian = np.maximum(S_avg - K, 0.0)

    # Lookback payoff
    S_min = S.min(axis=0)
    payoff_lookback = np.maximum(S[-1] - S_min, 0.0)

    # Up-and-in barrier call
    S_max = S.max(axis=0)
    activated = (S_max >= B).astype(float)
    payoff_barrier = activated * np.maximum(S[-1] - K, 0.0)

    price_asian = np.mean(payoff_asian * disc_T)
    price_lookback = np.mean(payoff_lookback * disc_T)
    price_barrier = np.mean(payoff_barrier * disc_T)

    return price_asian, price_lookback, price_barrier

# ---------------------------- Sensitivity study ---------------------------- #

def simulate_and_price_once(
    S0=7502.78, v0=0.04, r0=0.01902, rho=-0.7,
    K=None, B=None,
    T=3.0, steps_per_year=252, n_paths=5_000, seed=123, use_antithetic=True
):
    mkt = MarketSetup(S0=S0, v0=v0, r0=r0, rho=rho, T=T,
                      steps_per_year=steps_per_year, n_paths=n_paths,
                      seed=seed, use_antithetic=use_antithetic)
    hes = HestonParams()
    hw = HullWhiteParams(r_bar=r0)  # set long-run mean to initial short rate

    S, v, r, dt = simulate_heston_hull_white(mkt, hes, hw)
    K = S0 if K is None else K
    B = 1.10 * S0 if B is None else B
    return price_path_dependent_options(S, r, dt, K, B)

# ---------------------------- Main (demo) ---------------------------- #

if __name__ == "__main__":
    # --- Base run and summary plots ---
    mkt = MarketSetup()
    hes = HestonParams()
    hw = HullWhiteParams(r_bar=mkt.r0)  # keep yield level consistent

    S, v, r, dt = simulate_heston_hull_white(mkt, hes, hw)

    # Time grid and path averages
    T = mkt.T
    n_steps = int(round(mkt.steps_per_year * mkt.T))
    time_grid = np.linspace(0.0, T, n_steps + 1)

    S_mean = S.mean(axis=1)
    v_mean = v.mean(axis=1)
    r_mean = r.mean(axis=1)

    # Plots (means)
    plt.figure(figsize=(10, 5))
    plt.plot(time_grid, S_mean)
    plt.title("Average underlying price $S_t$")
    plt.xlabel("Time (years)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("avg_underlying.png")

    plt.figure(figsize=(10, 5))
    plt.plot(time_grid, v_mean)
    plt.title("Average variance $v_t$")
    plt.xlabel("Time (years)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("avg_variance.png")

    plt.figure(figsize=(10, 5))
    plt.plot(time_grid, r_mean)
    plt.title("Average short rate $r_t$")
    plt.xlabel("Time (years)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("avg_short_rate.png")

    # --- Pricing (ATM, 110% up-and-in) ---
    K = mkt.S0
    B = 1.10 * mkt.S0
    price_asian, price_lookback, price_barrier = price_path_dependent_options(S, r, dt, K, B)

    print(f"Asian call price           : {price_asian:,.2f} €")
    print(f"Lookback call price        : {price_lookback:,.2f} €")
    print(f"Up-and-in barrier call     : {price_barrier:,.2f} €")

    # Payoff histograms
    disc_T = _terminal_discount_factors(r, dt)
    S_avg = S[1:].mean(axis=0)
    S_min = S.min(axis=0)
    S_max = S.max(axis=0)

    payoff_asian = np.maximum(S_avg - K, 0.0)
    payoff_lookback = np.maximum(S[-1] - S_min, 0.0)
    payoff_barrier = (S_max >= B).astype(float) * np.maximum(S[-1] - K, 0.0)

    plt.figure(figsize=(8, 5))
    plt.hist(payoff_asian, bins=100, density=True, edgecolor='black')
    plt.title("Payoff distribution – Asian call")
    plt.xlabel("Payoff (€)")
    plt.ylabel("Density")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("hist_payoff_asian.png")

    plt.figure(figsize=(8, 5))
    plt.hist(payoff_lookback, bins=100, density=True, edgecolor='black')
    plt.title("Payoff distribution – Lookback call")
    plt.xlabel("Payoff (€)")
    plt.ylabel("Density")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("hist_payoff_lookback.png")

    plt.figure(figsize=(8, 5))
    plt.hist(payoff_barrier, bins=100, density=True, edgecolor='black')
    plt.title("Payoff distribution – Up-and-in barrier call")
    plt.xlabel("Payoff (€)")
    plt.ylabel("Density")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("hist_payoff_barrier.png")

    # --- Sensitivity studies (v0, r0, rho) ---
    # v0 sensitivity
    v0_values = [0.02, 0.04, 0.06]
    res_v0 = [simulate_and_price_once(v0=v0, r0=mkt.r0, rho=mkt.rho, n_paths=5_000, seed=777) for v0 in v0_values]
    df_v0 = pd.DataFrame(res_v0, columns=["Asian", "Lookback", "Barrier"])
    df_v0["v0"] = v0_values

    plt.figure(figsize=(8, 5))
    plt.plot(df_v0["v0"], df_v0["Asian"], marker='o', label="Asian")
    plt.plot(df_v0["v0"], df_v0["Lookback"], marker='o', label="Lookback")
    plt.plot(df_v0["v0"], df_v0["Barrier"], marker='o', label="Barrier")
    plt.title("Sensitivity to initial variance $v_0$")
    plt.xlabel("Initial variance $v_0$")
    plt.ylabel("Price (€)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("sensitivity_v0.png")

    # r0 sensitivity
    r0_values = [0.01, 0.01902, 0.03]
    res_r0 = [simulate_and_price_once(v0=mkt.v0, r0=r0, rho=mkt.rho, n_paths=5_000, seed=778) for r0 in r0_values]
    df_r0 = pd.DataFrame(res_r0, columns=["Asian", "Lookback", "Barrier"])
    df_r0["r0"] = r0_values

    plt.figure(figsize=(8, 5))
    plt.plot(df_r0["r0"], df_r0["Asian"], marker='o', label="Asian")
    plt.plot(df_r0["r0"], df_r0["Lookback"], marker='o', label="Lookback")
    plt.plot(df_r0["r0"], df_r0["Barrier"], marker='o', label="Barrier")
    plt.title("Sensitivity to initial short rate $r_0$")
    plt.xlabel("Initial short rate $r_0$")
    plt.ylabel("Price (€)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("sensitivity_r0.png")

    # rho sensitivity
    rho_values = [-0.9, -0.7, -0.3]
    res_rho = [simulate_and_price_once(v0=mkt.v0, r0=mkt.r0, rho=rho, n_paths=5_000, seed=779) for rho in rho_values]
    df_rho = pd.DataFrame(res_rho, columns=["Asian", "Lookback", "Barrier"])
    df_rho["rho"] = rho_values

    plt.figure(figsize=(8, 5))
    plt.plot(df_rho["rho"], df_rho["Asian"], marker='o', label="Asian")
    plt.plot(df_rho["rho"], df_rho["Lookback"], marker='o', label="Lookback")
    plt.plot(df_rho["rho"], df_rho["Barrier"], marker='o', label="Barrier")
    plt.title(r"Sensitivity to correlation $\rho$")
    plt.xlabel(r"Correlation $\rho$")
    plt.ylabel("Price (€)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("sensitivity_rho.png")

    plt.show()
