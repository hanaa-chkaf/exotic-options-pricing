# Heston–Hull–White Monte Carlo Pricer (Asian, Lookback, Up-and-In)

Monte Carlo pricer for path-dependent equity options under **stochastic volatility** (Heston) and **stochastic short rates** (Hull–White).  
Implements numerically stable schemes, variance reduction, and sensitivity studies.

- Underlying: Heston ($v_t$) with equity–variance correlation $\rho$
- Short rate: Hull–White (Ornstein–Uhlenbeck) with exact discretization
- Options: Arithmetic Asian call, Lookback call (fixed strike), Up-and-In barrier call
- Schemes: log–Euler for $S_t$, full-truncation Euler for $v_t$, exact OU for $r_t$
- Discounting: trapezoidal rule for $\int_0^T r_s\,ds$
- Variance reduction: antithetic variates (optional)

---

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python hhw_mc_pricer.py
```

The script prints Monte Carlo prices and saves figures:
- `avg_underlying.png`, `avg_variance.png`, `avg_short_rate.png`
- `hist_payoff_asian.png`, `hist_payoff_lookback.png`, `hist_payoff_barrier.png`
- `sensitivity_v0.png`, `sensitivity_r0.png`, `sensitivity_rho.png`

---

## Model: risk-neutral dynamics

We work under the risk-neutral measure. The equity price $S_t$, variance $v_t$, and short rate $r_t$ evolve as:

$$
\begin{aligned}
\mathrm{d}S_t&=r_t S_t\,\mathrm{d}t+\sqrt{v_t}\,S_t\,\mathrm{d}W_t^S,\\
\mathrm{d}v_t&=\kappa(\theta-v_t)\,\mathrm{d}t+\sigma_v\sqrt{v_t}\,\mathrm{d}W_t^v,\\
\mathrm{d}r_t&=a(\bar r-r_t)\,\mathrm{d}t+\sigma_r\,\mathrm{d}W_t^r,
\end{aligned}
$$

with $\mathrm{Corr}(\mathrm{d}W_t^S,\mathrm{d}W_t^v)=\rho$ and $\mathrm{d}W_t^r$ independent of both.  
Parameters:
- Heston: $\kappa$ (mean reversion), $\theta$ (long-run variance), $\sigma_v$ (vol of vol), $\rho$ (spot–variance correlation).
- Hull–White: $a$ (mean reversion), $\sigma_r$ (rate vol), $\bar r$ (long-run mean).
