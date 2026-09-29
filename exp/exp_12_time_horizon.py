"""
exp_12_time_horizon.py
Experiment 12: Time-horizon non-uniformity — Proposition 13.

Analyses a compound Poisson process whose PGF is Q(z)^t where
    Q(z) = (2 - sqrt(1-z)) / (2*(1+sqrt(1-z)))

The lambda_k coefficients of log Q(z) are the jump-rate parameters.

Key finding: for this process, the stochastic ordering A <=_st B (single copy vs
diversified portfolio) FAILS at short time horizons but HOLDS at long horizons.
This demonstrates that diversification ordering is NOT uniform in time.

Steps:
  1. Compute lambda_k via mpmath Taylor expansion.
  2. Compute the exact distribution P(X_t = m) via PGF/FFT.
  3. Monte Carlo simulation of X_t.
  4. Short-horizon analysis (t=0.1): check if A <=_st B — expect FAILURE.
  5. Long-horizon sweep: identify T_epsilon where violations disappear.
  6. Plot horizon-switch behaviour.
"""

import sys
sys.path.insert(0, '/workspace/project')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from mpmath import mp, log, sqrt, taylor as mp_taylor

from src.dominance import stochastic_dominance_check, violation_metric, empirical_cdf

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

mp.dps     = 50
K_MAX      = 30       # number of Taylor coefficients
N_SAMPLES  = 50000    # Monte Carlo sample size
SEED       = 42
M_MAX      = 200      # max support for PGF inversion


# ---------------------------------------------------------------------------
# Step 1: Compute lambda_k from log Q(z)
# ---------------------------------------------------------------------------

def logQ(z):
    return log((2 - sqrt(1 - z)) / (2 * (1 + sqrt(1 - z))))


def compute_lambda_k(K_max=K_MAX):
    """
    Return list lambda_k[0..K_max-1] where lambda_k[j] is the (j+1)-th Taylor
    coefficient of log Q(z) at z=0.  (Index 0 corresponds to k=1.)
    """
    coeffs   = mp_taylor(logQ, 0, K_max)   # coeffs[k] = k-th Taylor coeff
    lambda_k = [float(coeffs[k]) for k in range(1, K_max + 1)]
    return lambda_k


# ---------------------------------------------------------------------------
# Step 2: Exact distribution via compound Poisson convolution
# ---------------------------------------------------------------------------

def compute_Xt_dist(lambda_k, t, M_max=M_MAX):
    """
    Compute P(X_t = m) for m = 0, 1, ..., M_max using direct convolution.

    X_t is compound Poisson with total rate Lambda = sum(lambda_k) and
    jump-size PMF g[k] = lambda_k / Lambda.

    P(X_t = m) = sum_{n=0}^infty  Poisson(Lambda*t; n) * P(Y_1+...+Y_n = m)

    The inner convolution P(Y_1+...+Y_n = m) is built iteratively up to the
    Poisson probability cutoff 1e-14.
    """
    Lambda  = sum(lambda_k)
    K       = len(lambda_k)

    # Jump PMF: g[0]=0 (no zero jumps), g[k] = lambda_k / Lambda for k=1,...,K
    g = np.zeros(K + 1)
    for k_idx, lk in enumerate(lambda_k):
        g[k_idx + 1] = lk / Lambda

    Lambda_t = Lambda * t
    probs    = np.zeros(M_max + 1)

    # conv_n[m] = P(Y_1 + ... + Y_n = m), starting with n=0
    conv_n    = np.zeros(M_max + 1)
    conv_n[0] = 1.0                       # n=0: empty sum = 0 with prob 1

    poisson_n = np.exp(-Lambda_t)         # P(N_t = 0)
    probs    += poisson_n * conv_n

    n_max = max(10, int(Lambda_t + 15.0 * (Lambda_t ** 0.5 + 1.0)))
    for n in range(1, n_max + 1):
        poisson_n *= Lambda_t / n
        if poisson_n < 1e-14:
            break
        # Convolve accumulated distribution with one additional jump
        full     = np.convolve(conv_n, g)
        conv_n   = np.zeros(M_max + 1)
        take     = min(len(full), M_max + 1)
        conv_n[:take] = full[:take]
        probs += poisson_n * conv_n

    probs = np.maximum(probs, 0.0)
    s = probs.sum()
    if s > 0:
        probs /= s
    return probs            # probs[m] = P(X_t = m)


# ---------------------------------------------------------------------------
# Step 3: Monte Carlo simulation
# ---------------------------------------------------------------------------

def simulate_Xt(lambda_k, t, N, seed=SEED):
    """
    Simulate N iid realisations of X_t via compound Poisson thinning.

    lambda_k  : list of jump-rate parameters (k=1,...,K)
    t         : time horizon
    N         : number of samples
    """
    rng      = np.random.default_rng(seed)
    Lambda   = sum(lambda_k)
    K        = len(lambda_k)

    jump_probs = np.array(lambda_k) / Lambda
    jump_sizes = np.arange(1, K + 1)

    n_jumps  = rng.poisson(Lambda * t, N)
    samples  = np.zeros(N, dtype=float)

    # Vectorised over jump-count values to avoid Python loop over N paths
    unique_counts = np.unique(n_jumps)
    for n in unique_counts:
        if n == 0:
            continue
        idx     = np.where(n_jumps == n)[0]
        n_paths = len(idx)
        draws   = rng.choice(jump_sizes, size=n_paths * n, p=jump_probs)
        samples[idx] = draws.reshape(n_paths, n).sum(axis=1)

    return samples


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_exp_12():
    results = []

    # -----------------------------------------------------------------------
    # Step 1: Coefficients
    # -----------------------------------------------------------------------
    print('=== Step 1: Computing lambda_k ===')
    lambda_k    = compute_lambda_k(K_MAX)
    Lambda_total = sum(lambda_k)
    print(f'  Total intensity (partial sum, K={K_MAX}): {Lambda_total:.6f}')
    print(f'  log(4) = {np.log(4):.6f}')
    print(f'  lambda_1..5: {lambda_k[:5]}')

    results.append({
        'step':          'coefficients',
        'Lambda_partial':Lambda_total,
        'log4':          np.log(4),
        'lambda_1':      lambda_k[0],
        'lambda_2':      lambda_k[1],
    })

    # -----------------------------------------------------------------------
    # Step 2: Exact distribution at t=0.1 and t=1.0
    # -----------------------------------------------------------------------
    print('\n=== Step 2: Exact distribution validation ===')
    for t_val in [0.1, 1.0]:
        probs = compute_Xt_dist(lambda_k, t_val, M_MAX)
        # Compare to P(X=0) = exp(-Lambda*t) (approximate, from CP structure)
        p0_exact_approx = np.exp(-Lambda_total * t_val)
        print(f'  t={t_val}: P(X=0)={probs[0]:.6f}, '
              f'exp(-Lambda*t)≈{p0_exact_approx:.6f}, '
              f'E[X]≈{sum(m*probs[m] for m in range(len(probs))):.4f}')
        results.append({
            'step':     'exact_dist',
            't':        t_val,
            'P_X0':     float(probs[0]),
            'p0_approx':float(p0_exact_approx),
            'E_X':      float(sum(m * probs[m] for m in range(len(probs)))),
        })

    # -----------------------------------------------------------------------
    # Step 3: Monte Carlo validation at t=0.1
    # -----------------------------------------------------------------------
    print('\n=== Step 3: Monte Carlo validation at t=0.1 ===')
    X_mc = simulate_Xt(lambda_k, t=0.1, N=N_SAMPLES, seed=SEED)
    probs_01 = compute_Xt_dist(lambda_k, 0.1, M_MAX)
    p0_mc   = float(np.mean(X_mc == 0))
    p0_pgf  = float(probs_01[0])
    print(f'  MC P(X=0)={p0_mc:.4f}, PGF P(X=0)={p0_pgf:.4f}')
    results.append({
        'step':    'mc_validation',
        't':       0.1,
        'p0_mc':   p0_mc,
        'p0_pgf':  p0_pgf,
        'abs_err': abs(p0_mc - p0_pgf),
    })

    # -----------------------------------------------------------------------
    # Step 4 & 5: Short-horizon non-diversification
    # -----------------------------------------------------------------------
    print('\n=== Step 4: Short-horizon analysis (t=0.1) ===')
    t_short   = 0.1
    lam_grid  = [0.1, 0.3, 0.5, 0.7, 0.9]

    # Pre-simulate single copies; each check uses fresh copies for independence
    for lam_w in lam_grid:
        X1 = simulate_Xt(lambda_k, t_short, N_SAMPLES, seed=SEED)
        X2 = simulate_Xt(lambda_k, t_short, N_SAMPLES, seed=SEED + 1)
        A  = X1
        B  = lam_w * X1 + (1.0 - lam_w) * X2

        dom  = stochastic_dominance_check(A, B)
        viol = violation_metric(A, B)

        print(f'  t={t_short}, lambda_w={lam_w}: A<=_st B={dom["dominates"]}, '
              f'violation={viol:.4f}  [expect FAILURE]')
        results.append({
            'step':         'short_horizon',
            't':            t_short,
            'lambda_w':     lam_w,
            'dominates':    dom['dominates'],
            'violation':    viol,
            'max_violation':dom['max_violation'],
        })

    # -----------------------------------------------------------------------
    # Step 6: Long-horizon sweep
    # -----------------------------------------------------------------------
    print('\n=== Step 5: Long-horizon sweep ===')
    t_sweep    = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
    lam_sweep  = [0.1, 0.3, 0.5]

    violation_matrix = np.zeros((len(t_sweep), len(lam_sweep)))

    for ti, t_val in enumerate(t_sweep):
        for li, lam_w in enumerate(lam_sweep):
            X1 = simulate_Xt(lambda_k, t_val, N_SAMPLES, seed=SEED)
            X2 = simulate_Xt(lambda_k, t_val, N_SAMPLES, seed=SEED + 2)
            A  = X1
            B  = lam_w * X1 + (1.0 - lam_w) * X2

            dom  = stochastic_dominance_check(A, B)
            viol = violation_metric(A, B)
            violation_matrix[ti, li] = viol

            print(f'  t={t_val:5.1f}, lambda_w={lam_w}: '
                  f'dominates={dom["dominates"]}, violation={viol:.4f}')
            results.append({
                'step':      'horizon_sweep',
                't':         t_val,
                'lambda_w':  lam_w,
                'dominates': dom['dominates'],
                'violation': viol,
            })

    # Identify transition threshold: smallest t where violation < 0.01
    transition_t = {}
    for li, lam_w in enumerate(lam_sweep):
        viols = violation_matrix[:, li]
        below = [t_sweep[ti] for ti, v in enumerate(viols) if v < 0.01]
        transition_t[lam_w] = min(below) if below else np.inf
        print(f'  lambda_w={lam_w}: transition T_eps ≈ {transition_t[lam_w]}')

    # -----------------------------------------------------------------------
    # Plot: horizon-switch behaviour
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: violation metric vs t for each lambda_w
    ax = axes[0]
    markers = ['o', 's', '^']
    colors  = ['royalblue', 'tomato', 'seagreen']
    for li, (lam_w, mk, col) in enumerate(zip(lam_sweep, markers, colors)):
        ax.plot(t_sweep, violation_matrix[:, li],
                marker=mk, color=col, lw=1.8, markersize=6,
                label=f'λ_w={lam_w}')
    ax.axhline(0.01, color='gray', linestyle=':', lw=1.2, label='tol=0.01')
    ax.set_xlabel('Time horizon t')
    ax.set_ylabel('Violation metric')
    ax.set_title('Violation (A ≤_st B) vs time horizon')
    ax.legend(fontsize=9)
    ax.set_xscale('log')

    # Right: CDF comparison at t=0.1 and t=5.0 for lambda_w=0.5
    lam_w_plot = 0.5
    ax = axes[1]
    for t_val, col, ls in [(0.1, 'royalblue', '-'), (5.0, 'tomato', '--')]:
        X1 = simulate_Xt(lambda_k, t_val, N_SAMPLES, seed=SEED)
        X2 = simulate_Xt(lambda_k, t_val, N_SAMPLES, seed=SEED + 3)
        A  = X1
        B  = lam_w_plot * X1 + (1.0 - lam_w_plot) * X2
        xA, FA = empirical_cdf(A)
        xB, FB = empirical_cdf(B)
        ax.plot(xA, FA, color=col, lw=1.5, linestyle=ls, label=f'A (t={t_val})')
        ax.plot(xB, FB, color=col, lw=1.5, linestyle=':', label=f'B (t={t_val})')
    ax.set_xlabel('x')
    ax.set_ylabel('CDF')
    ax.set_title(f'CDF comparison: A vs B (λ_w={lam_w_plot}), t=0.1 vs t=5')
    ax.legend(fontsize=8)

    plt.suptitle('Exp 12: Time-horizon non-uniformity (Proposition 13)', fontsize=12)
    plt.tight_layout()
    plt.savefig('/workspace/project/results/exp_12_horizon_switch.png', dpi=100)
    plt.close()

    # -----------------------------------------------------------------------
    # Save CSV
    # -----------------------------------------------------------------------
    df = pd.DataFrame(results)
    df.to_csv('/workspace/project/results/exp_12_results.csv', index=False)
    print('\nExp 12 done. Results saved.')

    summary = {
        'experiment':    'exp_12',
        'Lambda_partial': Lambda_total,
        'log4':           np.log(4),
        'n_samples':      N_SAMPLES,
        'n_results':      len(results),
        'transition_t':   transition_t,
    }
    return summary


if __name__ == '__main__':
    run_exp_12()
