"""
exp_04_cauchy.py
Experiment 4: Cauchy process diversification.

The Cauchy process is a symmetric 1-stable process (alpha=1, beta=0).
Key properties:
  - X(t) ~ Cauchy(0, scale*t)  — linear scaling in t
  - No mean or variance
  - The sum of n independent Cauchy(0,s) is Cauchy(0, n*s)
  - For theta in Delta_n: sum_i theta_i * X_i ~ Cauchy(0, scale*t * ||theta||_1)
    Since ||theta||_1 = 1 for theta in Delta_n, the diversified portfolio has
    the SAME distribution as a single component — exact equality in distribution.

We verify:
  1. h_Y structural properties (h(x) = x for Cauchy, x>0)
  2. Exact distributional equality of any convex combination
  3. Majorization chain dominance (all equal, so all are equalities)
  4. Scaling: X(2t) =^d 2*X(t)
  5. Comparison with alpha-stable: contrast Cauchy vs positive-stable behavior
"""

import sys
sys.path.insert(0, '/workspace/project')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

from src.levy_core import check_subadditivity, check_concavity
from src.stable_samplers import sample_cauchy, sample_positive_stable, sample_symmetric_stable
from src.dominance import stochastic_dominance_check, violation_metric, cdf_gap_sweep
from src.majorization import majorization_chain_n3, is_majorized, convex_weights_sweep


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def cauchy_h_func(x):
    """
    For the Cauchy process, the Lévy measure is nu(dx) = c/x^2 dx (x>0)
    and the tail is nu((t, inf)) ~ c/t.
    Hence h_Y(x) = nu((1/x, inf)) ~ c*x, i.e. h(x) proportional to x.
    We use h(x) = x (normalized).
    """
    return np.asarray(x, dtype=float)


def cauchy_survival(scale=1.0):
    """Survival function of |Cauchy(0, scale)|: P(|X| > t) = 2/pi * arctan(scale/t)."""
    return lambda t: 2.0 / np.pi * np.arctan(scale / t)


def simulate_cauchy_portfolio(scale, n_assets, weights, n_samples, t=1.0, seed=None):
    """
    Simulate sum_i w_i * C_i where C_i are i.i.d. Cauchy(0, scale*t).
    The result is Cauchy(0, scale*t * sum|w_i|) = Cauchy(0, scale*t) for w in Delta_n.
    """
    rng = np.random.default_rng(seed)
    weights = np.asarray(weights, dtype=float)
    assets  = np.array([
        sample_cauchy(scale, n_samples, t=t, seed=rng.integers(0, 2**31))
        for _ in range(n_assets)
    ])
    return weights @ assets


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_exp_04():
    SEED      = 42
    N_SAMPLES = 100000
    SCALE     = 1.0
    T         = 1.0
    results   = []

    a_grid = np.logspace(-3, 3, 50)
    b_grid = np.logspace(-3, 3, 50)

    # -----------------------------------------------------------------------
    # Section A: h_Y structural checks for Cauchy
    # -----------------------------------------------------------------------
    print('\n=== Section A: Cauchy h_Y structural checks ===')

    sub  = check_subadditivity(cauchy_h_func, a_grid, b_grid)
    conc = check_concavity(cauchy_h_func, a_grid, b_grid)
    print(f'h(x)=x: subadditive={sub["subadditive"]} (max_viol={sub["max_violation"]:.2e})')
    print(f'h(x)=x: concave    ={conc["concave"]}     (min_res ={conc["min_residual"]:.2e})')

    results.append({
        'section':       'A_hY_checks',
        'family':        'Cauchy',
        'subadditive':   sub['subadditive'],
        'max_violation': sub['max_violation'],
        'concave':       conc['concave'],
        'min_residual':  conc['min_residual'],
    })

    # -----------------------------------------------------------------------
    # Section B: Exact equality of convex combinations
    # -----------------------------------------------------------------------
    print('\n=== Section B: Distributional equality of diversified portfolios ===')

    C1 = sample_cauchy(SCALE, N_SAMPLES, t=T, seed=SEED)
    C2 = sample_cauchy(SCALE, N_SAMPLES, t=T, seed=SEED + 1)
    C3 = sample_cauchy(SCALE, N_SAMPLES, t=T, seed=SEED + 2)

    weight_configs = [
        ([0.5, 0.5],         'n=2, (0.5,0.5)'),
        ([0.2, 0.8],         'n=2, (0.2,0.8)'),
        ([0.9, 0.1],         'n=2, (0.9,0.1)'),
        ([1/3, 1/3, 1/3],    'n=3, uniform'),
        ([0.1, 0.3, 0.6],    'n=3, (0.1,0.3,0.6)'),
    ]

    for weights, label in weight_configs:
        n = len(weights)
        if n == 2:
            B = weights[0] * C1 + weights[1] * C2
            ref = C1
        else:
            B   = weights[0] * C1 + weights[1] * C2 + weights[2] * C3
            ref = C1

        dom  = stochastic_dominance_check(ref, B)
        viol = violation_metric(ref, B)
        print(
            f'  {label}: '
            f'dom={dom["dominates"]}, equality={dom["is_equality"]}, viol={viol:.4f}'
        )
        results.append({
            'section':     'B_equality',
            'weights':     str(weights),
            'label':       label,
            'dominates':   dom['dominates'],
            'is_equality': dom['is_equality'],
            'violation':   viol,
        })

    # -----------------------------------------------------------------------
    # Section C: Majorization chain — all entries should be distributional equalities
    # -----------------------------------------------------------------------
    print('\n=== Section C: Majorization chain for Cauchy ===')

    chain = majorization_chain_n3()
    C_copies = [
        sample_cauchy(SCALE, N_SAMPLES, t=T, seed=SEED + i)
        for i in range(4)
    ]

    for i in range(len(chain) - 1):
        theta_w = chain[i]
        eta_w   = chain[i + 1]
        A_theta = sum(theta_w[j] * C_copies[j] for j in range(3))
        A_eta   = sum(eta_w[j]   * C_copies[j] for j in range(3))
        dom     = stochastic_dominance_check(A_theta, A_eta)
        print(
            f'  Chain[{i}]->[{i+1}]: '
            f'dom={dom["dominates"]}, equality={dom["is_equality"]}, '
            f'viol={dom["max_violation"]:.4f}'
        )
        results.append({
            'section':       'C_chain',
            'step':          f'{i}->{i+1}',
            'theta':         str(theta_w),
            'eta':           str(eta_w),
            'dominates':     dom['dominates'],
            'is_equality':   dom['is_equality'],
            'max_violation': dom['max_violation'],
        })

    # -----------------------------------------------------------------------
    # Section D: Time-scaling X(2t) =^d 2*X(t)
    # -----------------------------------------------------------------------
    print('\n=== Section D: Cauchy time-scaling X(2t) =^d 2*X(t) ===')

    for t_val in [0.5, 1.0, 2.0]:
        X_t  = sample_cauchy(SCALE, N_SAMPLES, t=t_val,       seed=SEED)
        X_2t = sample_cauchy(SCALE, N_SAMPLES, t=2.0 * t_val, seed=SEED + 1)
        X_scaled = 2.0 * X_t
        dom  = stochastic_dominance_check(X_2t, X_scaled)
        viol = violation_metric(X_2t, X_scaled)
        q50_2t     = float(np.percentile(np.abs(X_2t),    50))
        q50_scaled = float(np.percentile(np.abs(X_scaled), 50))
        print(
            f'  t={t_val}: q50(|X(2t)|)={q50_2t:.4f}, '
            f'q50(|2*X(t)|)={q50_scaled:.4f}, equality={dom["is_equality"]}'
        )
        results.append({
            'section':     'D_scaling',
            't':           t_val,
            'q50_X2t':     q50_2t,
            'q50_scaled':  q50_scaled,
            'is_equality': dom['is_equality'],
            'violation':   viol,
        })

    # -----------------------------------------------------------------------
    # Section E: Contrast Cauchy vs positive-stable diversification
    # -----------------------------------------------------------------------
    print('\n=== Section E: Cauchy vs positive-stable contrast ===')

    contrast_configs = [
        ('Cauchy',           None,  True),
        ('PosStable(0.5)',   0.5,   False),
        ('PosStable(0.8)',   0.8,   False),
    ]

    lam_sweep  = np.linspace(0.05, 0.95, 30)
    viol_curves = {}

    for name, alpha, is_cauchy in contrast_configs:
        if is_cauchy:
            S1 = sample_cauchy(SCALE, N_SAMPLES, t=T, seed=SEED)
            S2 = sample_cauchy(SCALE, N_SAMPLES, t=T, seed=SEED + 1)
        else:
            S1 = sample_positive_stable(alpha, N_SAMPLES, t=T, seed=SEED)
            S2 = sample_positive_stable(alpha, N_SAMPLES, t=T, seed=SEED + 1)

        viols = [violation_metric(S1, lam * S1 + (1 - lam) * S2) for lam in lam_sweep]
        viol_curves[name] = viols

        for lam in [0.2, 0.5, 0.8]:
            B    = lam * S1 + (1 - lam) * S2
            dom  = stochastic_dominance_check(S1, B)
            viol = violation_metric(S1, B)
            print(f'  {name}, lambda={lam}: dom={dom["dominates"]}, viol={viol:.4f}')
            results.append({
                'section':   'E_contrast',
                'process':   name,
                'lambda':    lam,
                'dominates': dom['dominates'],
                'violation': viol,
                'is_strict': dom['is_strict'],
            })

    # -----------------------------------------------------------------------
    # Section F: n-asset sweep for Cauchy
    # -----------------------------------------------------------------------
    print('\n=== Section F: n-asset uniform portfolio for Cauchy ===')

    for n_assets in [2, 5, 10, 20]:
        weights = np.ones(n_assets) / n_assets
        rng     = np.random.default_rng(SEED)
        portfolio = np.zeros(N_SAMPLES)
        for k in range(n_assets):
            portfolio += weights[k] * sample_cauchy(SCALE, N_SAMPLES, t=T,
                                                    seed=rng.integers(0, 2**31))
        ref = sample_cauchy(SCALE, N_SAMPLES, t=T, seed=SEED)
        dom = stochastic_dominance_check(ref, portfolio)
        viol = violation_metric(ref, portfolio)
        q75_ref  = float(np.percentile(np.abs(ref),       75))
        q75_port = float(np.percentile(np.abs(portfolio), 75))
        print(
            f'  n={n_assets}: equality={dom["is_equality"]}, viol={viol:.4f}, '
            f'q75(ref)={q75_ref:.4f}, q75(port)={q75_port:.4f}'
        )
        results.append({
            'section':     'F_n_asset',
            'n_assets':    n_assets,
            'is_equality': dom['is_equality'],
            'violation':   viol,
            'q75_ref':     q75_ref,
            'q75_portfolio': q75_port,
        })

    # -----------------------------------------------------------------------
    # Plots
    # -----------------------------------------------------------------------

    # 1. h(x) for Cauchy vs positive stable
    x_plot = np.logspace(-2, 2, 200)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].plot(x_plot, cauchy_h_func(x_plot), color='darkorange', label='Cauchy: h(x)=x')
    axes[0].set_xscale('log'); axes[0].set_yscale('log')
    axes[0].set_title('h(x) for Cauchy'); axes[0].legend(); axes[0].set_xlabel('x')
    for i, alpha_h in enumerate([0.5, 0.8]):
        axes[i + 1].plot(x_plot, x_plot ** alpha_h, color='steelblue',
                         label=f'PosStable: h(x)=x^{alpha_h}')
        axes[i + 1].set_xscale('log'); axes[i + 1].set_yscale('log')
        axes[i + 1].set_title(f'h(x) for alpha={alpha_h}')
        axes[i + 1].legend(); axes[i + 1].set_xlabel('x')
    plt.suptitle('h_Y functions: Cauchy vs positive-stable')
    plt.tight_layout()
    plt.savefig('/workspace/project/results/exp_04_h_functions.png', dpi=100)
    plt.close()

    # 2. CDF: single Cauchy vs diversified combinations
    pcts = np.linspace(5, 95, 200)  # avoid extreme tails for Cauchy
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    C1p = sample_cauchy(SCALE, N_SAMPLES, t=T, seed=SEED)
    C2p = sample_cauchy(SCALE, N_SAMPLES, t=T, seed=SEED + 1)
    for ax, lam, title in [
        (axes[0], 0.5, 'lambda=0.5 (uniform)'),
        (axes[1], 0.2, 'lambda=0.2 (unequal)'),
    ]:
        Bplot = lam * C1p + (1 - lam) * C2p
        ax.plot(np.percentile(C1p,  pcts), pcts / 100, label='Single Cauchy', color='royalblue')
        ax.plot(np.percentile(Bplot, pcts), pcts / 100, label=f'Portfolio ({title})',
                color='tomato', linestyle='--')
        ax.set_title(f'Cauchy CDF: {title}')
        ax.set_xlabel('x'); ax.set_ylabel('CDF'); ax.legend()
    plt.suptitle('Cauchy: single vs diversified portfolios (distributions are equal)')
    plt.tight_layout()
    plt.savefig('/workspace/project/results/exp_04_cauchy_cdf.png', dpi=100)
    plt.close()

    # 3. Violation sweep: Cauchy vs positive-stable
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {'Cauchy': 'darkorange', 'PosStable(0.5)': 'steelblue', 'PosStable(0.8)': 'seagreen'}
    for name, viols in viol_curves.items():
        ax.plot(lam_sweep, viols, label=name, color=colors[name])
    ax.set_xlabel('lambda')
    ax.set_ylabel('violation metric')
    ax.set_title('Violation metric vs lambda: Cauchy vs positive-stable')
    ax.legend()
    plt.tight_layout()
    plt.savefig('/workspace/project/results/exp_04_violation_contrast.png', dpi=100)
    plt.close()

    # 4. Majorization chain CDF overlay for Cauchy
    chain    = majorization_chain_n3()
    C_chain  = [sample_cauchy(SCALE, N_SAMPLES, t=T, seed=SEED + i) for i in range(4)]
    chain_labels = [
        '(1/3,1/3,1/3)', '(1/4,1/4,1/2)', '(0,1/2,1/2)', '(0,0,1)'
    ]
    fig, ax = plt.subplots(figsize=(8, 5))
    pcts2 = np.linspace(5, 95, 200)
    palette = plt.cm.viridis(np.linspace(0.15, 0.9, len(chain)))
    for i, (theta_w, label, col) in enumerate(zip(chain, chain_labels, palette)):
        port = sum(theta_w[j] * C_chain[j] for j in range(3))
        ax.plot(np.percentile(port, pcts2), pcts2 / 100, label=label, color=col)
    ax.set_xlabel('x'); ax.set_ylabel('CDF')
    ax.set_title('Cauchy majorization chain: all CDFs coincide')
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig('/workspace/project/results/exp_04_chain_cdf.png', dpi=100)
    plt.close()

    # 5. n-asset convergence: |violation| vs n (Cauchy should stay near 0)
    n_list  = [2, 3, 5, 8, 10, 15, 20]
    viols_n = []
    for n_a in n_list:
        rng_n = np.random.default_rng(SEED)
        port  = np.zeros(50000)
        for k in range(n_a):
            port += (1.0 / n_a) * sample_cauchy(SCALE, 50000, t=T,
                                                  seed=rng_n.integers(0, 2**31))
        ref_n = sample_cauchy(SCALE, 50000, t=T, seed=SEED)
        viols_n.append(violation_metric(ref_n, port))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(n_list, viols_n, 'o-', color='darkorange')
    ax.set_xlabel('Number of assets n')
    ax.set_ylabel('violation metric')
    ax.set_title('Cauchy: violation metric vs portfolio size n\n(should remain ~0)')
    plt.tight_layout()
    plt.savefig('/workspace/project/results/exp_04_n_asset_violation.png', dpi=100)
    plt.close()

    # -----------------------------------------------------------------------
    # Save results
    # -----------------------------------------------------------------------
    df = pd.DataFrame(results)
    df.to_csv('/workspace/project/results/exp_04_results.csv', index=False)
    print('\nExp 04 done. Results saved.')

    return {'experiment': 'exp_04', 'n_results': len(results)}


if __name__ == '__main__':
    run_exp_04()
