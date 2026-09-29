"""
exp_01_univariate_levy.py
Experiment 1: Univariate positive-stable Lévy diversification.

Tests:
  - Subadditivity and concavity of h(x) = x^alpha for alpha in {0.5, 0.8}
  - Infinite-mean property via truncated-mean sequences
  - Stochastic dominance of convex combinations for n=2 portfolios
  - Reverse-diversification chain for n=3 portfolios (majorization chain)
  - Density-form g(u) = u^alpha compatibility check
"""

import sys
sys.path.insert(0, '/workspace/project')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from src.levy_core import check_subadditivity, check_concavity
from src.stable_samplers import sample_positive_stable
from src.dominance import stochastic_dominance_check, violation_metric
from src.majorization import majorization_chain_n3, is_majorized


def run_exp_01():
    SEED = 42
    N = 100000
    results = []

    alphas   = [0.5, 0.8]
    horizons = [0.1, 0.5, 1.0, 2.0]

    # h(x) = x^alpha for a positive alpha-stable Lévy measure tail
    a_grid = np.logspace(-4, 3, 50)
    b_grid = np.logspace(-4, 3, 50)

    for alpha in alphas:
        h = lambda x, a=alpha: x ** a
        sub  = check_subadditivity(h, a_grid, b_grid)
        conc = check_concavity(h, a_grid, b_grid)
        print(f'alpha={alpha}: subadditive={sub["subadditive"]}, concave={conc["concave"]}')

        # Proposition 2: infinite-mean check via truncated means
        X_large = sample_positive_stable(alpha, 100000, t=1.0, seed=SEED)
        trunc_means = [np.mean(np.minimum(X_large, T)) for T in [1, 10, 100, 1000, 10000]]
        print(f'  Truncated means at T=1,10,...,10000: {[f"{m:.2f}" for m in trunc_means]}')

        # n=2 portfolio: theta=(lambda, 1-lambda), test dominance of X vs B
        for t in horizons:
            X1 = sample_positive_stable(alpha, N, t=t, seed=SEED)
            X2 = sample_positive_stable(alpha, N, t=t, seed=SEED + 1)

            for lam in [0.2, 0.5, 0.8]:
                theta = [lam, 1 - lam]
                B     = theta[0] * X1 + theta[1] * X2
                dom   = stochastic_dominance_check(X1, B)
                viol  = violation_metric(X1, B)
                results.append({
                    'alpha':     alpha,
                    't':         t,
                    'theta0':    lam,
                    'dominates': dom['dominates'],
                    'violation': viol,
                    'is_strict': dom['is_strict'],
                })
                print(
                    f'  alpha={alpha},t={t},lambda={lam}: '
                    f'dom={dom["dominates"]},viol={viol:.4f}'
                )

        # n=3 majorization chain
        chain   = majorization_chain_n3()
        X_copies = [
            sample_positive_stable(alpha, N, t=1.0, seed=SEED + i)
            for i in range(4)
        ]
        for i in range(len(chain) - 1):
            theta_w = chain[i]
            eta_w   = chain[i + 1]
            A_theta = sum(theta_w[j] * X_copies[j] for j in range(3))
            A_eta   = sum(eta_w[j]   * X_copies[j] for j in range(3))
            dom     = stochastic_dominance_check(A_theta, A_eta)
            print(f'  RevDiv chain[{i}]->[{i+1}]: dom={dom["dominates"]}')
            results.append({
                'alpha':     alpha,
                't':         1.0,
                'theta0':    str(theta_w),
                'eta0':      str(eta_w),
                'dominates': dom['dominates'],
                'violation': dom['max_violation'],
                'is_strict': dom['is_strict'],
                'type':      'rev_div',
            })

    # Density-form check: g(u) = u^alpha  =>  h(x) = x^alpha (same function)
    for alpha in alphas:
        h_g  = lambda x, a=alpha: x ** a
        sub  = check_subadditivity(h_g, a_grid, b_grid)
        conc = check_concavity(h_g, a_grid, b_grid)
        print(
            f'Density-form g(u)=u^{alpha}: '
            f'subadditive={sub["subadditive"]}, concave={conc["concave"]}'
        )
        results.append({
            'alpha':       alpha,
            'type':        'density_form',
            'subadditive': sub['subadditive'],
            'concave':     conc['concave'],
        })

    # -----------------------------------------------------------------------
    # Scaling validation
    # -----------------------------------------------------------------------
    for alpha in alphas:
        from src.stable_samplers import validate_positive_stable_scaling
        val = validate_positive_stable_scaling(alpha, seed=SEED)
        print(
            f'Scaling check alpha={alpha}: ratio={val["ratio"]:.4f}, '
            f'ok={val["scaling_ok"]}'
        )
        results.append({
            'alpha':      alpha,
            'type':       'scaling_check',
            'ratio':      val['ratio'],
            'scaling_ok': val['scaling_ok'],
        })

    # -----------------------------------------------------------------------
    # Plots
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    x = np.logspace(-2, 2, 200)
    for i, alpha in enumerate(alphas):
        axes[i].plot(x, x ** alpha, label=f'h(x)=x^{alpha}', color='steelblue')
        axes[i].set_xscale('log')
        axes[i].set_title(f'alpha={alpha}')
        axes[i].legend()
        axes[i].set_xlabel('x')
        axes[i].set_ylabel('h(x)')
    plt.tight_layout()
    plt.savefig('/workspace/project/results/exp_01_h_functions.png', dpi=100)
    plt.close()

    # CDF comparison plot for alpha=0.5, t=1.0, lambda=0.5
    alpha_plot = 0.5
    X1p = sample_positive_stable(alpha_plot, N, t=1.0, seed=SEED)
    X2p = sample_positive_stable(alpha_plot, N, t=1.0, seed=SEED + 1)
    Bp  = 0.5 * X1p + 0.5 * X2p

    fig, ax = plt.subplots(figsize=(7, 5))
    pcts = np.linspace(1, 99, 300)
    ax.plot(np.percentile(X1p, pcts), pcts / 100, label='X1 (single)', color='royalblue')
    ax.plot(np.percentile(Bp,  pcts), pcts / 100, label='0.5X1+0.5X2', color='tomato', linestyle='--')
    ax.set_xscale('log')
    ax.set_xlabel('x')
    ax.set_ylabel('CDF')
    ax.set_title(f'CDF comparison: alpha={alpha_plot}, t=1.0')
    ax.legend()
    plt.tight_layout()
    plt.savefig('/workspace/project/results/exp_01_cdf_comparison.png', dpi=100)
    plt.close()

    # Violation vs lambda plot for each (alpha, t)
    fig, axes = plt.subplots(len(alphas), len(horizons), figsize=(14, 6), sharey=True)
    lam_grid = np.linspace(0.05, 0.95, 30)
    for i, alpha in enumerate(alphas):
        for j, t in enumerate(horizons):
            X1v = sample_positive_stable(alpha, 30000, t=t, seed=SEED)
            X2v = sample_positive_stable(alpha, 30000, t=t, seed=SEED + 1)
            viols = [violation_metric(X1v, lam * X1v + (1 - lam) * X2v) for lam in lam_grid]
            axes[i][j].plot(lam_grid, viols, color='steelblue')
            axes[i][j].set_title(f'a={alpha}, t={t}', fontsize=8)
            axes[i][j].set_xlabel('lambda', fontsize=7)
            if j == 0:
                axes[i][j].set_ylabel('violation', fontsize=7)
    plt.suptitle('CDF violation metric vs lambda', fontsize=10)
    plt.tight_layout()
    plt.savefig('/workspace/project/results/exp_01_violation_sweep.png', dpi=100)
    plt.close()

    # -----------------------------------------------------------------------
    # Save results
    # -----------------------------------------------------------------------
    df = pd.DataFrame(results)
    df.to_csv('/workspace/project/results/exp_01_results.csv', index=False)
    print('Exp 01 done. Results saved.')

    return {'experiment': 'exp_01', 'n_results': len(results), 'alphas': alphas}


if __name__ == '__main__':
    run_exp_01()
