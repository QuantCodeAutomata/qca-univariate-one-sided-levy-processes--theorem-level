"""
exp_03_negative_jumps.py
Experiment 3: Negative-jump Lévy processes and diversification failure.

When a Lévy process has negative jumps, the h_Y subadditivity / concavity
properties may fail, and diversification need not produce stochastic dominance.

We test:
  1. Mixed-sign jump processes: positive Pareto + negative Pareto.
  2. Symmetric stable processes (beta=0): balanced positive/negative jumps.
  3. Variance-Gamma-like process: Brownian motion + compound Poisson with
     bilateral jumps.
  4. Direct comparison of h_Y structural checks for bilateral vs
     unilateral jump measures.
  5. Majorization chain dominance — does it hold, partially hold, or fail?
"""

import sys
sys.path.insert(0, '/workspace/project')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

from src.levy_core import (
    LevyTriplet, check_subadditivity, check_concavity, check_negative_jump_mass
)
from src.stable_samplers import sample_symmetric_stable
from src.dominance import stochastic_dominance_check, violation_metric, cdf_gap_sweep
from src.majorization import majorization_chain_n3, is_majorized, convex_weights_sweep


# ---------------------------------------------------------------------------
# Bilateral jump samplers (return signed values)
# ---------------------------------------------------------------------------

def bilateral_pareto_sampler(tail_pos, tail_neg, p_pos=0.5, x_min=0.5):
    """
    Bilateral Pareto: with prob p_pos a positive jump ~ Pareto(tail_pos),
    with prob 1-p_pos a negative jump ~ -Pareto(tail_neg).
    """
    def sampler(size, rng):
        signs  = rng.choice([1, -1], size=size, p=[p_pos, 1 - p_pos])
        U      = rng.uniform(0.0, 1.0, size=size)
        # Each component uses its own tail index depending on sign
        pos_mask = signs == 1
        magnitudes = np.empty(size)
        magnitudes[pos_mask]  = x_min * (1 - U[pos_mask])  ** (-1.0 / tail_pos)
        magnitudes[~pos_mask] = x_min * (1 - U[~pos_mask]) ** (-1.0 / tail_neg)
        return signs * magnitudes
    return sampler


def simulate_bilateral_cp_terminal(intensity, sampler_fn, t, n_samples, seed=None):
    """Compound Poisson terminal value with bilateral (signed) jumps."""
    rng    = np.random.default_rng(seed)
    lam    = intensity * t
    N      = rng.poisson(lam, size=n_samples)
    totals = np.zeros(n_samples, dtype=float)

    unique_counts = np.unique(N)
    for n in unique_counts:
        if n == 0:
            continue
        idx    = np.where(N == n)[0]
        n_paths = len(idx)
        jumps  = sampler_fn(n_paths * n, rng).reshape(n_paths, n)
        totals[idx] = jumps.sum(axis=1)

    return totals


def variance_gamma_sampler(sigma_bm, intensity, jump_sampler_fn, t, n_samples, seed=None):
    """
    Variance-Gamma-like: BM component + bilateral CP component.
    Terminal value: X_t = sigma * W_t + CP_t
    """
    rng  = np.random.default_rng(seed)
    bm   = sigma_bm * rng.normal(0.0, np.sqrt(t), size=n_samples)
    cp   = simulate_bilateral_cp_terminal(
        intensity, jump_sampler_fn, t, n_samples, seed=rng.integers(0, 2**31)
    )
    return bm + cp


# ---------------------------------------------------------------------------
# h_Y for bilateral measure (positive-tail only, since h is defined on (0,inf))
# ---------------------------------------------------------------------------

def bilateral_h_Y_pos(tail_pos, p_pos, x_min=0.5):
    """h_Y(x) = p_pos * P(Y_pos > 1/x) for the positive component.
    Handles both scalar and array inputs.
    """
    def h(x):
        x  = np.asarray(x, dtype=float)
        t  = 1.0 / x
        # Where t < x_min the full positive mass p_pos applies
        result = np.where(t < x_min, p_pos, p_pos * (x_min / t) ** tail_pos)
        return result
    return h


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_exp_03():
    SEED      = 42
    N_SAMPLES = 80000
    INTENSITY = 2.0
    T         = 1.0
    results   = []

    a_grid = np.logspace(-3, 3, 40)
    b_grid = np.logspace(-3, 3, 40)

    # -----------------------------------------------------------------------
    # Section A: bilateral compound Poisson processes
    # -----------------------------------------------------------------------
    print('\n=== Section A: Bilateral CP processes ===')

    bilateral_families = {
        'BiPareto(1.5,1.5,p=0.7)': bilateral_pareto_sampler(1.5, 1.5, p_pos=0.7),
        'BiPareto(1.5,1.5,p=0.5)': bilateral_pareto_sampler(1.5, 1.5, p_pos=0.5),
        'BiPareto(0.8,2.0,p=0.6)': bilateral_pareto_sampler(0.8, 2.0, p_pos=0.6),
    }

    for fname, bsamp in bilateral_families.items():
        print(f'\n--- {fname} ---')

        # h_Y for positive tail
        if 'p=0.7' in fname:
            p_pos, tail_pos = 0.7, 1.5
        elif 'p=0.5' in fname:
            p_pos, tail_pos = 0.5, 1.5
        else:
            p_pos, tail_pos = 0.6, 0.8

        h_pos = bilateral_h_Y_pos(tail_pos, p_pos)
        sub   = check_subadditivity(h_pos, a_grid, b_grid)
        conc  = check_concavity(h_pos, a_grid, b_grid)

        nu_neg_mass = 1.0 - p_pos  # positive mass on negative side
        has_no_neg  = check_negative_jump_mass(nu_neg_mass)

        print(f'  has_no_neg_jumps={has_no_neg}')
        print(f'  h_Y(pos-tail) subadditive={sub["subadditive"]}, concave={conc["concave"]}')

        results.append({
            'section':       'A_bilateral_cp',
            'family':        fname,
            'has_no_neg':    has_no_neg,
            'subadditive':   sub['subadditive'],
            'concave':       conc['concave'],
        })

        # n=2 dominance
        CP1 = simulate_bilateral_cp_terminal(INTENSITY, bsamp, T, N_SAMPLES, seed=SEED)
        CP2 = simulate_bilateral_cp_terminal(INTENSITY, bsamp, T, N_SAMPLES, seed=SEED + 1)

        for lam in [0.2, 0.5, 0.8]:
            B    = lam * CP1 + (1 - lam) * CP2
            dom  = stochastic_dominance_check(CP1, B)
            viol = violation_metric(CP1, B)
            print(
                f'  n=2 lambda={lam}: dom={dom["dominates"]}, '
                f'viol={viol:.4f}, strict={dom["is_strict"]}'
            )
            results.append({
                'section':   'A_bilateral_cp',
                'family':    fname,
                'check':     'n2_dominance',
                'lambda':    lam,
                'dominates': dom['dominates'],
                'violation': viol,
                'is_strict': dom['is_strict'],
            })

    # -----------------------------------------------------------------------
    # Section B: Symmetric stable processes
    # -----------------------------------------------------------------------
    print('\n=== Section B: Symmetric stable ===')

    alphas_sym = [0.5, 1.0, 1.5, 1.8]
    scale_sym  = 1.0

    for alpha in alphas_sym:
        print(f'\n--- SymStable(alpha={alpha}) ---')

        # Symmetric stable has nu on both sides — h check not directly applicable
        # but we can check the positive tail h(x) = c*x^alpha (same as unilateral)
        h_pos_stab = lambda x, a=alpha: (x ** a) / 2.0  # approximate half-mass
        sub  = check_subadditivity(h_pos_stab, a_grid, b_grid)
        conc = check_concavity(h_pos_stab, a_grid, b_grid)
        print(f'  h_pos subadditive={sub["subadditive"]}, concave={conc["concave"]}')

        S1 = sample_symmetric_stable(alpha, scale_sym, N_SAMPLES, t=T, seed=SEED)
        S2 = sample_symmetric_stable(alpha, scale_sym, N_SAMPLES, t=T, seed=SEED + 1)

        for lam in [0.2, 0.5, 0.8]:
            B    = lam * S1 + (1 - lam) * S2
            dom  = stochastic_dominance_check(S1, B)
            viol = violation_metric(S1, B)
            print(
                f'  alpha={alpha}, lambda={lam}: '
                f'dom={dom["dominates"]}, viol={viol:.4f}'
            )
            results.append({
                'section':   'B_sym_stable',
                'alpha':     alpha,
                'check':     'n2_dominance',
                'lambda':    lam,
                'dominates': dom['dominates'],
                'violation': viol,
                'is_strict': dom['is_strict'],
            })

        # n=3 majorization chain
        chain    = majorization_chain_n3()
        S_copies = [
            sample_symmetric_stable(alpha, scale_sym, N_SAMPLES, t=T, seed=SEED + i)
            for i in range(4)
        ]
        for i in range(len(chain) - 1):
            theta_w = chain[i]
            eta_w   = chain[i + 1]
            A_theta = sum(theta_w[j] * S_copies[j] for j in range(3))
            A_eta   = sum(eta_w[j]   * S_copies[j] for j in range(3))
            dom     = stochastic_dominance_check(A_theta, A_eta)
            print(
                f'  RevDiv chain[{i}]->[{i+1}]: '
                f'dom={dom["dominates"]}, viol={dom["max_violation"]:.4f}'
            )
            results.append({
                'section':       'B_sym_stable',
                'alpha':         alpha,
                'check':         'n3_chain',
                'step':          f'{i}->{i+1}',
                'dominates':     dom['dominates'],
                'max_violation': dom['max_violation'],
                'is_strict':     dom['is_strict'],
            })

    # -----------------------------------------------------------------------
    # Section C: Variance-Gamma-like (BM + bilateral CP)
    # -----------------------------------------------------------------------
    print('\n=== Section C: Variance-Gamma-like ===')

    vg_configs = [
        {'sigma_bm': 0.5, 'intensity': 1.0, 'jump_samp': bilateral_pareto_sampler(1.5, 1.5, 0.5)},
        {'sigma_bm': 1.0, 'intensity': 2.0, 'jump_samp': bilateral_pareto_sampler(1.5, 1.5, 0.5)},
    ]

    for cfg_i, cfg in enumerate(vg_configs):
        fname = f"VG(sigma={cfg['sigma_bm']},lam={cfg['intensity']})"
        print(f'\n--- {fname} ---')

        VG1 = variance_gamma_sampler(
            cfg['sigma_bm'], cfg['intensity'], cfg['jump_samp'], T, N_SAMPLES, seed=SEED
        )
        VG2 = variance_gamma_sampler(
            cfg['sigma_bm'], cfg['intensity'], cfg['jump_samp'], T, N_SAMPLES, seed=SEED + 1
        )

        for lam in [0.2, 0.5, 0.8]:
            B    = lam * VG1 + (1 - lam) * VG2
            dom  = stochastic_dominance_check(VG1, B)
            viol = violation_metric(VG1, B)
            print(f'  lambda={lam}: dom={dom["dominates"]}, viol={viol:.4f}')
            results.append({
                'section':   'C_variance_gamma',
                'family':    fname,
                'check':     'n2_dominance',
                'lambda':    lam,
                'dominates': dom['dominates'],
                'violation': viol,
                'is_strict': dom['is_strict'],
            })

    # -----------------------------------------------------------------------
    # Plots
    # -----------------------------------------------------------------------

    # 1. CDF comparison: bilateral vs unilateral Pareto CP, lambda=0.5
    bsamp_50 = bilateral_pareto_sampler(1.5, 1.5, p_pos=0.5)

    def pareto_unilateral_sampler(size, rng):
        U = rng.uniform(0.0, 1.0, size=size)
        return 0.5 * (1 - U) ** (-1.0 / 1.5)

    CP_uni1 = simulate_bilateral_cp_terminal(INTENSITY, pareto_unilateral_sampler, T, N_SAMPLES, seed=SEED)
    CP_uni2 = simulate_bilateral_cp_terminal(INTENSITY, pareto_unilateral_sampler, T, N_SAMPLES, seed=SEED + 1)
    CP_bi1  = simulate_bilateral_cp_terminal(INTENSITY, bsamp_50, T, N_SAMPLES, seed=SEED)
    CP_bi2  = simulate_bilateral_cp_terminal(INTENSITY, bsamp_50, T, N_SAMPLES, seed=SEED + 1)
    B_uni   = 0.5 * CP_uni1 + 0.5 * CP_uni2
    B_bi    = 0.5 * CP_bi1  + 0.5 * CP_bi2

    pcts = np.linspace(1, 99, 300)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(np.percentile(CP_uni1, pcts), pcts / 100, label='Single (unilateral)', color='royalblue')
    axes[0].plot(np.percentile(B_uni,   pcts), pcts / 100, label='Diversified', color='tomato', linestyle='--')
    axes[0].set_xscale('log'); axes[0].set_title('Unilateral Pareto(1.5)')
    axes[0].set_xlabel('x'); axes[0].set_ylabel('CDF'); axes[0].legend()
    axes[1].plot(np.percentile(CP_bi1, pcts), pcts / 100, label='Single (bilateral)', color='royalblue')
    axes[1].plot(np.percentile(B_bi,   pcts), pcts / 100, label='Diversified', color='tomato', linestyle='--')
    axes[1].set_title('Bilateral Pareto(1.5, 1.5, p=0.5)')
    axes[1].set_xlabel('x'); axes[1].set_ylabel('CDF'); axes[1].legend()
    plt.suptitle('Unilateral vs Bilateral: CDF comparison (lambda=0.5)')
    plt.tight_layout()
    plt.savefig('/workspace/project/results/exp_03_bilateral_vs_unilateral.png', dpi=100)
    plt.close()

    # 2. Symmetric stable CDF comparison
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    axes = axes.ravel()
    for ax, alpha in zip(axes, alphas_sym):
        S1p = sample_symmetric_stable(alpha, scale_sym, N_SAMPLES, t=T, seed=SEED)
        S2p = sample_symmetric_stable(alpha, scale_sym, N_SAMPLES, t=T, seed=SEED + 1)
        Bsp = 0.5 * S1p + 0.5 * S2p
        pcts2 = np.linspace(0.5, 99.5, 300)
        ax.plot(np.percentile(S1p, pcts2), pcts2 / 100, label='Single', color='royalblue')
        ax.plot(np.percentile(Bsp, pcts2), pcts2 / 100, label='0.5*S1+0.5*S2', color='tomato', linestyle='--')
        ax.set_title(f'SymStable alpha={alpha}'); ax.set_xlabel('x'); ax.set_ylabel('CDF')
        ax.legend(fontsize=7)
    plt.suptitle('Symmetric Stable: CDF comparison (lambda=0.5)')
    plt.tight_layout()
    plt.savefig('/workspace/project/results/exp_03_sym_stable_cdf.png', dpi=100)
    plt.close()

    # 3. Violation heatmap: alpha vs lambda for symmetric stable
    lam_sweep = np.linspace(0.05, 0.95, 20)
    alpha_list = [0.5, 1.0, 1.5, 1.8]
    heat = np.zeros((len(alpha_list), len(lam_sweep)))
    for i, al in enumerate(alpha_list):
        S1h = sample_symmetric_stable(al, scale_sym, 20000, t=T, seed=SEED)
        S2h = sample_symmetric_stable(al, scale_sym, 20000, t=T, seed=SEED + 1)
        for j, lam in enumerate(lam_sweep):
            heat[i, j] = violation_metric(S1h, lam * S1h + (1 - lam) * S2h)
    fig, ax = plt.subplots(figsize=(9, 5))
    im = ax.imshow(heat, aspect='auto', origin='lower',
                   extent=[lam_sweep[0], lam_sweep[-1], 0, len(alpha_list)],
                   cmap='viridis')
    ax.set_yticks(np.arange(len(alpha_list)) + 0.5)
    ax.set_yticklabels([f'alpha={a}' for a in alpha_list])
    ax.set_xlabel('lambda'); ax.set_title('Violation metric: SymStable')
    plt.colorbar(im, ax=ax, label='violation')
    plt.tight_layout()
    plt.savefig('/workspace/project/results/exp_03_sym_stable_heatmap.png', dpi=100)
    plt.close()

    # -----------------------------------------------------------------------
    # Save results
    # -----------------------------------------------------------------------
    df = pd.DataFrame(results)
    df.to_csv('/workspace/project/results/exp_03_results.csv', index=False)
    print('\nExp 03 done. Results saved.')

    return {'experiment': 'exp_03', 'n_results': len(results)}


if __name__ == '__main__':
    run_exp_03()
