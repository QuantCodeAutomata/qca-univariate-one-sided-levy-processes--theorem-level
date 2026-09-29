"""
exp_02_compound_poisson.py
Experiment 2: Compound Poisson diversification with heavy-tailed jump families.

Jump families tested:
  - Pareto(tail_index)    — P(Y > y) = y^{-tail_index} for y >= 1
  - Fréchet(alpha)        — P(Y > y) = exp(-y^{-alpha})  (max-stable)
  - InvGamma(shape,scale) — inverse-gamma jump sizes

For each family we:
  1. Verify h_Y(x) = P(Y > 1/x) satisfies subadditivity / concavity.
  2. Simulate portfolio X^theta = sum_i theta_i * CP_i for weight vectors in
     a majorization chain.
  3. Test stochastic dominance along the chain.
  4. Sweep over (lambda) for n=2 and record violation metrics.
  5. Plot CDF comparisons and violation sweeps.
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
from src.compound_poisson import (
    simulate_cp_terminal, h_Y_transform,
    simulate_cp_paths, path_running_max, path_storage_content
)
from src.dominance import stochastic_dominance_check, violation_metric, cdf_gap_sweep
from src.majorization import majorization_chain_n3, is_majorized, convex_weights_sweep


# ---------------------------------------------------------------------------
# Jump samplers
# ---------------------------------------------------------------------------

def pareto_sampler(tail_index, x_min=1.0):
    """Return a jump_sampler compatible with simulate_cp_terminal."""
    def sampler(size, rng):
        # Pareto: P(Y>y) = (x_min/y)^tail_index for y >= x_min
        U = rng.uniform(0.0, 1.0, size=size)
        return x_min * (1.0 - U) ** (-1.0 / tail_index)
    return sampler


def frechet_sampler(alpha):
    """Fréchet(alpha): CDF F(y) = exp(-y^{-alpha}), y>0."""
    def sampler(size, rng):
        U = rng.uniform(0.0, 1.0, size=size)
        return (-np.log(U)) ** (-1.0 / alpha)
    return sampler


def invgamma_sampler(shape, scale=1.0):
    """Inverse-Gamma(shape, scale) jump sizes."""
    def sampler(size, rng):
        # InvGamma(a,b) = b / Gamma(a,1)
        g = rng.gamma(shape, 1.0, size=size)
        return scale / g
    return sampler


# ---------------------------------------------------------------------------
# Survival functions (for h_Y checks)
# ---------------------------------------------------------------------------

def pareto_survival(tail_index, x_min=1.0):
    return lambda y: (x_min / y) ** tail_index if y >= x_min else 1.0


def frechet_survival(alpha):
    return lambda y: 1.0 - np.exp(-y ** (-alpha)) if y > 0 else 1.0


def invgamma_survival(shape, scale=1.0):
    return lambda y: stats.invgamma.sf(y, a=shape, scale=scale)


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_exp_02():
    SEED       = 42
    N_SAMPLES  = 80000
    INTENSITY  = 2.0
    T          = 1.0
    results    = []

    x_grid = np.logspace(-3, 3, 60)
    a_grid = np.logspace(-3, 3, 40)
    b_grid = np.logspace(-3, 3, 40)

    jump_families = {
        'Pareto(1.5)':    (pareto_sampler(1.5),    pareto_survival(1.5)),
        'Pareto(0.8)':    (pareto_sampler(0.8),    pareto_survival(0.8)),
        'Frechet(1.5)':   (frechet_sampler(1.5),   frechet_survival(1.5)),
        'Frechet(0.8)':   (frechet_sampler(0.8),   frechet_survival(0.8)),
        'InvGamma(2,1)':  (invgamma_sampler(2, 1), invgamma_survival(2, 1)),
        'InvGamma(0.5,1)':(invgamma_sampler(0.5,1),invgamma_survival(0.5, 1)),
    }

    for family_name, (sampler, surv_fn) in jump_families.items():
        print(f'\n=== Family: {family_name} ===')

        # -- h_Y structural checks --
        # h_Y must handle array inputs: use h_Y_transform which is vectorized
        _s = surv_fn  # capture for closure safety
        h_Y = lambda x, s=_s: h_Y_transform(s, np.atleast_1d(x))

        sub  = check_subadditivity(h_Y, a_grid, b_grid)
        conc = check_concavity(h_Y,    a_grid, b_grid)
        print(f'  h_Y subadditive={sub["subadditive"]} (max_viol={sub["max_violation"]:.2e})')
        print(f'  h_Y concave    ={conc["concave"]}     (min_res ={conc["min_residual"]:.2e})')

        results.append({
            'family':        family_name,
            'check':         'h_Y_structure',
            'subadditive':   sub['subadditive'],
            'max_violation': sub['max_violation'],
            'concave':       conc['concave'],
            'min_residual':  conc['min_residual'],
        })

        # -- n=2 portfolio: simulate two independent CP streams --
        CP1 = simulate_cp_terminal(INTENSITY, sampler, T, N_SAMPLES, seed=SEED)
        CP2 = simulate_cp_terminal(INTENSITY, sampler, T, N_SAMPLES, seed=SEED + 1)

        lam_grid_coarse = [0.2, 0.5, 0.8]
        for lam in lam_grid_coarse:
            B    = lam * CP1 + (1 - lam) * CP2
            dom  = stochastic_dominance_check(CP1, B)
            viol = violation_metric(CP1, B)
            print(
                f'  n=2 lambda={lam}: dom={dom["dominates"]}, '
                f'viol={viol:.4f}, strict={dom["is_strict"]}'
            )
            results.append({
                'family':    family_name,
                'check':     'n2_dominance',
                'lambda':    lam,
                'dominates': dom['dominates'],
                'violation': viol,
                'is_strict': dom['is_strict'],
            })

        # -- n=3 majorization chain --
        chain = majorization_chain_n3()
        CP_copies = [
            simulate_cp_terminal(INTENSITY, sampler, T, N_SAMPLES, seed=SEED + i)
            for i in range(4)
        ]
        for i in range(len(chain) - 1):
            theta_w = chain[i]
            eta_w   = chain[i + 1]
            A_theta = sum(theta_w[j] * CP_copies[j] for j in range(3))
            A_eta   = sum(eta_w[j]   * CP_copies[j] for j in range(3))
            dom     = stochastic_dominance_check(A_theta, A_eta)
            print(
                f'  RevDiv chain[{i}]->[{i+1}]: '
                f'dom={dom["dominates"]}, viol={dom["max_violation"]:.4f}'
            )
            results.append({
                'family':        family_name,
                'check':         'n3_chain',
                'step':          f'{i}->{i+1}',
                'theta':         str(theta_w),
                'eta':           str(eta_w),
                'dominates':     dom['dominates'],
                'max_violation': dom['max_violation'],
                'is_strict':     dom['is_strict'],
            })

        # -- Running-max and storage content for a few sample paths --
        n_paths  = 500
        paths    = simulate_cp_paths(INTENSITY, sampler, T, n_paths, seed=SEED)
        run_maxs = [path_running_max(jt, js, drift=0.0, T=T) for jt, js in paths]
        storages = [path_storage_content(jt, js, T=T, c_service=INTENSITY * 1.5)
                    for jt, js in paths]
        print(
            f'  Path stats ({n_paths} paths): '
            f'mean_max={np.mean(run_maxs):.3f}, mean_storage={np.mean(storages):.3f}'
        )
        results.append({
            'family':        family_name,
            'check':         'path_functionals',
            'mean_run_max':  float(np.mean(run_maxs)),
            'mean_storage':  float(np.mean(storages)),
        })

    # -----------------------------------------------------------------------
    # Plots
    # -----------------------------------------------------------------------

    # 1. h_Y functions for each family
    x_plot = np.logspace(-2, 2, 200)
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    axes = axes.ravel()
    for ax, (family_name, (_, surv_fn)) in zip(axes, jump_families.items()):
        h_vals = np.array([float(surv_fn(1.0 / x)) for x in x_plot])
        ax.plot(x_plot, h_vals, color='steelblue')
        ax.set_xscale('log')
        ax.set_title(family_name, fontsize=9)
        ax.set_xlabel('x')
        ax.set_ylabel('h_Y(x)')
    plt.suptitle('h_Y(x) = P(Y > 1/x) for each jump family', fontsize=11)
    plt.tight_layout()
    plt.savefig('/workspace/project/results/exp_02_hY_functions.png', dpi=100)
    plt.close()

    # 2. CDF comparison for Pareto(1.5), n=2, lambda=0.5
    sampler_p, _ = jump_families['Pareto(1.5)']
    CP1p = simulate_cp_terminal(INTENSITY, sampler_p, T, N_SAMPLES, seed=SEED)
    CP2p = simulate_cp_terminal(INTENSITY, sampler_p, T, N_SAMPLES, seed=SEED + 1)
    Bpp  = 0.5 * CP1p + 0.5 * CP2p
    pcts = np.linspace(1, 99, 300)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(np.percentile(CP1p, pcts), pcts / 100, label='Single CP', color='royalblue')
    ax.plot(np.percentile(Bpp, pcts),  pcts / 100, label='0.5*CP1+0.5*CP2',
            color='tomato', linestyle='--')
    ax.set_xscale('log')
    ax.set_xlabel('x'); ax.set_ylabel('CDF')
    ax.set_title('Pareto(1.5) CP: single vs diversified (lambda=0.5)')
    ax.legend()
    plt.tight_layout()
    plt.savefig('/workspace/project/results/exp_02_cdf_pareto.png', dpi=100)
    plt.close()

    # 3. Violation sweep over lambda for all families
    lam_sweep = np.linspace(0.05, 0.95, 25)
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    axes = axes.ravel()
    for ax, (family_name, (sampler_f, _)) in zip(axes, jump_families.items()):
        CP1f = simulate_cp_terminal(INTENSITY, sampler_f, T, 30000, seed=SEED)
        CP2f = simulate_cp_terminal(INTENSITY, sampler_f, T, 30000, seed=SEED + 1)
        viols = [violation_metric(CP1f, lam * CP1f + (1 - lam) * CP2f)
                 for lam in lam_sweep]
        ax.plot(lam_sweep, viols, color='steelblue')
        ax.set_title(family_name, fontsize=9)
        ax.set_xlabel('lambda'); ax.set_ylabel('violation')
    plt.suptitle('Violation metric vs lambda for each jump family', fontsize=11)
    plt.tight_layout()
    plt.savefig('/workspace/project/results/exp_02_violation_sweep.png', dpi=100)
    plt.close()

    # -----------------------------------------------------------------------
    # Save results
    # -----------------------------------------------------------------------
    df = pd.DataFrame(results)
    df.to_csv('/workspace/project/results/exp_02_results.csv', index=False)
    print('\nExp 02 done. Results saved.')

    return {'experiment': 'exp_02', 'n_results': len(results), 'families': list(jump_families.keys())}


if __name__ == '__main__':
    run_exp_02()
