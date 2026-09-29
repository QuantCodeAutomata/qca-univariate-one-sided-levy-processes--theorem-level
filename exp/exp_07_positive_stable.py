"""
exp_07_positive_stable.py
Experiment 7: Multivariate alpha-stable positive orthant - spectral criteria.

A multivariate positive-stable vector X with spectral measure rho has
Laplace exponent H(theta) = sum_k rho_k * (theta^T xi_k)^alpha.

Sampling: X = sum_k rho_k^{1/alpha} * Z_k * xi_k, Z_k iid PositiveStable(alpha).

Spectral measures tested (alpha=0.5, n=3):
  rho_axis   : equal mass 1/3 at e1, e2, e3  -> PERMUTATION INVARIANT
  rho_diag   : mass 1 at xi0 = (1,1,1)/sqrt(3)
  rho_mix_L  : L*rho_axis + (1-L)*rho_diag   for L in {0.25, 0.5, 0.75}
  rho_unequal: masses [0.7, 0.15, 0.15] at e1, e2, e3  -> NOT INVARIANT (control)
"""
import sys; sys.path.insert(0, '/workspace/project')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.stable_samplers import sample_positive_stable
from src.dominance import stochastic_dominance_check, violation_metric
from src.majorization import majorization_chain_n3


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def spectral_laplace_exponent(theta, spectral_atoms, alpha):
    """H(theta) = sum_k rho_k * (theta^T xi_k)^alpha."""
    theta = np.asarray(theta, dtype=float)
    total = 0.0
    for rho_k, xi_k in spectral_atoms:
        dot = float(np.dot(theta, xi_k))
        if dot > 0:
            total += rho_k * dot ** alpha
    return total


def spectral_moments(spectral_atoms, alpha, n=3):
    """m_i = sum_k rho_k * xi_k_i^alpha for i=1,...,n."""
    moments = np.zeros(n)
    for rho_k, xi_k in spectral_atoms:
        xi_k = np.asarray(xi_k, dtype=float)
        for i in range(n):
            if xi_k[i] > 0:
                moments[i] += rho_k * xi_k[i] ** alpha
    return moments


def sample_spectral_stable(alpha, spectral_atoms, N, base_seed=0):
    """
    Sample X in R^n from spectral representation:
      X = sum_k rho_k^{1/alpha} * Z_k * xi_k,  Z_k iid PositiveStable(alpha).

    Returns array of shape (N, n).
    """
    n = len(spectral_atoms[0][1])
    X = np.zeros((N, n))
    for k, (rho_k, xi_k) in enumerate(spectral_atoms):
        Z_k = sample_positive_stable(alpha, N, t=1.0, scale=1.0, seed=base_seed + k)
        X += rho_k ** (1.0 / alpha) * np.outer(Z_k, np.asarray(xi_k, dtype=float))
    return X


# ---------------------------------------------------------------------------
# Spectral measure definitions
# ---------------------------------------------------------------------------

def build_spectral_measures():
    e1 = np.array([1.0, 0.0, 0.0])
    e2 = np.array([0.0, 1.0, 0.0])
    e3 = np.array([0.0, 0.0, 1.0])
    xi0 = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)

    rho_axis = [(1/3, e1), (1/3, e2), (1/3, e3)]
    rho_diag = [(1.0, xi0)]
    rho_unequal = [(0.7, e1), (0.15, e2), (0.15, e3)]

    measures = {
        'rho_axis':    rho_axis,
        'rho_diag':    rho_diag,
        'rho_mix_025': [(0.25/3, e1), (0.25/3, e2), (0.25/3, e3), (0.75, xi0)],
        'rho_mix_05':  [(0.5/3,  e1), (0.5/3,  e2), (0.5/3,  e3), (0.5,  xi0)],
        'rho_mix_075': [(0.75/3, e1), (0.75/3, e2), (0.75/3, e3), (0.25, xi0)],
        'rho_unequal': rho_unequal,
    }
    return measures


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_exp_07():
    SEED = 42
    N_SAMPLES = 100000
    ALPHA = 0.5
    results = []

    measures = build_spectral_measures()
    chain = majorization_chain_n3()

    # -----------------------------------------------------------------------
    # Section A: Spectral moments and H(theta) for each measure
    # -----------------------------------------------------------------------
    print('\n=== Section A: Spectral moments and H(theta) ===')

    theta_grid_3d = [
        np.array([1/3, 1/3, 1/3]),
        np.array([0.5, 0.25, 0.25]),
        np.array([0.6, 0.3,  0.1]),
        np.array([1.0, 0.0,  0.0]),
    ]

    moment_records = {}
    for name, atoms in measures.items():
        m = spectral_moments(atoms, ALPHA, n=3)
        is_permutation_invariant = np.allclose(m, m[0], atol=1e-8)
        H_vals = {str(np.round(th, 4)): spectral_laplace_exponent(th, atoms, ALPHA)
                  for th in theta_grid_3d}
        print(f'  {name}: moments={np.round(m, 4)}, '
              f'perm_inv={is_permutation_invariant}')
        moment_records[name] = m
        results.append({
            'section': 'A_moments',
            'measure': name,
            'm1': float(m[0]), 'm2': float(m[1]), 'm3': float(m[2]),
            'permutation_invariant': is_permutation_invariant,
            'H_uniform': spectral_laplace_exponent([1/3, 1/3, 1/3], atoms, ALPHA),
            'H_concentrated': spectral_laplace_exponent([1.0, 0.0, 0.0], atoms, ALPHA),
        })

    # -----------------------------------------------------------------------
    # Section B: H(theta) invariance under permutation of theta
    # -----------------------------------------------------------------------
    print('\n=== Section B: H(theta) permutation check ===')

    theta_base = np.array([0.6, 0.3, 0.1])
    perms = [
        np.array([0.6, 0.3, 0.1]),
        np.array([0.6, 0.1, 0.3]),
        np.array([0.3, 0.6, 0.1]),
        np.array([0.3, 0.1, 0.6]),
        np.array([0.1, 0.6, 0.3]),
        np.array([0.1, 0.3, 0.6]),
    ]
    for name, atoms in measures.items():
        H_perms = [spectral_laplace_exponent(p, atoms, ALPHA) for p in perms]
        H_range = max(H_perms) - min(H_perms)
        print(f'  {name}: H-range over permutations = {H_range:.6f}')
        results.append({
            'section': 'B_H_permutation',
            'measure': name,
            'H_range_over_perms': float(H_range),
            'H_vals': str(np.round(H_perms, 4)),
        })

    # -----------------------------------------------------------------------
    # Section C: Sample and compare projected distributions
    # -----------------------------------------------------------------------
    print('\n=== Section C: Projected distribution comparisons ===')

    for name, atoms in measures.items():
        print(f'\n  Measure: {name}')
        X = sample_spectral_stable(ALPHA, atoms, N_SAMPLES, base_seed=SEED * 10)

        # Compare along majorization chain
        for i in range(len(chain) - 1):
            theta_w = chain[i]
            eta_w   = chain[i + 1]
            A_theta = X @ theta_w
            A_eta   = X @ eta_w

            # Only valid for positive-projection cases (clip negatives for Pareto-like)
            A_theta = np.clip(A_theta, 0, None)
            A_eta   = np.clip(A_eta,   0, None)

            dom  = stochastic_dominance_check(A_theta, A_eta)
            viol = violation_metric(A_theta, A_eta)
            print(f'    chain[{i}]->[{i+1}]: dom={dom["dominates"]}, '
                  f'equality={dom["is_equality"]}, viol={viol:.4f}')
            results.append({
                'section': 'C_projections',
                'measure': name,
                'chain_step': f'{i}->{i+1}',
                'theta': str(theta_w.tolist()),
                'eta':   str(eta_w.tolist()),
                'dominates':   dom['dominates'],
                'is_equality': dom['is_equality'],
                'violation':   float(viol),
            })

        # Compare component X[:,0] vs uniform portfolio
        theta_uniform = np.array([1/3, 1/3, 1/3])
        theta_conc    = np.array([1.0, 0.0, 0.0])
        A_uniform = X @ theta_uniform
        A_conc    = X @ theta_conc
        A_uniform = np.clip(A_uniform, 0, None)
        A_conc    = np.clip(A_conc,    0, None)

        dom_uc  = stochastic_dominance_check(A_uniform, A_conc)
        viol_uc = violation_metric(A_uniform, A_conc)
        print(f'    uniform vs conc: dom={dom_uc["dominates"]}, viol={viol_uc:.4f}')
        results.append({
            'section': 'C_uniform_vs_conc',
            'measure': name,
            'dominates': dom_uc['dominates'],
            'is_equality': dom_uc['is_equality'],
            'violation': float(viol_uc),
        })

    # -----------------------------------------------------------------------
    # Section D: Reverse majorization check (diversified <=_st concentrated?)
    # -----------------------------------------------------------------------
    print('\n=== Section D: Reverse majorization (concentrated -> diversified) ===')

    for name, atoms in measures.items():
        X = sample_spectral_stable(ALPHA, atoms, N_SAMPLES, base_seed=SEED * 20)
        theta_w = chain[0]   # most uniform: (1/3, 1/3, 1/3)
        eta_w   = chain[-1]  # most concentrated: (0, 0, 1)
        A_theta = np.clip(X @ theta_w, 0, None)
        A_eta   = np.clip(X @ eta_w,   0, None)

        dom_fwd  = stochastic_dominance_check(A_theta, A_eta)
        dom_rev  = stochastic_dominance_check(A_eta,   A_theta)
        viol_fwd = violation_metric(A_theta, A_eta)
        viol_rev = violation_metric(A_eta,   A_theta)
        print(f'  {name}: A_uniform <=st A_conc? {dom_fwd["dominates"]} '
              f'(viol={viol_fwd:.4f}) | reverse: {dom_rev["dominates"]} '
              f'(viol={viol_rev:.4f})')
        results.append({
            'section': 'D_reverse_maj',
            'measure': name,
            'uniform_dom_conc': dom_fwd['dominates'],
            'conc_dom_uniform': dom_rev['dominates'],
            'is_equality': dom_fwd['is_equality'],
            'viol_fwd': float(viol_fwd),
            'viol_rev': float(viol_rev),
        })

    # -----------------------------------------------------------------------
    # Plots
    # -----------------------------------------------------------------------

    # Plot 1: Spectral moments comparison
    measure_names = list(measures.keys())
    fig, ax = plt.subplots(figsize=(10, 5))
    x_pos = np.arange(len(measure_names))
    width = 0.25
    for i, comp in enumerate(['m1', 'm2', 'm3']):
        vals = [
            next(r[comp] for r in results
                 if r.get('section') == 'A_moments' and r.get('measure') == nm)
            for nm in measure_names
        ]
        ax.bar(x_pos + i * width, vals, width, label=f'Component {i+1}')
    ax.set_xticks(x_pos + width)
    ax.set_xticklabels(measure_names, rotation=15, ha='right', fontsize=8)
    ax.set_ylabel(f'Spectral moment (alpha={ALPHA})')
    ax.set_title('Spectral alpha-moments by measure and component')
    ax.legend()
    plt.tight_layout()
    plt.savefig('/workspace/project/results/exp_07_spectral_moments.png', dpi=100)
    plt.close()

    # Plot 2: H(theta) along majorization chain for each measure
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes_flat = axes.ravel()
    theta_vals_plot = np.linspace(0.01, 0.99, 80)

    for idx, (name, atoms) in enumerate(measures.items()):
        ax = axes_flat[idx]
        H_vals_plot = [
            spectral_laplace_exponent([lam, (1 - lam) / 2, (1 - lam) / 2], atoms, ALPHA)
            for lam in theta_vals_plot
        ]
        ax.plot(theta_vals_plot, H_vals_plot)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel('theta[0]  (theta=(lam,(1-lam)/2,(1-lam)/2))')
        ax.set_ylabel('H(theta)')
    plt.suptitle('H(theta) along simplex path: theta[0] from 0 to 1')
    plt.tight_layout()
    plt.savefig('/workspace/project/results/exp_07_H_theta_curves.png', dpi=100)
    plt.close()

    # -----------------------------------------------------------------------
    # Save results
    # -----------------------------------------------------------------------
    df = pd.DataFrame(results)
    df.to_csv('/workspace/project/results/exp_07_results.csv', index=False)
    print('\nExp 07 done.')
    return {'experiment': 'exp_07', 'n_results': len(results)}


if __name__ == '__main__':
    run_exp_07()
