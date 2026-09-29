"""
exp_08_additional_stable.py
Experiment 8: Symmetric 1-stable characterization, heterogeneous indices.

Subcase A: 2D Cauchy (1-stable) via spectral representation
  rho = sum_k rho_k * delta_{xi_k}, X = sum_k rho_k * C_k * xi_k, C_k iid Cauchy(0,1).
  theta^T X ~ Cauchy(0, sum_k rho_k * |theta^T xi_k|).

  A1 (invariant) : masses [0.25,0.25,0.25,0.25] on {+e1,-e1,+e2,-e2}
     scale(theta) = 0.5*(theta[0]+theta[1]) = 0.5  for theta in Delta_2.
  A2 (not invariant): masses [0.3,0.3,0.2,0.2] on {+e1,-e1,+e2,-e2}
     scale(theta) = 0.6*theta[0]+0.4*theta[1]  varies with theta.

Subcase B: Independent heterogeneous alpha-stable components in 3D.
  B1: all alpha_i=0.5, scale_i=1  (homogeneous)
  B2: alpha_i=[0.5,0.8,0.5], scale_i=1 (heterogeneous alpha)
  B3: alpha_i=0.5, scale_i=[1,2,1]  (equal alpha, unequal scale)

Subcase C: Mixed-sign spectral diagnostics (2D, alpha=0.7).
  A^+(theta) = sum_{k: theta^T xi_k>0} rho_k*(theta^T xi_k)^alpha
  A^-(theta) = sum_{k: theta^T xi_k<0} rho_k*|theta^T xi_k|^alpha
"""
import sys; sys.path.insert(0, '/workspace/project')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

from src.stable_samplers import sample_positive_stable
from src.dominance import stochastic_dominance_check, violation_metric
from src.majorization import majorization_chain_n3, convex_weights_sweep


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def cauchy_scale(theta, spectral_atoms):
    """Projected scale: sum_k rho_k * |theta^T xi_k|."""
    theta = np.asarray(theta, dtype=float)
    return sum(rho_k * abs(float(np.dot(theta, xi_k)))
               for rho_k, xi_k in spectral_atoms)


def sample_cauchy_spectral(spectral_atoms, N, rng):
    """
    Sample X = sum_k rho_k * C_k * xi_k,  C_k iid Cauchy(0,1).
    Returns (N, n) array.
    """
    n = len(spectral_atoms[0][1])
    X = np.zeros((N, n))
    for rho_k, xi_k in spectral_atoms:
        C_k = stats.cauchy(scale=1.0).rvs(size=N, random_state=rng)
        X += rho_k * np.outer(C_k, np.asarray(xi_k, dtype=float))
    return X


def spectral_Aplus_Aminus(theta, spectral_atoms, alpha):
    """
    A^+(theta) = sum_{k: theta^T xi_k > 0} rho_k*(theta^T xi_k)^alpha
    A^-(theta) = sum_{k: theta^T xi_k < 0} rho_k*|theta^T xi_k|^alpha
    """
    theta = np.asarray(theta, dtype=float)
    Ap = 0.0; Am = 0.0
    for rho_k, xi_k in spectral_atoms:
        d = float(np.dot(theta, np.asarray(xi_k, dtype=float)))
        if d > 0:
            Ap += rho_k * d ** alpha
        elif d < 0:
            Am += rho_k * (-d) ** alpha
    return Ap, Am


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_exp_08():
    SEED = 42
    N_SAMPLES = 100000
    results = []

    rng = np.random.default_rng(SEED)

    e1 = np.array([1.0, 0.0])
    e2 = np.array([0.0, 1.0])
    e1n = np.array([-1.0, 0.0])
    e2n = np.array([0.0, -1.0])

    # -----------------------------------------------------------------------
    # Subcase A: 2D Cauchy spectral models
    # -----------------------------------------------------------------------
    print('\n=== Subcase A: 2D Cauchy spectral models ===')

    atoms_A1 = [(0.25, e1), (0.25, e1n), (0.25, e2), (0.25, e2n)]
    atoms_A2 = [(0.30, e1), (0.30, e1n), (0.20, e2), (0.20, e2n)]

    lambdas_2d = [0.1, 0.3, 0.5, 0.7, 0.9]
    ref_lam = 0.5

    for model_name, atoms in [('A1_invariant', atoms_A1), ('A2_not_invariant', atoms_A2)]:
        print(f'\n  {model_name}:')

        X = sample_cauchy_spectral(atoms, N_SAMPLES, rng)
        theta_ref = np.array([ref_lam, 1.0 - ref_lam])
        proj_ref  = X @ theta_ref

        for lam in lambdas_2d:
            theta = np.array([lam, 1.0 - lam])
            proj = X @ theta
            sc = cauchy_scale(theta, atoms)
            sc_ref = cauchy_scale(theta_ref, atoms)
            dom  = stochastic_dominance_check(proj, proj_ref)
            viol = violation_metric(proj, proj_ref)
            print(f'    lam={lam}: scale={sc:.4f} (ref={sc_ref:.4f}), '
                  f'equality={dom["is_equality"]}, viol={viol:.4f}')
            results.append({
                'subcase': 'A', 'model': model_name,
                'lambda': lam, 'scale': float(sc), 'scale_ref': float(sc_ref),
                'is_equality': dom['is_equality'], 'violation': float(viol),
            })

    # Analytical scale comparison
    print('\n  Analytical scales (A1 vs A2):')
    for lam in lambdas_2d:
        theta = np.array([lam, 1.0 - lam])
        s1 = cauchy_scale(theta, atoms_A1)
        s2 = cauchy_scale(theta, atoms_A2)
        print(f'    lam={lam}: A1_scale={s1:.4f}, A2_scale={s2:.4f}')
        results.append({
            'subcase': 'A_analytical', 'lambda': lam,
            'A1_scale': float(s1), 'A2_scale': float(s2),
        })

    # -----------------------------------------------------------------------
    # Subcase B: Independent heterogeneous alpha-stable components in 3D
    # -----------------------------------------------------------------------
    print('\n=== Subcase B: Independent heterogeneous alpha-stable in 3D ===')

    chain = majorization_chain_n3()

    model_configs = {
        'B1_homogeneous':    {'alphas': [0.5, 0.5, 0.5], 'scales': [1.0, 1.0, 1.0]},
        'B2_hetero_alpha':   {'alphas': [0.5, 0.8, 0.5], 'scales': [1.0, 1.0, 1.0]},
        'B3_hetero_scale':   {'alphas': [0.5, 0.5, 0.5], 'scales': [1.0, 2.0, 1.0]},
    }

    for model_name, cfg in model_configs.items():
        print(f'\n  {model_name}:')
        alphas = cfg['alphas']
        scales = cfg['scales']

        # Sample 3 independent components
        components = [
            sample_positive_stable(alphas[k], N_SAMPLES, t=1.0, scale=scales[k],
                                   seed=SEED + k * 100)
            for k in range(3)
        ]

        for i in range(len(chain) - 1):
            theta_w = chain[i]
            eta_w   = chain[i + 1]
            A_theta = sum(theta_w[k] * components[k] for k in range(3))
            A_eta   = sum(eta_w[k]   * components[k] for k in range(3))
            dom  = stochastic_dominance_check(A_theta, A_eta)
            viol = violation_metric(A_theta, A_eta)
            print(f'    chain[{i}]->[{i+1}]: dom={dom["dominates"]}, '
                  f'equality={dom["is_equality"]}, viol={viol:.4f}')
            results.append({
                'subcase': 'B', 'model': model_name,
                'chain_step': f'{i}->{i+1}',
                'theta': str(theta_w.tolist()), 'eta': str(eta_w.tolist()),
                'dominates': dom['dominates'],
                'is_equality': dom['is_equality'],
                'violation': float(viol),
            })

        # Quantile comparisons across chain
        for k_pct, pct in [(0.75, 75), (0.9, 90), (0.99, 99)]:
            vals = []
            for theta_w in chain:
                A_theta = sum(theta_w[k] * components[k] for k in range(3))
                vals.append(float(np.percentile(A_theta, pct)))
            print(f'    q{pct} along chain: {np.round(vals, 3)}')
            results.append({
                'subcase': 'B_quantiles', 'model': model_name,
                'percentile': pct, 'quantiles_along_chain': str(np.round(vals, 4)),
            })

    # -----------------------------------------------------------------------
    # Subcase C: Mixed-sign spectral diagnostics (2D, alpha=0.7)
    # -----------------------------------------------------------------------
    print('\n=== Subcase C: Mixed-sign spectral diagnostics ===')

    alpha_C = 0.7
    sqrt2_inv = 1.0 / np.sqrt(2.0)
    xi_C = np.array([1.0, 0.0])
    xi_Cn = np.array([-1.0, 0.0])
    xi_Ce2 = np.array([0.0, 1.0])
    xi_Ce2n = np.array([0.0, -1.0])
    xi_diag = np.array([sqrt2_inv, sqrt2_inv])
    xi_diagn = np.array([-sqrt2_inv, -sqrt2_inv])

    atoms_C = [
        (0.20, xi_C), (0.20, xi_Cn),
        (0.15, xi_Ce2), (0.15, xi_Ce2n),
        (0.15, xi_diag), (0.15, xi_diagn),
    ]

    theta_sweep = convex_weights_sweep(n=2, n_points=21)
    Ap_vals = []; Am_vals = []; lam_vals = []

    for theta in theta_sweep:
        lam = float(theta[0])
        Ap, Am = spectral_Aplus_Aminus(theta, atoms_C, alpha_C)
        Ap_vals.append(Ap); Am_vals.append(Am); lam_vals.append(lam)
        if abs(lam - round(lam, 1)) < 0.01:
            print(f'  theta[0]={lam:.2f}: A+={Ap:.4f}, A-={Am:.4f}')

    results.append({
        'subcase': 'C_spectral',
        'alpha': alpha_C,
        'Ap_range': float(max(Ap_vals) - min(Ap_vals)),
        'Am_range': float(max(Am_vals) - min(Am_vals)),
        'Ap_min': float(min(Ap_vals)), 'Ap_max': float(max(Ap_vals)),
        'Am_min': float(min(Am_vals)), 'Am_max': float(max(Am_vals)),
    })

    # -----------------------------------------------------------------------
    # Plots
    # -----------------------------------------------------------------------

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # Panel 1: Analytical scale for A1 vs A2 as lambda varies
    lam_fine = np.linspace(0.01, 0.99, 100)
    s1_fine = [cauchy_scale([l, 1 - l], atoms_A1) for l in lam_fine]
    s2_fine = [cauchy_scale([l, 1 - l], atoms_A2) for l in lam_fine]
    axes[0, 0].plot(lam_fine, s1_fine, label='A1 (invariant)')
    axes[0, 0].plot(lam_fine, s2_fine, '--', label='A2 (not invariant)')
    axes[0, 0].set_xlabel('lambda (theta[0])')
    axes[0, 0].set_ylabel('Cauchy scale of theta^T X')
    axes[0, 0].set_title('Subcase A: Projected Cauchy scale vs lambda')
    axes[0, 0].legend()

    # Panel 2: Empirical CDF for A1 at different lambda
    X_A1 = sample_cauchy_spectral(atoms_A1, N_SAMPLES, np.random.default_rng(100))
    X_A2 = sample_cauchy_spectral(atoms_A2, N_SAMPLES, np.random.default_rng(101))
    q_grid = np.linspace(5, 95, 100)
    for lam in [0.1, 0.5, 0.9]:
        proj_A1 = X_A1 @ np.array([lam, 1 - lam])
        axes[0, 1].plot(np.percentile(proj_A1, q_grid), q_grid / 100,
                        label=f'A1 lam={lam}')
    axes[0, 1].set_xlabel('x'); axes[0, 1].set_ylabel('CDF')
    axes[0, 1].set_title('A1 (invariant): CDFs for different lambda')
    axes[0, 1].legend(fontsize=8)

    # Panel 3: A2 CDFs (should differ)
    for lam in [0.1, 0.5, 0.9]:
        proj_A2 = X_A2 @ np.array([lam, 1 - lam])
        axes[1, 0].plot(np.percentile(proj_A2, q_grid), q_grid / 100,
                        label=f'A2 lam={lam}')
    axes[1, 0].set_xlabel('x'); axes[1, 0].set_ylabel('CDF')
    axes[1, 0].set_title('A2 (not invariant): CDFs for different lambda')
    axes[1, 0].legend(fontsize=8)

    # Panel 4: Subcase C - A+ and A- vs theta[0]
    axes[1, 1].plot(lam_vals, Ap_vals, label='A+(theta)', color='steelblue')
    axes[1, 1].plot(lam_vals, Am_vals, '--', label='A-(theta)', color='tomato')
    axes[1, 1].set_xlabel('theta[0]')
    axes[1, 1].set_ylabel('Spectral mass')
    axes[1, 1].set_title(f'Subcase C (alpha={alpha_C}): A+/A- vs theta[0]')
    axes[1, 1].legend()

    plt.suptitle('Exp 08: Symmetric stable spectral diagnostics')
    plt.tight_layout()
    plt.savefig('/workspace/project/results/exp_08_diagnostics.png', dpi=100)
    plt.close()

    # -----------------------------------------------------------------------
    # Save results
    # -----------------------------------------------------------------------
    df = pd.DataFrame(results)
    df.to_csv('/workspace/project/results/exp_08_results.csv', index=False)
    print('\nExp 08 done.')
    return {'experiment': 'exp_08', 'n_results': len(results)}


if __name__ == '__main__':
    run_exp_08()
