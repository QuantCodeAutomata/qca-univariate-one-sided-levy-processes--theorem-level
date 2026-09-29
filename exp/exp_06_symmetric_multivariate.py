"""
exp_06_symmetric_multivariate.py
Experiment 6: Symmetric multivariate Levy - projection invariance.

Models
------
Model A (2D, projection-invariant):
    Y = Z*(1,1), Z ~ Cauchy(0,1).
    theta^T Y = (theta[0]+theta[1])*Z = Z  for all theta in Delta_2  -> INVARIANT.

Model B (2D, NOT invariant):
    Y = (Z1, 2*Z2), Z1,Z2 iid Cauchy(0,1).
    theta^T Y ~ Cauchy(0, theta[0] + 2*theta[1]) = Cauchy(0, 2 - theta[0])  -> VARIES.

Model D (3D, projection-invariant):
    Y = Z*(1,1,1), Z ~ Pareto(0.5).
    theta^T Y = Z  for all theta in Delta_3  -> INVARIANT.

Model E (3D, NOT invariant):
    Y = (Y1, Y2, Y3) iid Pareto(0.5).
    theta^T Y varies with theta.
"""
import sys; sys.path.insert(0, '/workspace/project')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

from src.dominance import stochastic_dominance_check, violation_metric
from src.majorization import majorization_chain_n3


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def empirical_invariance_metric(proj_theta, proj_eta, u_grid):
    """sup_u |P(proj_theta > u) - P(proj_eta > u)| over u_grid."""
    tail_t = np.array([np.mean(proj_theta > u) for u in u_grid])
    tail_e = np.array([np.mean(proj_eta   > u) for u in u_grid])
    return float(np.max(np.abs(tail_t - tail_e)))


def simulate_cp_terminal_1d(jump_sampler, lam, N, rng):
    """Compound Poisson terminal value: X_t = sum_{j=1}^{N(t)} J_j."""
    counts = rng.poisson(lam, N)
    Xt = np.zeros(N)
    unique = np.unique(counts)
    for c in unique:
        if c == 0:
            continue
        idx = np.where(counts == c)[0]
        jumps = jump_sampler(len(idx) * c, rng).reshape(len(idx), c)
        Xt[idx] = jumps.sum(axis=1)
    return Xt


# ---------------------------------------------------------------------------
# Jump samplers
# ---------------------------------------------------------------------------

def cauchy_sampler(size, rng):
    return stats.cauchy(scale=1.0).rvs(size=size, random_state=rng)


def pareto_sampler(alpha):
    def _sampler(size, rng):
        return 1.0 + rng.pareto(alpha, size)
    return _sampler


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_exp_06():
    SEED = 42
    N = 100000
    LAMBDA_CP = 1.0
    T = 1.0
    results = []

    rng = np.random.default_rng(SEED)
    u_grid = np.logspace(-1, 2, 200)

    # -----------------------------------------------------------------------
    # Model A: 2D projection-invariant (Cauchy base)
    # -----------------------------------------------------------------------
    print('\n=== Model A (2D invariant, Cauchy) ===')
    Z_A = stats.cauchy(scale=1.0).rvs(size=500000, random_state=np.random.default_rng(0))

    theta_pairs_2d = [
        ([0.5, 0.5], [1.0, 0.0]),
        ([0.5, 0.5], [0.3, 0.7]),
        ([0.8, 0.2], [0.2, 0.8]),
    ]
    for theta, eta in theta_pairs_2d:
        proj_t = (theta[0] + theta[1]) * Z_A   # = Z_A for theta in simplex
        proj_e = (eta[0]   + eta[1])   * Z_A
        I_metric = empirical_invariance_metric(proj_t, proj_e, u_grid)
        print(f'  theta={theta}, eta={eta}: I(theta,eta)={I_metric:.6f}  (expect ~0)')
        results.append({
            'model': 'A_2D_invariant',
            'theta': str(theta), 'eta': str(eta),
            'I_metric': I_metric, 'expect_invariant': True,
        })

    # CP simulation for Model A
    lam_eff = LAMBDA_CP * T
    for theta, eta in [([0.5, 0.5], [1.0, 0.0]), ([0.7, 0.3], [0.3, 0.7])]:
        Z1 = simulate_cp_terminal_1d(cauchy_sampler, lam_eff, N, np.random.default_rng(1))
        Z2 = simulate_cp_terminal_1d(cauchy_sampler, lam_eff, N, np.random.default_rng(2))
        # Model A: Y = Z*(1,1) -> both components identical up to common Z
        # Simulate: Xt = sum of iid (Z,Z) jumps => Xt_comp1 = Xt_comp2
        A_theta = theta[0] * Z1 + theta[1] * Z1   # same path since Y1=Y2=Z
        A_eta   = eta[0]   * Z1 + eta[1]   * Z1
        dom  = stochastic_dominance_check(A_theta, A_eta)
        viol = violation_metric(A_theta, A_eta)
        print(f'  CP: theta={theta},eta={eta}: equality={dom["is_equality"]},viol={viol:.4f}')
        results.append({
            'model': 'A_2D_invariant_CP', 't': T,
            'theta': str(theta), 'eta': str(eta),
            'is_equality': dom['is_equality'], 'violation': float(viol),
        })

    # -----------------------------------------------------------------------
    # Model B: 2D NOT invariant (heterogeneous Cauchy scales)
    # -----------------------------------------------------------------------
    print('\n=== Model B (2D NOT invariant, Cauchy) ===')
    Z1_B = stats.cauchy(scale=1.0).rvs(size=500000, random_state=np.random.default_rng(10))
    Z2_B = stats.cauchy(scale=2.0).rvs(size=500000, random_state=np.random.default_rng(11))

    for theta, eta in theta_pairs_2d:
        proj_t = theta[0] * Z1_B + theta[1] * Z2_B  # scale = theta[0] + 2*theta[1]
        proj_e = eta[0]   * Z1_B + eta[1]   * Z2_B
        I_metric = empirical_invariance_metric(proj_t, proj_e, u_grid)
        scale_t = theta[0] + 2 * theta[1]
        scale_e = eta[0]   + 2 * eta[1]
        print(f'  theta={theta}(scale={scale_t:.2f}), eta={eta}(scale={scale_e:.2f}): '
              f'I={I_metric:.4f}  (expect >0)')
        results.append({
            'model': 'B_2D_not_invariant',
            'theta': str(theta), 'eta': str(eta),
            'I_metric': I_metric, 'expect_invariant': False,
            'scale_theta': scale_t, 'scale_eta': scale_e,
        })

    # CP simulation for Model B
    for theta, eta in [([0.5, 0.5], [1.0, 0.0]), ([0.7, 0.3], [0.3, 0.7])]:
        Xt1 = simulate_cp_terminal_1d(
            lambda sz, r: stats.cauchy(scale=1.0).rvs(size=sz, random_state=r),
            lam_eff, N, np.random.default_rng(20))
        Xt2 = simulate_cp_terminal_1d(
            lambda sz, r: stats.cauchy(scale=2.0).rvs(size=sz, random_state=r),
            lam_eff, N, np.random.default_rng(21))
        A_theta = theta[0] * Xt1 + theta[1] * Xt2
        A_eta   = eta[0]   * Xt1 + eta[1]   * Xt2
        dom  = stochastic_dominance_check(A_theta, A_eta)
        viol = violation_metric(A_theta, A_eta)
        print(f'  CP: theta={theta},eta={eta}: equality={dom["is_equality"]},viol={viol:.4f}')
        results.append({
            'model': 'B_2D_not_invariant_CP', 't': T,
            'theta': str(theta), 'eta': str(eta),
            'is_equality': dom['is_equality'], 'violation': float(viol),
        })

    # -----------------------------------------------------------------------
    # Model D: 3D projection-invariant (common Pareto jump)
    # -----------------------------------------------------------------------
    print('\n=== Model D (3D invariant, Pareto) ===')
    alpha_D = 0.5
    Z_D = 1 + np.random.default_rng(30).pareto(alpha_D, 500000)

    chain = majorization_chain_n3()
    theta_pairs_3d = [(chain[i], chain[i + 1]) for i in range(len(chain) - 1)]

    for theta, eta in theta_pairs_3d:
        proj_t = np.sum(theta) * Z_D   # = Z_D for theta in simplex
        proj_e = np.sum(eta)   * Z_D
        I_metric = empirical_invariance_metric(proj_t, proj_e, u_grid)
        print(f'  theta={np.round(theta,3)}, eta={np.round(eta,3)}: '
              f'I={I_metric:.6f}  (expect ~0)')
        results.append({
            'model': 'D_3D_invariant',
            'theta': str(theta.tolist()), 'eta': str(eta.tolist()),
            'I_metric': I_metric, 'expect_invariant': True,
        })

    # CP simulation for Model D: each jump is Y=(Z,Z,Z)
    for theta, eta in [(chain[0], chain[1]), (chain[1], chain[3])]:
        Xt_common = simulate_cp_terminal_1d(
            pareto_sampler(alpha_D), lam_eff, N, np.random.default_rng(31))
        A_theta = np.sum(theta) * Xt_common
        A_eta   = np.sum(eta)   * Xt_common
        dom  = stochastic_dominance_check(A_theta, A_eta)
        viol = violation_metric(A_theta, A_eta)
        print(f'  CP: theta={np.round(theta,3)}, eta={np.round(eta,3)}: '
              f'equality={dom["is_equality"]},viol={viol:.4f}')
        results.append({
            'model': 'D_3D_invariant_CP', 't': T,
            'theta': str(theta.tolist()), 'eta': str(eta.tolist()),
            'is_equality': dom['is_equality'], 'violation': float(viol),
        })

    # -----------------------------------------------------------------------
    # Model E: 3D NOT invariant (iid Pareto components)
    # -----------------------------------------------------------------------
    print('\n=== Model E (3D NOT invariant, iid Pareto) ===')
    alpha_E = 0.5
    Y1_E = 1 + np.random.default_rng(40).pareto(alpha_E, 500000)
    Y2_E = 1 + np.random.default_rng(41).pareto(alpha_E, 500000)
    Y3_E = 1 + np.random.default_rng(42).pareto(alpha_E, 500000)

    for theta, eta in theta_pairs_3d:
        proj_t = theta[0] * Y1_E + theta[1] * Y2_E + theta[2] * Y3_E
        proj_e = eta[0]   * Y1_E + eta[1]   * Y2_E + eta[2]   * Y3_E
        I_metric = empirical_invariance_metric(proj_t, proj_e, u_grid)
        print(f'  theta={np.round(theta,3)}, eta={np.round(eta,3)}: '
              f'I={I_metric:.4f}')
        results.append({
            'model': 'E_3D_not_invariant',
            'theta': str(theta.tolist()), 'eta': str(eta.tolist()),
            'I_metric': I_metric, 'expect_invariant': False,
        })

    # CP simulation for Model E
    for theta, eta in [(chain[0], chain[3]), (chain[0], chain[1])]:
        copies = [
            simulate_cp_terminal_1d(pareto_sampler(alpha_E), lam_eff, N,
                                    np.random.default_rng(50 + k))
            for k in range(3)
        ]
        A_theta = sum(theta[k] * copies[k] for k in range(3))
        A_eta   = sum(eta[k]   * copies[k] for k in range(3))
        dom  = stochastic_dominance_check(A_theta, A_eta)
        viol = violation_metric(A_theta, A_eta)
        print(f'  CP: theta={np.round(theta,3)}, eta={np.round(eta,3)}: '
              f'dom={dom["dominates"]},equality={dom["is_equality"]},viol={viol:.4f}')
        results.append({
            'model': 'E_3D_not_invariant_CP', 't': T,
            'theta': str(theta.tolist()), 'eta': str(eta.tolist()),
            'dominates': dom['dominates'],
            'is_equality': dom['is_equality'], 'violation': float(viol),
        })

    # -----------------------------------------------------------------------
    # Heatmap: pairwise I(theta, eta) for 2D Model A vs Model B
    # lambdas in {0.1, 0.3, 0.5, 0.7, 0.9}, theta = (lam, 1-lam)
    # -----------------------------------------------------------------------
    print('\n=== Invariance heatmap ===')
    lambdas = [0.1, 0.3, 0.5, 0.7, 0.9]
    n_lam = len(lambdas)

    Z_A_hm = stats.cauchy(scale=1.0).rvs(size=200000,
                                          random_state=np.random.default_rng(60))
    Z1_B_hm = stats.cauchy(scale=1.0).rvs(size=200000,
                                           random_state=np.random.default_rng(61))
    Z2_B_hm = stats.cauchy(scale=2.0).rvs(size=200000,
                                           random_state=np.random.default_rng(62))

    heatmap_A = np.zeros((n_lam, n_lam))
    heatmap_B = np.zeros((n_lam, n_lam))
    u_hm = np.logspace(-1, 2, 100)

    for i, lam_i in enumerate(lambdas):
        for j, lam_j in enumerate(lambdas):
            # Model A projections (both = Z_A)
            proj_Ai = Z_A_hm      # scale = lam_i + (1-lam_i) = 1
            proj_Aj = Z_A_hm
            heatmap_A[i, j] = empirical_invariance_metric(proj_Ai, proj_Aj, u_hm)

            # Model B projections
            proj_Bi = lam_i * Z1_B_hm + (1 - lam_i) * Z2_B_hm
            proj_Bj = lam_j * Z1_B_hm + (1 - lam_j) * Z2_B_hm
            heatmap_B[i, j] = empirical_invariance_metric(proj_Bi, proj_Bj, u_hm)

    # -----------------------------------------------------------------------
    # Plots
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    lam_labels = [str(l) for l in lambdas]

    im_A = axes[0].imshow(heatmap_A, vmin=0, vmax=max(heatmap_B.max(), 0.01),
                          cmap='viridis', aspect='auto')
    axes[0].set_title('Model A (invariant): I(theta_i, theta_j)')
    axes[0].set_xticks(range(n_lam)); axes[0].set_xticklabels(lam_labels)
    axes[0].set_yticks(range(n_lam)); axes[0].set_yticklabels(lam_labels)
    axes[0].set_xlabel('lambda_j'); axes[0].set_ylabel('lambda_i')
    plt.colorbar(im_A, ax=axes[0])

    im_B = axes[1].imshow(heatmap_B, vmin=0, cmap='viridis', aspect='auto')
    axes[1].set_title('Model B (not invariant): I(theta_i, theta_j)')
    axes[1].set_xticks(range(n_lam)); axes[1].set_xticklabels(lam_labels)
    axes[1].set_yticks(range(n_lam)); axes[1].set_yticklabels(lam_labels)
    axes[1].set_xlabel('lambda_j'); axes[1].set_ylabel('lambda_i')
    plt.colorbar(im_B, ax=axes[1])

    plt.suptitle('Projection invariance heatmap: I(theta_i, theta_j)')
    plt.tight_layout()
    plt.savefig('/workspace/project/results/exp_06_invariance_heatmap.png', dpi=100)
    plt.close()

    # -----------------------------------------------------------------------
    # Save results
    # -----------------------------------------------------------------------
    df = pd.DataFrame(results)
    df.to_csv('/workspace/project/results/exp_06_results.csv', index=False)
    print('Exp 06 done.')
    return {'experiment': 'exp_06', 'n_results': len(results)}


if __name__ == '__main__':
    run_exp_06()
