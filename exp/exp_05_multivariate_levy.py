"""
exp_05_multivariate_levy.py
Experiment 5: Multivariate bounded-variation Levy processes -
projection-measure characterization.
"""
import sys; sys.path.insert(0, '/workspace/project')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.dominance import stochastic_dominance_check, violation_metric
from src.majorization import majorization_chain_n3


def run_exp_05():
    SEED = 42; N = 100000; lambda_CP = 1.0; results = []
    rng = np.random.default_rng(SEED)

    # --- Model A (2D): iid Pareto(0.7) components ---
    # Levy measure: nu(dx)=lambda_CP*f_Y(x) where Y=(Y1,Y2) iid Pareto(0.7)
    # Projected tail: T_theta nu((u,inf)) = lambda_CP * P(theta^T Y > u)
    alpha_A = 0.7
    # Large jump sample for projected tail estimation
    Y1_large = (1 + rng.pareto(alpha_A, 500000))
    Y2_large = (1 + rng.pareto(alpha_A, 500000))

    # Projected tail estimates for theta pairs
    theta_pairs_2d = [
        ([0.5, 0.5], [1.0, 0.0]),
        ([0.5, 0.5], [0.3, 0.7]),
        ([0.7, 0.3], [0.3, 0.7]),
    ]
    u_grid = np.array([0.1, 0.5, 1.0, 2.0, 5.0, 10.0])

    print('Model A (2D iid Pareto):')
    for theta, eta in theta_pairs_2d:
        proj_theta = theta[0] * Y1_large + theta[1] * Y2_large
        proj_eta   = eta[0]   * Y1_large + eta[1]   * Y2_large
        tail_theta = np.array([np.mean(proj_theta > u) for u in u_grid])
        tail_eta   = np.array([np.mean(proj_eta   > u) for u in u_grid])
        R_proj = tail_theta - tail_eta
        print(f'  theta={theta}, eta={eta}: R_proj={np.round(R_proj, 4)}')
        results.append({
            'model': 'A_2D_iid_Pareto',
            'theta': str(theta),
            'eta':   str(eta),
            'max_R_proj': float(np.max(R_proj)),
            'min_R_proj': float(np.min(R_proj)),
        })

    # Simulate compound Poisson X_t for t in {0.5, 1.0, 2.0}
    for t in [0.5, 1.0, 2.0]:
        counts  = rng.poisson(lambda_CP * t, N)
        Xt_1 = np.array([
            np.sum(1 + rng.pareto(alpha_A, c)) if c > 0 else 0.0
            for c in counts
        ])
        counts2 = rng.poisson(lambda_CP * t, N)
        Xt_2 = np.array([
            np.sum(1 + rng.pareto(alpha_A, c)) if c > 0 else 0.0
            for c in counts2
        ])
        for theta, eta in [([0.5, 0.5], [1.0, 0.0]), ([0.7, 0.3], [0.3, 0.7])]:
            A_t = theta[0] * Xt_1 + theta[1] * Xt_2
            B_t = eta[0]   * Xt_1 + eta[1]   * Xt_2
            dom  = stochastic_dominance_check(A_t, B_t)
            viol = violation_metric(A_t, B_t)
            results.append({
                'model':     'A_2D_iid_Pareto',
                't':         t,
                'theta':     str(theta),
                'eta':       str(eta),
                'dominates': dom['dominates'],
                'violation': float(viol),
            })
            print(f'  t={t},theta={theta},eta={eta}: dom={dom["dominates"]},viol={viol:.4f}')

    # --- Model C (2D): perfectly correlated Y=(Y,Y) ---
    print('\nModel C (2D correlated):')
    Y_scalar = 1 + rng.pareto(0.5, 500000)
    for theta, eta in [([0.5, 0.5], [1.0, 0.0]), ([0.3, 0.7], [0.7, 0.3])]:
        proj_theta = (theta[0] + theta[1]) * Y_scalar
        proj_eta   = (eta[0]   + eta[1])   * Y_scalar
        diff = np.max(np.abs(proj_theta - proj_eta))
        print(f'  theta={theta},eta={eta}: max|proj_diff|={diff:.6f} (should be 0 since sum=1)')
        results.append({
            'model':          'C_2D_correlated',
            'theta':          str(theta),
            'eta':            str(eta),
            'max_proj_diff':  float(diff),
        })

    # --- Model B (3D): iid Pareto(0.5) ---
    print('\nModel B (3D iid Pareto):')
    alpha_B = 0.5
    chain = majorization_chain_n3()
    for t in [1.0, 2.0]:
        copies = []
        for _ in range(4):
            counts = rng.poisson(lambda_CP * t, N)
            Xt = np.array([
                np.sum(1 + rng.pareto(alpha_B, c)) if c > 0 else 0.0
                for c in counts
            ])
            copies.append(Xt)
        for i in range(len(chain) - 1):
            theta, eta = chain[i], chain[i + 1]
            A_theta = sum(theta[j] * copies[j] for j in range(3))
            A_eta   = sum(eta[j]   * copies[j] for j in range(3))
            dom  = stochastic_dominance_check(A_theta, A_eta)
            viol = violation_metric(A_theta, A_eta)
            print(f'  t={t},chain[{i}]->[{i+1}]: dom={dom["dominates"]},viol={viol:.4f}')
            results.append({
                'model':     'B_3D_iid_Pareto',
                't':         t,
                'theta':     str(theta.tolist()),
                'eta':       str(eta.tolist()),
                'dominates': dom['dominates'],
                'violation': float(viol),
            })

    # Plot projected tails
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    Y1_p = 1 + np.random.default_rng(0).pareto(0.7, 200000)
    Y2_p = 1 + np.random.default_rng(1).pareto(0.7, 200000)
    configs = [
        (axes[0], [0.5, 0.5], [1.0, 0.0], 'theta=(0.5,0.5) vs eta=(1,0)'),
        (axes[1], [0.7, 0.3], [0.3, 0.7], 'theta=(0.7,0.3) vs eta=(0.3,0.7)'),
    ]
    for ax, theta, eta, label in configs:
        u_fine = np.logspace(-1, 2, 100)
        pt = np.array([np.mean(theta[0] * Y1_p + theta[1] * Y2_p > u) for u in u_fine])
        pe = np.array([np.mean(eta[0]   * Y1_p + eta[1]   * Y2_p > u) for u in u_fine])
        ax.loglog(u_fine, pt, label='T_theta nu')
        ax.loglog(u_fine, pe, '--', label='T_eta nu')
        ax.set_title(label)
        ax.legend()
        ax.set_xlabel('u')
        ax.set_ylabel('Tail probability')

    plt.tight_layout()
    plt.savefig('/workspace/project/results/exp_05_projected_tails.png', dpi=100)
    plt.close()

    df = pd.DataFrame(results)
    df.to_csv('/workspace/project/results/exp_05_results.csv', index=False)
    print('Exp 05 done.')
    return {'experiment': 'exp_05', 'n_results': len(results)}


if __name__ == '__main__':
    run_exp_05()
