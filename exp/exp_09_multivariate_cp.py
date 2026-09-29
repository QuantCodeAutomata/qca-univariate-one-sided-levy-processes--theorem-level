"""
exp_09_multivariate_cp.py
Experiment 9: Multivariate compound Poisson - jump-vector equivalence.

Subcase A: Common-count 3D CP
  All components share one Poisson count N(t); jump vectors Y = (Y1,Y2,Y3) are drawn jointly.
  theta^T X_t = sum_{j=1}^{N(t)} theta^T Y_j   (1D CP with jump law = dist of theta^T Y).

  A1 (positive): Y iid Pareto(0.5) -> majorization ordering holds.
  A2 (negative): Y with Pareto params [0.5,1.0,1.5] -> ordering may fail.

Subcase B: Independent-count 3D CP
  X_i(t) = sum_{j=1}^{N_i(t)} Y_{ij}, N_i independent Poisson(lambda_i * t).
  B1: homogeneous (alpha=0.5, lambda=1 all components)
  B2: heterogeneous intensity [1,2,3]
  B3: heterogeneous alpha [0.5,0.8,1.2]

Validation: E[N(t)]=lambda_CP*t, P(X_i=0)=exp(-lambda_CP*t).
"""
import sys; sys.path.insert(0, '/workspace/project')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.dominance import stochastic_dominance_check, violation_metric
from src.majorization import majorization_chain_n3


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def simulate_projected_cp_common_count(theta, alphas, lam, t, N, rng):
    """
    Common-count CP: N(t) ~ Poisson(lam*t), Y_j=(Y1,...,Yd) with Y_i~1+Pareto(alpha_i).
    Returns theta^T X_t for N paths.
    """
    theta = np.asarray(theta, dtype=float)
    d = len(theta)
    counts = rng.poisson(lam * t, N)
    Xt = np.zeros(N)
    unique = np.unique(counts)
    for c in unique:
        if c == 0:
            continue
        idx = np.where(counts == c)[0]
        n_paths = len(idx)
        # Draw jump vectors: shape (n_paths * c, d)
        jumps = np.column_stack([
            1.0 + rng.pareto(alphas[k], n_paths * c)
            for k in range(d)
        ])  # shape (n_paths*c, d)
        # Projected jumps: (n_paths*c,)
        proj = jumps @ theta
        # Sum per path: (n_paths,)
        Xt[idx] = proj.reshape(n_paths, c).sum(axis=1)
    return Xt


def simulate_projected_cp_independent(thetas, alphas, lambdas, t, N, rng):
    """
    Independent-count CP: X_i(t) = sum_{j=1}^{N_i(t)} Y_ij independently.
    thetas: list of weight vectors (one per comparison)
    alphas: list of Pareto alpha per component
    lambdas: list of Poisson intensities per component
    Returns: list of (N,) arrays, one per theta in thetas.
    """
    d = len(alphas)
    # Simulate each component independently
    components = []
    for k in range(d):
        counts_k = rng.poisson(lambdas[k] * t, N)
        Xt_k = np.zeros(N)
        unique = np.unique(counts_k)
        for c in unique:
            if c == 0:
                continue
            idx = np.where(counts_k == c)[0]
            n_paths = len(idx)
            jumps_k = 1.0 + rng.pareto(alphas[k], n_paths * c)
            Xt_k[idx] = jumps_k.reshape(n_paths, c).sum(axis=1)
        components.append(Xt_k)

    # Compute projected sums for each theta
    return [sum(theta[k] * components[k] for k in range(d)) for theta in thetas]


def sample_jump_vectors(alphas, N_jump, rng):
    """Draw N_jump iid jump vectors Y=(Y1,...,Yd) with Y_i~1+Pareto(alpha_i)."""
    d = len(alphas)
    return np.column_stack([1.0 + rng.pareto(alphas[k], N_jump) for k in range(d)])


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_exp_09():
    SEED = 42
    N_SAMPLES = 100000
    N_JUMP = 200000
    LAMBDA_CP = 1.0
    results = []

    rng = np.random.default_rng(SEED)
    chain = majorization_chain_n3()

    # -----------------------------------------------------------------------
    # Validation: Poisson statistics
    # -----------------------------------------------------------------------
    print('\n=== Validation: Poisson statistics ===')
    for t in [0.5, 1.0, 2.0]:
        counts = rng.poisson(LAMBDA_CP * t, N_SAMPLES)
        emp_mean = float(np.mean(counts))
        expected  = LAMBDA_CP * t
        print(f'  t={t}: E[N(t)]={emp_mean:.4f} (expected {expected:.4f})')
        results.append({
            'section': 'validation', 't': t,
            'emp_mean_N': emp_mean, 'expected_mean_N': expected,
        })

    # -----------------------------------------------------------------------
    # Subcase A: Common-count CP
    # -----------------------------------------------------------------------
    print('\n=== Subcase A: Common-count 3D CP ===')

    model_A_configs = {
        'A1_iid_Pareto05': {'alphas': [0.5, 0.5, 0.5], 'positive': True},
        'A2_hetero_Pareto': {'alphas': [0.5, 1.0, 1.5], 'positive': False},
    }

    for model_name, cfg in model_A_configs.items():
        alphas = cfg['alphas']
        print(f'\n  {model_name} (alphas={alphas}):')

        # Jump-level comparison
        Y_large = sample_jump_vectors(alphas, N_JUMP, np.random.default_rng(SEED + 1))

        print('  Jump-level ordering:')
        for i in range(len(chain) - 1):
            theta_w = chain[i]
            eta_w   = chain[i + 1]
            proj_t = Y_large @ theta_w
            proj_e = Y_large @ eta_w
            dom  = stochastic_dominance_check(proj_t, proj_e)
            viol = violation_metric(proj_t, proj_e)
            q75_t = float(np.percentile(proj_t, 75))
            q75_e = float(np.percentile(proj_e, 75))
            print(f'    jump: chain[{i}]->[{i+1}]: dom={dom["dominates"]}, '
                  f'viol={viol:.4f}, q75=({q75_t:.3f},{q75_e:.3f})')
            results.append({
                'subcase': 'A', 'model': model_name, 'level': 'jump',
                'chain_step': f'{i}->{i+1}',
                'theta': str(theta_w.tolist()), 'eta': str(eta_w.tolist()),
                'dominates': dom['dominates'], 'is_equality': dom['is_equality'],
                'violation': float(viol), 'q75_theta': q75_t, 'q75_eta': q75_e,
            })

        # Process-level comparison for t in {0.5, 1.0, 2.0}
        for t in [0.5, 1.0, 2.0]:
            # Validate zero-probability
            Xt_0 = simulate_projected_cp_common_count(
                chain[0], alphas, LAMBDA_CP, t, N_SAMPLES, np.random.default_rng(SEED + 2))
            p_zero_emp = float(np.mean(Xt_0 == 0.0))
            p_zero_theory = float(np.exp(-LAMBDA_CP * t))
            print(f'  t={t}: P(X=0)={p_zero_emp:.4f} (theory {p_zero_theory:.4f})')
            results.append({
                'subcase': 'A_validation', 'model': model_name, 't': t,
                'p_zero_emp': p_zero_emp, 'p_zero_theory': p_zero_theory,
            })

            # Dominance comparison along chain
            rng_t = np.random.default_rng(SEED + int(t * 10))
            projected = [
                simulate_projected_cp_common_count(
                    theta_w, alphas, LAMBDA_CP, t, N_SAMPLES,
                    np.random.default_rng(SEED + 100 + int(t * 10) + j))
                for j, theta_w in enumerate(chain)
            ]
            for i in range(len(chain) - 1):
                dom  = stochastic_dominance_check(projected[i], projected[i + 1])
                viol = violation_metric(projected[i], projected[i + 1])
                print(f'    t={t}, chain[{i}]->[{i+1}]: dom={dom["dominates"]}, '
                      f'viol={viol:.4f}')
                results.append({
                    'subcase': 'A', 'model': model_name, 'level': 'process',
                    't': t, 'chain_step': f'{i}->{i+1}',
                    'theta': str(chain[i].tolist()), 'eta': str(chain[i + 1].tolist()),
                    'dominates': dom['dominates'], 'is_equality': dom['is_equality'],
                    'violation': float(viol),
                })

    # -----------------------------------------------------------------------
    # Subcase B: Independent-count CP
    # -----------------------------------------------------------------------
    print('\n=== Subcase B: Independent-count 3D CP ===')

    model_B_configs = {
        'B1_homogeneous':    {'alphas': [0.5, 0.5, 0.5], 'lambdas': [1.0, 1.0, 1.0]},
        'B2_hetero_lambda':  {'alphas': [0.5, 0.5, 0.5], 'lambdas': [1.0, 2.0, 3.0]},
        'B3_hetero_alpha':   {'alphas': [0.5, 0.8, 1.2], 'lambdas': [1.0, 1.0, 1.0]},
    }

    t_B = 1.0
    for model_name, cfg in model_B_configs.items():
        alphas   = cfg['alphas']
        lambdas  = cfg['lambdas']
        print(f'\n  {model_name} (alphas={alphas}, lambdas={lambdas}):')

        projected_B = simulate_projected_cp_independent(
            chain, alphas, lambdas, t_B, N_SAMPLES, np.random.default_rng(SEED + 200))

        for i in range(len(chain) - 1):
            dom  = stochastic_dominance_check(projected_B[i], projected_B[i + 1])
            viol = violation_metric(projected_B[i], projected_B[i + 1])
            print(f'    chain[{i}]->[{i+1}]: dom={dom["dominates"]}, '
                  f'equality={dom["is_equality"]}, viol={viol:.4f}')
            results.append({
                'subcase': 'B', 'model': model_name, 't': t_B,
                'chain_step': f'{i}->{i+1}',
                'theta': str(chain[i].tolist()), 'eta': str(chain[i + 1].tolist()),
                'dominates': dom['dominates'], 'is_equality': dom['is_equality'],
                'violation': float(viol),
            })

        # Quantile table along chain
        for pct in [50, 75, 90, 99]:
            qvals = [float(np.percentile(p, pct)) for p in projected_B]
            print(f'    q{pct}: {np.round(qvals, 3)}')
            results.append({
                'subcase': 'B_quantiles', 'model': model_name,
                'percentile': pct, 'quantiles': str(np.round(qvals, 4)),
            })

        # Verify zero-probability for each component
        for k in range(3):
            p_zero_theory = float(np.exp(-lambdas[k] * t_B))
            # Sample one component
            counts_k = np.random.default_rng(SEED + 300 + k).poisson(
                lambdas[k] * t_B, N_SAMPLES)
            p_zero_emp = float(np.mean(counts_k == 0))
            print(f'    comp {k}: P(N_k=0)={p_zero_emp:.4f} (theory {p_zero_theory:.4f})')
            results.append({
                'subcase': 'B_validation', 'model': model_name,
                'component': k, 'lambda_k': lambdas[k], 't': t_B,
                'p_zero_emp': p_zero_emp, 'p_zero_theory': p_zero_theory,
            })

    # -----------------------------------------------------------------------
    # Plots
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # Panel 1: Jump-level CDFs for A1 - chain comparison
    Y_plot = sample_jump_vectors([0.5, 0.5, 0.5], 200000, np.random.default_rng(400))
    chain_labels = ['(1/3,1/3,1/3)', '(1/4,1/4,1/2)', '(0,1/2,1/2)', '(0,0,1)']
    palette = plt.cm.viridis(np.linspace(0.1, 0.9, len(chain)))
    pcts = np.linspace(1, 99, 200)
    for j, (theta_w, lbl, col) in enumerate(zip(chain, chain_labels, palette)):
        proj = Y_plot @ theta_w
        axes[0, 0].plot(np.percentile(proj, pcts), pcts / 100,
                        label=lbl, color=col)
    axes[0, 0].set_xlabel('x'); axes[0, 0].set_ylabel('CDF')
    axes[0, 0].set_title('A1: Jump-level CDFs along majorization chain')
    axes[0, 0].legend(fontsize=7)

    # Panel 2: Process-level CDFs for A1 at t=1.0
    t_plot = 1.0
    process_cdfs = [
        simulate_projected_cp_common_count(
            theta_w, [0.5, 0.5, 0.5], LAMBDA_CP, t_plot, N_SAMPLES,
            np.random.default_rng(500 + j))
        for j, theta_w in enumerate(chain)
    ]
    for j, (arr, lbl, col) in enumerate(zip(process_cdfs, chain_labels, palette)):
        axes[0, 1].plot(np.percentile(arr, pcts), pcts / 100,
                        label=lbl, color=col)
    axes[0, 1].set_xlabel('x'); axes[0, 1].set_ylabel('CDF')
    axes[0, 1].set_title(f'A1: Process-level CDFs (t={t_plot})')
    axes[0, 1].legend(fontsize=7)

    # Panel 3: Violation metric vs chain step for A1 vs A2
    for model_nm, alph_list, color in [
        ('A1_iid', [0.5, 0.5, 0.5], 'steelblue'),
        ('A2_hetero', [0.5, 1.0, 1.5], 'tomato'),
    ]:
        Y_v = sample_jump_vectors(alph_list, 100000, np.random.default_rng(600))
        viols = [
            violation_metric(Y_v @ chain[i], Y_v @ chain[i + 1])
            for i in range(len(chain) - 1)
        ]
        axes[1, 0].bar(
            np.arange(len(viols)) + (0.2 if model_nm == 'A2_hetero' else 0.0),
            viols, 0.35, label=model_nm, color=color, alpha=0.8)
    axes[1, 0].set_xlabel('Chain step i -> i+1')
    axes[1, 0].set_ylabel('Violation metric')
    axes[1, 0].set_title('Jump-level violation: A1 vs A2')
    axes[1, 0].set_xticks(range(len(chain) - 1))
    axes[1, 0].set_xticklabels([f'{i}->{i+1}' for i in range(len(chain) - 1)])
    axes[1, 0].legend()

    # Panel 4: B-model violation metrics
    x_pos = np.arange(len(chain) - 1)
    width = 0.25
    for b_idx, (model_nm, cfg, col) in enumerate([
        ('B1_hom',   {'alphas': [0.5, 0.5, 0.5], 'lambdas': [1.0, 1.0, 1.0]}, 'steelblue'),
        ('B2_lam',   {'alphas': [0.5, 0.5, 0.5], 'lambdas': [1.0, 2.0, 3.0]}, 'tomato'),
        ('B3_alpha', {'alphas': [0.5, 0.8, 1.2], 'lambdas': [1.0, 1.0, 1.0]}, 'seagreen'),
    ]):
        proj_b = simulate_projected_cp_independent(
            chain, cfg['alphas'], cfg['lambdas'], 1.0, 50000,
            np.random.default_rng(700 + b_idx))
        viols_b = [
            violation_metric(proj_b[i], proj_b[i + 1])
            for i in range(len(chain) - 1)
        ]
        axes[1, 1].bar(x_pos + b_idx * width, viols_b, width,
                       label=model_nm, color=col, alpha=0.8)
    axes[1, 1].set_xlabel('Chain step')
    axes[1, 1].set_ylabel('Violation metric')
    axes[1, 1].set_title('Independent CP: violation along chain')
    axes[1, 1].set_xticks(x_pos + width)
    axes[1, 1].set_xticklabels([f'{i}->{i+1}' for i in range(len(chain) - 1)])
    axes[1, 1].legend(fontsize=8)

    plt.suptitle('Exp 09: Multivariate Compound Poisson dominance comparison')
    plt.tight_layout()
    plt.savefig('/workspace/project/results/exp_09_dominance_comparison.png', dpi=100)
    plt.close()

    # -----------------------------------------------------------------------
    # Save results
    # -----------------------------------------------------------------------
    df = pd.DataFrame(results)
    df.to_csv('/workspace/project/results/exp_09_results.csv', index=False)
    print('\nExp 09 done.')
    return {'experiment': 'exp_09', 'n_results': len(results)}


if __name__ == '__main__':
    run_exp_09()
