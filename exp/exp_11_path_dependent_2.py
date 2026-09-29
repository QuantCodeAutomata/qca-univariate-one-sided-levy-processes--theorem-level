"""
exp_11_path_dependent_2.py
Experiment 11: Stochastic integrals, Ornstein-Uhlenbeck transforms, and
integrated convex functionals for compound Poisson processes.

For each kernel f(s, t) and horizon t in {0.5, 1.0, 2.0}:
    Z_t = sum_{j: T_j <= t} f(T_j, t) * DeltaX_j      (stochastic integral)
  A = Z_t from one CP copy, B = 0.5*Z_t^(1) + 0.5*Z_t^(2) from two iid copies.
  Checks A <=_st B.

Kernels:
  generic: f(s,t) = (t-s)/t
  OU_c:    f(s,t) = exp(-c*(t-s))          for c in {0.5, 1.0, 2.0}
  IOU_c:   f(s,t) = (1-exp(-c*(t-s)))/c    for c in {0.5, 1.0, 2.0}

Integrated convex functionals:
  W_T = integral_0^T (X_s - K)_+ ds        for K in {0.0, 0.5, 1.0}

OU process:
  V_T = x0*exp(-c*T) + integral_0^T exp(-c*(T-s)) dX_s   for c in {0.5, 1.0, 2.0}
"""

import sys
sys.path.insert(0, '/workspace/project')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.dominance import stochastic_dominance_check, violation_metric, empirical_cdf

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

N_PATHS   = 10000
SEED      = 42
LAMBDA_CP = 1.0
T_VALUES  = [0.5, 1.0, 2.0]
K_VALUES  = [0.0, 0.5, 1.0]
OU_C_VALS = [0.5, 1.0, 2.0]
X0_OU     = 1.0   # initial level for OU process


# ---------------------------------------------------------------------------
# Path simulation
# ---------------------------------------------------------------------------

def simulate_path(rng, intensity, T):
    """CP path with Pareto(0.5) jumps: jump times in [0,T] and sizes >= 1."""
    n_jumps = rng.poisson(intensity * T)
    if n_jumps == 0:
        return np.array([]), np.array([])
    times = np.sort(rng.uniform(0, T, n_jumps))
    sizes = 1.0 + rng.pareto(0.5, n_jumps)
    return times, sizes


# ---------------------------------------------------------------------------
# Kernel definitions
# ---------------------------------------------------------------------------

def make_kernels():
    """Return a dict of {name: f(s, t)} callable pairs."""
    kernels = {}
    kernels['generic'] = lambda s, t: (t - s) / t

    for c in OU_C_VALS:
        _c = c
        kernels[f'OU_{c}']  = lambda s, t, c=_c: np.exp(-c * (t - s))
        kernels[f'IOU_{c}'] = lambda s, t, c=_c: (1.0 - np.exp(-c * (t - s))) / c

    return kernels


# ---------------------------------------------------------------------------
# Functional computations
# ---------------------------------------------------------------------------

def stoch_integral(times, sizes, kernel, t):
    """Z_t = sum_{T_j <= t} f(T_j, t) * DeltaX_j."""
    if len(times) == 0:
        return 0.0
    return float(np.sum(kernel(times, t) * sizes))


def integrated_convex(times, sizes, T, K):
    """
    W_T = integral_0^T (X_s - K)_+ ds.
    X_s is piecewise constant (positive-jump CP process, no drift).
    On each interval [t_j, t_{j+1}), X_s = cumulative sum up to jump j.
    """
    if len(times) == 0:
        # X_s = 0 throughout
        return float(max(-K, 0.0) * T)

    event_times  = np.concatenate([[0.0], times, [T]])
    interval_len = np.diff(event_times)
    cum_sizes    = np.concatenate([[0.0], np.cumsum(sizes)])  # X on each interval
    contributions = np.maximum(cum_sizes - K, 0.0) * interval_len
    return float(np.sum(contributions))


def ou_transform(times, sizes, c, T, x0=X0_OU):
    """
    V_T = x0*exp(-c*T) + integral_0^T exp(-c*(T-s)) dX_s
        = x0*exp(-c*T) + sum_{T_j<=T} exp(-c*(T-T_j)) * DeltaX_j
    """
    result = x0 * np.exp(-c * T)
    if len(times) > 0:
        result += float(np.sum(np.exp(-c * (T - times)) * sizes))
    return result


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_exp_11():
    rng     = np.random.default_rng(SEED)
    results = []
    kernels = make_kernels()

    # -----------------------------------------------------------------------
    # Part 1: Stochastic integrals with kernel transforms
    # -----------------------------------------------------------------------
    print('=== Part 1: Kernel stochastic integrals ===')

    kernel_cdf_data = {}  # for plotting

    for kernel_name, kernel_func in kernels.items():
        for T in T_VALUES:
            Z_A = np.zeros(N_PATHS)
            Z_B = np.zeros(N_PATHS)

            for i in range(N_PATHS):
                t1, s1 = simulate_path(rng, LAMBDA_CP, T)
                t2, s2 = simulate_path(rng, LAMBDA_CP, T)

                Z1 = stoch_integral(t1, s1, kernel_func, T)
                Z2 = stoch_integral(t2, s2, kernel_func, T)

                Z_A[i] = Z1
                Z_B[i] = 0.5 * Z1 + 0.5 * Z2

            dom  = stochastic_dominance_check(Z_A, Z_B)
            viol = violation_metric(Z_A, Z_B)

            print(f'  kernel={kernel_name}, T={T}: A<=_st B={dom["dominates"]}, '
                  f'violation={viol:.4f}, strict={dom["is_strict"]}')

            results.append({
                'part':       'kernel_integral',
                'kernel':     kernel_name,
                'T':          T,
                'A_mean':     float(np.mean(Z_A)),
                'B_mean':     float(np.mean(Z_B)),
                'dominates':  dom['dominates'],
                'violation':  viol,
                'is_strict':  dom['is_strict'],
                'min_gap':    dom['min_gap'],
            })

            # Save CDF data for T=1.0 for plotting
            if T == 1.0 and kernel_name in ('generic', 'OU_1.0', 'IOU_1.0'):
                kernel_cdf_data[kernel_name] = (Z_A.copy(), Z_B.copy())

    # -----------------------------------------------------------------------
    # Part 2: Integrated convex functionals
    # -----------------------------------------------------------------------
    print('\n=== Part 2: Integrated convex functionals ===')

    for K in K_VALUES:
        for T in T_VALUES:
            W_A = np.zeros(N_PATHS)
            W_B = np.zeros(N_PATHS)

            for i in range(N_PATHS):
                t1, s1 = simulate_path(rng, LAMBDA_CP, T)
                t2, s2 = simulate_path(rng, LAMBDA_CP, T)

                w1 = integrated_convex(t1, s1, T, K)
                w2 = integrated_convex(t2, s2, T, K)

                W_A[i] = w1
                W_B[i] = 0.5 * w1 + 0.5 * w2

            dom  = stochastic_dominance_check(W_A, W_B)
            viol = violation_metric(W_A, W_B)

            print(f'  IntConvex K={K}, T={T}: A<=_st B={dom["dominates"]}, '
                  f'violation={viol:.4f}')

            results.append({
                'part':      'integrated_convex',
                'K':         K,
                'T':         T,
                'A_mean':    float(np.mean(W_A)),
                'B_mean':    float(np.mean(W_B)),
                'dominates': dom['dominates'],
                'violation': viol,
                'is_strict': dom['is_strict'],
            })

    # -----------------------------------------------------------------------
    # Part 3: OU process transform
    # -----------------------------------------------------------------------
    print('\n=== Part 3: OU process transform ===')

    for c in OU_C_VALS:
        for T in T_VALUES:
            V_A = np.zeros(N_PATHS)
            V_B = np.zeros(N_PATHS)

            for i in range(N_PATHS):
                t1, s1 = simulate_path(rng, LAMBDA_CP, T)
                t2, s2 = simulate_path(rng, LAMBDA_CP, T)

                v1 = ou_transform(t1, s1, c, T, X0_OU)
                v2 = ou_transform(t2, s2, c, T, X0_OU)

                V_A[i] = v1
                V_B[i] = 0.5 * v1 + 0.5 * v2

            dom  = stochastic_dominance_check(V_A, V_B)
            viol = violation_metric(V_A, V_B)

            print(f'  OU c={c}, T={T}: A<=_st B={dom["dominates"]}, '
                  f'violation={viol:.4f}')

            results.append({
                'part':      'ou_transform',
                'c':         c,
                'T':         T,
                'x0':        X0_OU,
                'A_mean':    float(np.mean(V_A)),
                'B_mean':    float(np.mean(V_B)),
                'dominates': dom['dominates'],
                'violation': viol,
                'is_strict': dom['is_strict'],
            })

    # -----------------------------------------------------------------------
    # Plot: CDF comparison for selected kernels at T=1.0
    # -----------------------------------------------------------------------
    plot_kernels = [k for k in ('generic', 'OU_1.0', 'IOU_1.0')
                    if k in kernel_cdf_data]
    n_plots = len(plot_kernels)
    fig, axes = plt.subplots(1, n_plots, figsize=(5 * n_plots, 5))
    if n_plots == 1:
        axes = [axes]

    for ax, kname in zip(axes, plot_kernels):
        Z_A, Z_B = kernel_cdf_data[kname]
        xA, FA = empirical_cdf(Z_A)
        xB, FB = empirical_cdf(Z_B)
        ax.plot(xA, FA, color='royalblue',  label='A: single copy',  lw=1.5)
        ax.plot(xB, FB, color='tomato',     label='B: 0.5Z1+0.5Z2', lw=1.5,
                linestyle='--')
        clip_val = np.percentile(Z_A, 97)
        ax.set_xlim(0, max(clip_val, 0.1))
        ax.set_xlabel('Stochastic integral value')
        ax.set_ylabel('CDF')
        ax.set_title(f'Kernel: {kname}  (T=1.0)')
        ax.legend(fontsize=8)

    plt.suptitle('Exp 11: Kernel stochastic integrals — Pareto(0.5) CP', fontsize=11)
    plt.tight_layout()
    plt.savefig('/workspace/project/results/exp_11_kernel_transforms.png', dpi=100)
    plt.close()

    # -----------------------------------------------------------------------
    # Save CSV
    # -----------------------------------------------------------------------
    df = pd.DataFrame(results)
    df.to_csv('/workspace/project/results/exp_11_results.csv', index=False)
    print('\nExp 11 done. Results saved.')

    summary = {
        'experiment': 'exp_11',
        'n_paths':    N_PATHS,
        'kernels':    list(kernels.keys()),
        'n_results':  len(results),
    }
    return summary


if __name__ == '__main__':
    run_exp_11()
