"""
exp_10_path_dependent_1.py
Experiment 10: Path-dependent extensions — running maxima, ruin, and storage
functionals for compound Poisson processes with Pareto(0.5) jumps.

For each horizon T in {0.5, 1.0, 2.0}:
  - Simulate N_PATHS pairs of iid CP paths.
  - Compute running max, ruin indicator, and storage content for:
      A : single undiversified copy (copy 1)
      B : equally-weighted diversified portfolio (0.5*X1 + 0.5*X2)
  - Check whether A <=_st B for running maxima.
  - Report ruin probabilities and mean storage content.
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

N_PATHS   = 20000
SEED      = 42
LAMBDA_CP = 1.0
C_SERVICE = 0.5
T_VALUES  = [0.5, 1.0, 2.0]
U_VALUES  = [0.5, 1.0, 2.0]
W1, W2    = 0.5, 0.5  # equal portfolio weights


# ---------------------------------------------------------------------------
# Local path functions
# ---------------------------------------------------------------------------

def simulate_path(rng, intensity, T):
    """Simulate one CP path: Poisson arrivals, Pareto(0.5) jumps."""
    n_jumps = rng.poisson(intensity * T)
    if n_jumps == 0:
        return np.array([]), np.array([])
    times = np.sort(rng.uniform(0, T, n_jumps))
    sizes = 1.0 + rng.pareto(0.5, n_jumps)   # Pareto-II shifted: values >= 1
    return times, sizes


def running_max_path(times, sizes, T):
    """
    Running maximum of a positive-jump CP process on [0, T].
    Since jumps are positive and there is no drift, the process is non-decreasing,
    so its supremum equals the terminal value = sum of all jumps.
    """
    if len(times) == 0:
        return 0.0
    return float(np.sum(sizes))


def ruin_indicator(times, sizes, T, u, c_service):
    """
    Cramér-Lundberg ruin indicator: 1 if u + c_service*s - X_s < 0 for some s in [0,T].
    Checked just after each jump arrival.
    """
    if len(times) == 0:
        return 0
    cum = np.cumsum(sizes)
    reserve = u + c_service * times - cum
    return int(np.any(reserve < 0))


def storage_content(times, sizes, T, c_service):
    """
    M/G/1-type storage content at time T:
        Q_T = sup_{0<=s<=T} (X_T - X_s - c_service*(T-s))
    """
    if len(times) == 0:
        return 0.0
    X_T = np.sum(sizes)
    cum  = np.cumsum(sizes)
    X_s  = np.concatenate([[0.0], cum[:-1]])   # X just before each jump
    vals = X_T - X_s - c_service * (T - times)
    return float(max(0.0, np.max(np.maximum(vals, 0.0))))


# ---------------------------------------------------------------------------
# Diversified-portfolio functionals
# ---------------------------------------------------------------------------

def _eval_cp_at_times(times, sizes, query_times):
    """
    Evaluate a CP path at an array of query times using searchsorted (vectorised).
    Returns X_{query_times[i]} = cumulative sum of jumps up to time query_times[i].
    """
    if len(times) == 0:
        return np.zeros(len(query_times))
    cum = np.concatenate([[0.0], np.cumsum(sizes)])
    idx = np.searchsorted(times, query_times, side='right')
    return cum[idx]


def weighted_running_max(times1, sizes1, times2, sizes2, w1, w2, T):
    """
    sup_{0<=s<=T} (w1*X1_s + w2*X2_s).
    Evaluates at all jump epochs from both paths and at T.
    """
    all_times = np.unique(np.concatenate([times1, times2, [T]]))
    X1_at = _eval_cp_at_times(times1, sizes1, all_times)
    X2_at = _eval_cp_at_times(times2, sizes2, all_times)
    return float(np.max(w1 * X1_at + w2 * X2_at))


def weighted_ruin_indicator(times1, sizes1, times2, sizes2, w1, w2, T, u, c_service):
    """
    Ruin indicator for the diversified portfolio W_s = w1*X1_s + w2*X2_s:
        ruin if u + c_service*s - W_s < 0 for some s in [0,T].
    Checked at all jump epochs.
    """
    check_times = np.unique(np.concatenate([times1, times2]))
    if len(check_times) == 0:
        return 0
    W_at = (w1 * _eval_cp_at_times(times1, sizes1, check_times)
            + w2 * _eval_cp_at_times(times2, sizes2, check_times))
    reserve = u + c_service * check_times - W_at
    return int(np.any(reserve < 0))


def weighted_storage_content(times1, sizes1, times2, sizes2, w1, w2, T, c_service):
    """
    Storage content at time T for W_s = w1*X1_s + w2*X2_s:
        Q_T = sup_{0<=s<=T} (W_T - W_s - c_service*(T-s))
    """
    all_times = np.unique(np.concatenate([times1, times2, [0.0]]))
    W_at = (w1 * _eval_cp_at_times(times1, sizes1, all_times)
            + w2 * _eval_cp_at_times(times2, sizes2, all_times))
    W_T  = w1 * np.sum(sizes1) + w2 * np.sum(sizes2)
    vals = W_T - W_at - c_service * (T - all_times)
    return float(max(0.0, np.max(np.maximum(vals, 0.0))))


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_exp_10():
    rng     = np.random.default_rng(SEED)
    results = []

    # Storage for plotting (T=1.0)
    plot_data = {}

    for T in T_VALUES:
        print(f'\n=== T = {T} ===')

        run_max_A  = np.zeros(N_PATHS)
        run_max_B  = np.zeros(N_PATHS)
        ruin_A     = {u: np.zeros(N_PATHS, dtype=int) for u in U_VALUES}
        ruin_B     = {u: np.zeros(N_PATHS, dtype=int) for u in U_VALUES}
        storage_A  = np.zeros(N_PATHS)
        storage_B  = np.zeros(N_PATHS)

        for i in range(N_PATHS):
            t1, s1 = simulate_path(rng, LAMBDA_CP, T)
            t2, s2 = simulate_path(rng, LAMBDA_CP, T)

            run_max_A[i] = running_max_path(t1, s1, T)
            run_max_B[i] = weighted_running_max(t1, s1, t2, s2, W1, W2, T)

            for u in U_VALUES:
                ruin_A[u][i] = ruin_indicator(t1, s1, T, u, C_SERVICE)
                ruin_B[u][i] = weighted_ruin_indicator(t1, s1, t2, s2, W1, W2, T,
                                                       u, C_SERVICE)

            storage_A[i] = storage_content(t1, s1, T, C_SERVICE)
            storage_B[i] = weighted_storage_content(t1, s1, t2, s2, W1, W2, T, C_SERVICE)

        # --- Stochastic dominance: A <=_st B for running maxima ---
        dom  = stochastic_dominance_check(run_max_A, run_max_B)
        viol = violation_metric(run_max_A, run_max_B)
        print(f'  Running max: A<=_st B = {dom["dominates"]}, '
              f'max_violation={dom["max_violation"]:.4f}, viol_metric={viol:.4f}')
        results.append({
            'T':            T,
            'functional':   'running_max',
            'A_mean':       float(np.mean(run_max_A)),
            'B_mean':       float(np.mean(run_max_B)),
            'A_le_B':       dom['dominates'],
            'max_violation':dom['max_violation'],
            'viol_metric':  viol,
            'is_strict':    dom['is_strict'],
        })

        # --- Ruin probabilities ---
        for u in U_VALUES:
            pA = float(np.mean(ruin_A[u]))
            pB = float(np.mean(ruin_B[u]))
            print(f'  Ruin u={u}: P(ruin_A)={pA:.4f}, P(ruin_B)={pB:.4f}')
            results.append({
                'T':          T,
                'functional': 'ruin',
                'u':          u,
                'ruin_prob_A':pA,
                'ruin_prob_B':pB,
                'diff_A_minus_B': pA - pB,
            })

        # --- Storage content ---
        print(f'  Storage: mean_A={np.mean(storage_A):.4f}, mean_B={np.mean(storage_B):.4f}')
        dom_st  = stochastic_dominance_check(storage_A, storage_B)
        results.append({
            'T':            T,
            'functional':   'storage',
            'A_mean':       float(np.mean(storage_A)),
            'B_mean':       float(np.mean(storage_B)),
            'A_le_B':       dom_st['dominates'],
            'max_violation':dom_st['max_violation'],
        })

        if T == 1.0:
            plot_data['run_max_A'] = run_max_A.copy()
            plot_data['run_max_B'] = run_max_B.copy()

    # -----------------------------------------------------------------------
    # Plot: CDFs of running max at T=1.0
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: CDFs on linear scale
    ax = axes[0]
    xA, FA = empirical_cdf(plot_data['run_max_A'])
    xB, FB = empirical_cdf(plot_data['run_max_B'])
    ax.plot(xA, FA, color='royalblue',  label='A: single copy',      lw=1.5)
    ax.plot(xB, FB, color='tomato',     label='B: 0.5X1+0.5X2', lw=1.5,
            linestyle='--')
    ax.set_xlim(0, np.percentile(plot_data['run_max_A'], 97))
    ax.set_xlabel('Running maximum value')
    ax.set_ylabel('CDF')
    ax.set_title('Running max CDF — T=1.0 (linear scale)')
    ax.legend()

    # Right: CDFs on log scale (tail comparison)
    ax = axes[1]
    ax.plot(xA, FA, color='royalblue',  label='A: single copy',      lw=1.5)
    ax.plot(xB, FB, color='tomato',     label='B: 0.5X1+0.5X2', lw=1.5,
            linestyle='--')
    ax.set_xscale('log')
    ax.set_xlabel('Running maximum value (log scale)')
    ax.set_ylabel('CDF')
    ax.set_title('Running max CDF — T=1.0 (log scale)')
    ax.legend()

    plt.suptitle('Exp 10: Path-dependent functionals — Pareto(0.5) CP', fontsize=12)
    plt.tight_layout()
    plt.savefig('/workspace/project/results/exp_10_path_functionals.png', dpi=100)
    plt.close()

    # -----------------------------------------------------------------------
    # Save CSV
    # -----------------------------------------------------------------------
    df = pd.DataFrame(results)
    df.to_csv('/workspace/project/results/exp_10_results.csv', index=False)
    print('\nExp 10 done. Results saved.')

    summary = {
        'experiment': 'exp_10',
        'n_paths':    N_PATHS,
        'T_values':   T_VALUES,
        'n_results':  len(results),
    }
    return summary


if __name__ == '__main__':
    run_exp_10()
