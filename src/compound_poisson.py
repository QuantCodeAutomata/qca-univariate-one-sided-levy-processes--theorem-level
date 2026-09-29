"""
compound_poisson.py
Simulation and path-functional analysis for compound Poisson processes.

A compound Poisson process X_t = sum_{i=1}^{N_t} J_i where
  N_t ~ Poisson(intensity * t) and J_i are i.i.d. positive jump sizes.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Terminal value simulation
# ---------------------------------------------------------------------------

def simulate_cp_terminal(intensity, jump_sampler, t, n_samples, seed=None):
    """
    Simulate terminal values X_t of a compound Poisson process.

    Uses a chunked approach to avoid materializing all jumps simultaneously.

    Parameters
    ----------
    intensity    : float — Poisson rate (jumps per unit time)
    jump_sampler : callable(size, rng) -> np.ndarray
                   Returns an array of `size` positive jump magnitudes.
    t            : float — time horizon
    n_samples    : int   — number of independent realisations
    seed         : int or None

    Returns
    -------
    np.ndarray, shape (n_samples,)
    """
    rng = np.random.default_rng(seed)
    lam = intensity * t

    N_counts = rng.poisson(lam, size=n_samples)
    totals   = np.zeros(n_samples, dtype=float)

    # Group paths by jump count to avoid a Python loop over n_samples
    unique_counts = np.unique(N_counts)
    for n in unique_counts:
        if n == 0:
            continue
        idx  = np.where(N_counts == n)[0]
        n_paths = len(idx)
        # Draw all jumps for these paths at once
        jumps = jump_sampler(n_paths * n, rng).reshape(n_paths, n)
        totals[idx] = jumps.sum(axis=1)

    return totals


# ---------------------------------------------------------------------------
# Path simulation
# ---------------------------------------------------------------------------

def simulate_cp_paths(intensity, jump_sampler, T, n_paths, seed=None):
    """
    Simulate sample paths of a compound Poisson process as event lists.

    Parameters
    ----------
    intensity    : float
    jump_sampler : callable(size, rng) -> np.ndarray
    T            : float — terminal time
    n_paths      : int
    seed         : int or None

    Returns
    -------
    list of (jump_times, jump_sizes) tuples, length n_paths.
      jump_times : np.ndarray, sorted arrival times in [0, T]
      jump_sizes : np.ndarray, corresponding positive jump sizes
    """
    rng = np.random.default_rng(seed)
    lam = intensity * T

    paths = []
    for _ in range(n_paths):
        n = rng.poisson(lam)
        if n == 0:
            paths.append((np.array([]), np.array([])))
        else:
            times = np.sort(rng.uniform(0.0, T, size=n))
            sizes = jump_sampler(n, rng)
            paths.append((times, sizes))

    return paths


# ---------------------------------------------------------------------------
# Path functionals
# ---------------------------------------------------------------------------

def path_running_max(jump_times, jump_sizes, drift, T):
    """
    Compute sup_{0 <= s <= T} (drift*s + X_s) where X_s is the compound
    Poisson part (sum of jumps up to time s).

    Evaluates at all jump epochs and the endpoint T.

    Parameters
    ----------
    jump_times : np.ndarray — sorted jump arrival times
    jump_sizes : np.ndarray — corresponding jump sizes
    drift      : float      — linear drift coefficient
    T          : float      — terminal time

    Returns
    -------
    float — the running supremum over [0, T]
    """
    event_times = np.concatenate([[0.0], jump_times, [T]])
    cum_jumps   = np.concatenate([[0.0], np.cumsum(jump_sizes), [np.sum(jump_sizes)]])
    values      = drift * event_times + cum_jumps
    return float(np.max(values))


def path_ruin_indicator(jump_times, jump_sizes, drift, T, u, c_service):
    """
    Indicator of ruin for a Cramér-Lundberg model:
        Ruin occurs if  u + c_service*s - X_s < 0  for some s in [0, T].

    X_s is a compound Poisson process with positive jumps (claims).
    c_service is the premium rate (must exceed expected claim rate for stability).

    Parameters
    ----------
    jump_times : np.ndarray
    jump_sizes : np.ndarray
    drift      : float — unused (kept for API symmetry; use c_service instead)
    T          : float
    u          : float — initial reserve
    c_service  : float — premium income rate

    Returns
    -------
    int — 1 if ruin occurs, 0 otherwise
    """
    if len(jump_times) == 0:
        return 0

    # Reserve just after each jump
    cum_jumps   = np.cumsum(jump_sizes)
    reserve     = u + c_service * jump_times - cum_jumps
    return int(np.any(reserve < 0))


def path_storage_content(jump_times, jump_sizes, T, c_service):
    """
    Compute the storage/workload content at time T for an M/G/1-type queue:
        Q_T = sup_{0 <= s <= T} (X_T - X_s - c_service*(T - s))

    where X is the compound Poisson input process.

    Parameters
    ----------
    jump_times : np.ndarray
    jump_sizes : np.ndarray
    T          : float
    c_service  : float — service (drain) rate

    Returns
    -------
    float — Q_T >= 0
    """
    total_input = np.sum(jump_sizes)

    # Evaluate at s=0 and at each jump epoch
    check_times = np.concatenate([[0.0], jump_times])
    cum_at_s    = np.concatenate([[0.0], np.cumsum(jump_sizes)])

    values = (total_input - cum_at_s) - c_service * (T - check_times)
    return float(max(0.0, np.max(values)))


# ---------------------------------------------------------------------------
# h_Y transform for jump-size survival
# ---------------------------------------------------------------------------

def h_Y_transform(survival_func, x_grid):
    """
    Compute h_Y(x) = P(Y > 1/x) = survival_func(1/x) for each x in x_grid.

    This is the transformed tail function used in diversification analysis
    for compound Poisson processes.

    Parameters
    ----------
    survival_func : callable — survival_func(t) = P(Y > t)
    x_grid        : array-like

    Returns
    -------
    np.ndarray, same shape as x_grid
    """
    x_grid = np.asarray(x_grid, dtype=float)
    return np.array([survival_func(1.0 / x) for x in x_grid])
