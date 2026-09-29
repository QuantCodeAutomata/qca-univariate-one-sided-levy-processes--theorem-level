"""
dominance.py
Empirical stochastic dominance checks via CDF comparison.

Convention: A <=_st B means X_A is stochastically smaller than or equal to
X_B, i.e. F_A(x) >= F_B(x) for all x (the CDF of A lies above that of B).
"""

import numpy as np


def empirical_cdf(samples):
    """
    Compute the empirical CDF of a sample.

    Parameters
    ----------
    samples : array-like, shape (n,)

    Returns
    -------
    x_sorted : np.ndarray — sorted sample values
    F_vals   : np.ndarray — F_vals[i] = (i+1)/n
    """
    samples = np.asarray(samples, dtype=float)
    n = len(samples)
    x_sorted = np.sort(samples)
    F_vals = (np.arange(1, n + 1)) / n
    return x_sorted, F_vals


def stochastic_dominance_check(samples_A, samples_B, tau=1e-3, n_grid=2000):
    """
    Check whether A <=_st B (A is first-order stochastically dominated by B):
        F_A(x) >= F_B(x) for all x.

    Strategy:
      1. Build a pooled evaluation grid of n_grid points spanning the range
         of both samples.
      2. Interpolate F_A and F_B on this grid.
      3. Compute Delta = F_A - F_B at each grid point.
         * dominates=True  iff Delta >= -tau everywhere (F_A >= F_B - tau).
         * is_strict=True  iff dominates and min(Delta) > tau (strict gap).
         * is_equality=True iff max|Delta| <= tau.

    Parameters
    ----------
    samples_A : array-like
    samples_B : array-like
    tau       : float — tolerance for dominance declaration
    n_grid    : int   — number of evaluation grid points

    Returns
    -------
    dict with keys:
      dominates    : bool  — A <=_st B within tolerance tau
      max_violation: float — max(0, max(-Delta)), i.e. worst F_B > F_A excess
      min_gap      : float — min(Delta) over grid
      is_strict    : bool  — strict dominance (all F_A > F_B + tau)
      is_equality  : bool  — CDFs are approximately equal
    """
    samples_A = np.asarray(samples_A, dtype=float)
    samples_B = np.asarray(samples_B, dtype=float)

    x_lo = min(samples_A.min(), samples_B.min())
    x_hi = max(samples_A.max(), samples_B.max())
    grid = np.linspace(x_lo, x_hi, n_grid)

    xA, FA = empirical_cdf(samples_A)
    xB, FB = empirical_cdf(samples_B)

    FA_grid = np.interp(grid, xA, FA, left=0.0, right=1.0)
    FB_grid = np.interp(grid, xB, FB, left=0.0, right=1.0)

    Delta = FA_grid - FB_grid          # positive where F_A > F_B (good for A<=_st B)
    max_violation = float(max(0.0, -Delta.min()))
    min_gap       = float(Delta.min())

    dominates  = max_violation <= tau
    is_strict  = dominates and float(Delta.min()) > tau
    is_equality = float(np.max(np.abs(Delta))) <= tau

    return {
        "dominates":     dominates,
        "max_violation": max_violation,
        "min_gap":       min_gap,
        "is_strict":     is_strict,
        "is_equality":   is_equality,
    }


def violation_metric(samples_A, samples_B, n_grid=2000):
    """
    Return max(0, max(F_B - F_A)) on the pooled evaluation grid.

    This measures how much F_B exceeds F_A at its worst point — if zero,
    A <=_st B holds exactly on the grid.

    Parameters
    ----------
    samples_A, samples_B : array-like
    n_grid               : int

    Returns
    -------
    float
    """
    samples_A = np.asarray(samples_A, dtype=float)
    samples_B = np.asarray(samples_B, dtype=float)

    x_lo = min(samples_A.min(), samples_B.min())
    x_hi = max(samples_A.max(), samples_B.max())
    grid = np.linspace(x_lo, x_hi, n_grid)

    xA, FA = empirical_cdf(samples_A)
    xB, FB = empirical_cdf(samples_B)

    FA_grid = np.interp(grid, xA, FA, left=0.0, right=1.0)
    FB_grid = np.interp(grid, xB, FB, left=0.0, right=1.0)

    return float(max(0.0, (FB_grid - FA_grid).max()))


def cdf_gap_sweep(samples_A_list, samples_B_list):
    """
    Compute violation metrics for a list of (A, B) sample pairs.

    Parameters
    ----------
    samples_A_list : list of array-like
    samples_B_list : list of array-like, same length

    Returns
    -------
    list of float — violation_metric(A_i, B_i) for each pair
    """
    return [
        violation_metric(a, b)
        for a, b in zip(samples_A_list, samples_B_list)
    ]
