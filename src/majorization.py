"""
majorization.py
Majorization ordering utilities for portfolio weight vectors.

theta is majorized by eta  (written theta ≺ eta) if eta is "more spread out"
than theta.  Formally (with components sorted in descending order):
    sum_{i=1}^{k} theta_{[i]} <= sum_{i=1}^{k} eta_{[i]}  for all k = 1,...,n
    sum_{i=1}^{n} theta_{[i]}  = sum_{i=1}^{n} eta_{[i]}   (equal totals)

In the diversification context, moving from eta to theta (eta ≺ theta) means
moving toward more equal weights, which corresponds to more diversification.
"""

import numpy as np


def is_majorized(theta, eta, tol=1e-10):
    """
    Return True if theta is majorized by eta (theta ≺ eta).

    theta ≺ eta means theta is MORE equal (less concentrated) than eta.
    Equivalently, theta can be obtained from eta by applying doubly-stochastic
    (Robin Hood) operations.

    Conditions:
      1. Equal sums: sum(theta) == sum(eta)  (within tol)
      2. For k = 1,...,n-1:  sum of k largest theta  <=  sum of k largest eta

    Parameters
    ----------
    theta : array-like — weight vector to test
    eta   : array-like — reference weight vector
    tol   : float      — numerical tolerance

    Returns
    -------
    bool
    """
    theta = np.asarray(theta, dtype=float)
    eta   = np.asarray(eta,   dtype=float)

    if theta.shape != eta.shape:
        return False

    if not np.isclose(np.sum(theta), np.sum(eta), atol=tol):
        return False

    theta_desc = np.sort(theta)[::-1]
    eta_desc   = np.sort(eta)[::-1]

    cum_theta = np.cumsum(theta_desc)
    cum_eta   = np.cumsum(eta_desc)

    return bool(np.all(cum_theta <= cum_eta + tol))


def majorization_chain_n3():
    """
    Return a canonical majorization chain for n=3 weight vectors in Delta_3.

    The chain moves from the most uniform distribution to a point mass:
        (1/3, 1/3, 1/3) ≺ (1/4, 1/4, 1/2) ≺ (0, 1/2, 1/2) ≺ (0, 0, 1)

    Each successive vector is more concentrated (majorizes the previous one).

    Returns
    -------
    list of 4 np.ndarray, each of shape (3,), in increasing majorization order
    (from most uniform to most concentrated)
    """
    return [
        np.array([1 / 3, 1 / 3, 1 / 3]),
        np.array([1 / 4, 1 / 4, 1 / 2]),
        np.array([0.0,   1 / 2, 1 / 2]),
        np.array([0.0,   0.0,   1.0  ]),
    ]


def convex_weights_sweep(n=2, n_points=51):
    """
    Generate a grid of weight vectors in the standard simplex Delta_n.

    For n=2: returns an (n_points, 2) array where each row (lam, 1-lam)
             with lam sweeping from 0 to 1.

    For n=3: returns a simplicial grid — all (i, j, k) with i+j+k = n_points-1
             rescaled to sum to 1, giving a triangular lattice.

    Parameters
    ----------
    n        : int — dimension (2 or 3)
    n_points : int — number of points along each simplex edge

    Returns
    -------
    np.ndarray
      n=2: shape (n_points, 2)
      n=3: shape (M, 3) where M = n_points*(n_points+1)//2
    """
    if n == 2:
        lam = np.linspace(0.0, 1.0, n_points)
        return np.column_stack([lam, 1.0 - lam])

    if n == 3:
        # Integer lattice on simplex
        m = n_points - 1  # lattice steps
        rows = []
        for i in range(m + 1):
            for j in range(m + 1 - i):
                k = m - i - j
                rows.append([i / m, j / m, k / m])
        return np.array(rows)

    raise ValueError(f"convex_weights_sweep supports n=2 or n=3, got n={n}")
