"""
stable_samplers.py
Sampling routines for positive stable, symmetric stable, and Cauchy distributions,
plus a scaling-law validation helper.
"""

import numpy as np
from scipy import stats


def sample_positive_stable(alpha, size, t=1.0, scale=1.0, seed=None):
    """
    Draw samples from a positive (totally skewed, beta=1) alpha-stable distribution
    using the Chambers-Mallows-Stuck (CMS) method.

    A positive stable S_alpha(1, 1, 0) random variable X satisfies
        X(t) =^d (t * scale^alpha)^{1/alpha} * X(1).

    Algorithm (CMS for 0 < alpha < 1):
        U ~ Uniform(-pi/2, pi/2)
        W ~ Exp(1)
        X = sin(alpha*(U + pi/2)) / cos(U)^{1/alpha}
              * (cos(U - alpha*(U + pi/2)) / W)^{(1-alpha)/alpha}

    Parameters
    ----------
    alpha : float in (0, 1)
    size  : int — number of samples
    t     : float — time horizon (self-similar scaling)
    scale : float — scale parameter (sigma in the characteristic function)
    seed  : int or None

    Returns
    -------
    np.ndarray, shape (size,), strictly positive values
    """
    rng = np.random.default_rng(seed)

    U = rng.uniform(-np.pi / 2.0, np.pi / 2.0, size=size)
    W = rng.exponential(1.0, size=size)

    phi0 = np.pi / 2.0
    num   = np.sin(alpha * (U + phi0))
    denom = np.cos(U) ** (1.0 / alpha)
    tail  = (np.cos(U - alpha * (U + phi0)) / W) ** ((1.0 - alpha) / alpha)

    X = (num / denom) * tail

    # Self-similar scaling: X(t, scale) = (t * scale^alpha)^(1/alpha) * X(1,1)
    scaling = (t * scale ** alpha) ** (1.0 / alpha)
    return X * scaling


def sample_symmetric_stable(alpha, scale, size, t=1.0, seed=None):
    """
    Draw samples from a symmetric (beta=0) alpha-stable distribution using
    scipy.stats.levy_stable.

    The time-scaling law gives X(t) =^d t^{1/alpha} * X(1), so the effective
    scale parameter is scale * t^{1/alpha}.

    Parameters
    ----------
    alpha : float in (0, 2]
    scale : float — scale parameter sigma
    size  : int
    t     : float — time horizon
    seed  : int or None

    Returns
    -------
    np.ndarray, shape (size,)
    """
    rng = np.random.default_rng(seed)
    effective_scale = scale * t ** (1.0 / alpha)
    # scipy levy_stable parametrization: (alpha, beta, loc, scale)
    dist = stats.levy_stable(alpha, 0.0, loc=0.0, scale=effective_scale)
    return dist.rvs(size=size, random_state=rng)


def sample_cauchy(scale, size, t=1.0, seed=None):
    """
    Draw samples from a Cauchy (alpha=1, beta=0 stable) distribution.

    The Cauchy distribution is 1-stable; the scale grows linearly with t:
    X(t) =^d t * X(1).

    Parameters
    ----------
    scale : float — scale parameter (half-width at half-maximum)
    size  : int
    t     : float — time horizon
    seed  : int or None

    Returns
    -------
    np.ndarray, shape (size,)
    """
    rng = np.random.default_rng(seed)
    effective_scale = scale * t
    return stats.cauchy(scale=effective_scale).rvs(size=size, random_state=rng)


def validate_positive_stable_scaling(alpha, n_samples=50000, seed=42):
    """
    Validate the self-similarity property: X(2) =^d 2^{1/alpha} * X(1).

    Checks that the 90th-percentile ratio  q90(X_2) / q90(2^{1/alpha}*X_1)
    is close to 1.

    Parameters
    ----------
    alpha     : float in (0, 1)
    n_samples : int
    seed      : int

    Returns
    -------
    dict with keys:
      alpha              : float
      expected_factor    : float  — 2^{1/alpha}
      q90_X2             : float  — 90th percentile of X(t=2)
      q90_scaled_X1      : float  — 90th percentile of 2^{1/alpha}*X(t=1)
      ratio              : float  — q90_X2 / q90_scaled_X1
      scaling_ok         : bool   — True if |ratio - 1| < 0.05
    """
    X1 = sample_positive_stable(alpha, n_samples, t=1.0, seed=seed)
    X2 = sample_positive_stable(alpha, n_samples, t=2.0, seed=seed + 1)

    factor = 2.0 ** (1.0 / alpha)
    q90_X2        = float(np.percentile(X2, 90))
    q90_scaled_X1 = float(np.percentile(factor * X1, 90))

    ratio = q90_X2 / q90_scaled_X1 if q90_scaled_X1 != 0 else np.inf

    return {
        "alpha": alpha,
        "expected_factor": factor,
        "q90_X2": q90_X2,
        "q90_scaled_X1": q90_scaled_X1,
        "ratio": ratio,
        "scaling_ok": abs(ratio - 1.0) < 0.05,
    }
