"""
test_core_modules.py
Comprehensive pytest tests for the core src/ modules.
All tests use N <= 10000 samples and seed=42 for reproducibility.
"""

import sys
sys.path.insert(0, '/workspace/project')

import numpy as np
import pytest

from src.levy_core import (
    check_subadditivity, check_concavity, majorization_check, simplex_check,
)
from src.stable_samplers import sample_positive_stable, sample_cauchy
from src.dominance import (
    empirical_cdf, stochastic_dominance_check, violation_metric,
)
from src.majorization import (
    is_majorized, majorization_chain_n3, convex_weights_sweep,
)
from src.compound_poisson import simulate_cp_terminal


# ---------------------------------------------------------------------------
# Shared grids (small enough for speed)
# ---------------------------------------------------------------------------

A_GRID = np.linspace(0.01, 5.0, 40)
B_GRID = np.linspace(0.01, 5.0, 40)


# ===========================================================================
# levy_core — subadditivity / concavity
# ===========================================================================

def test_subadditivity_power_function():
    """h(x) = x^0.5 is concave => subadditive; max violation must be <= 1e-10."""
    h = lambda x: np.asarray(x) ** 0.5
    result = check_subadditivity(h, A_GRID, B_GRID)
    assert result['max_violation'] <= 1e-10, (
        f"h(x)=x^0.5 should be subadditive; max_violation={result['max_violation']}"
    )
    assert result['subadditive'] is True


def test_concavity_power_function():
    """h(x) = x^0.5 is concave; min midpoint residual must be >= -1e-10."""
    h = lambda x: np.asarray(x) ** 0.5
    result = check_concavity(h, A_GRID, B_GRID)
    assert result['min_residual'] >= -1e-10, (
        f"h(x)=x^0.5 should be concave; min_residual={result['min_residual']}"
    )
    assert result['concave'] is True


def test_h_superadditive_alpha_gt_1():
    """h(x) = x^1.5 is convex / superadditive; max violation of subadditivity > 0."""
    h = lambda x: np.asarray(x) ** 1.5
    result = check_subadditivity(h, A_GRID, B_GRID)
    assert result['max_violation'] > 0.0, (
        f"h(x)=x^1.5 should be superadditive (violates subadditivity); "
        f"max_violation={result['max_violation']}"
    )
    assert result['subadditive'] is False


# ===========================================================================
# levy_core — simplex_check
# ===========================================================================

def test_simplex_check_valid():
    """[0.3, 0.3, 0.4] lies in the simplex."""
    assert simplex_check([0.3, 0.3, 0.4]) is True


def test_simplex_check_invalid():
    """[0.5, 0.6] does not lie in the simplex (sum > 1)."""
    assert simplex_check([0.5, 0.6]) is False


# ===========================================================================
# majorization — chain ordering
# ===========================================================================

def test_majorization_chain_n3_ordering():
    """
    Each step in the n=3 chain is majorized by the next:
    chain[i] ≺ chain[i+1]  for i = 0, 1, 2.
    """
    chain = majorization_chain_n3()
    assert len(chain) == 4
    for i in range(len(chain) - 1):
        assert is_majorized(chain[i], chain[i + 1]), (
            f"chain[{i}]={chain[i]} should be majorized by chain[{i+1}]={chain[i+1]}"
        )


# ===========================================================================
# stable_samplers — positive stable
# ===========================================================================

def test_positive_stable_positivity():
    """All positive stable samples must be strictly positive."""
    samples = sample_positive_stable(alpha=0.5, size=5000, t=1.0, seed=42)
    assert np.all(samples > 0), "Positive stable samples must all be > 0"


def test_positive_stable_scaling():
    """
    Self-similarity: X(2t) =^d 2^{1/alpha} * X(t).
    Check that q90(X(2)) / q90(X(1)) is close to 2^{1/alpha}.
    """
    alpha = 0.5
    X1 = sample_positive_stable(alpha=alpha, size=8000, t=1.0, seed=42)
    X2 = sample_positive_stable(alpha=alpha, size=8000, t=2.0, seed=43)

    q90_X1 = np.percentile(X1, 90)
    q90_X2 = np.percentile(X2, 90)
    expected_ratio = 2.0 ** (1.0 / alpha)   # 2^2 = 4 for alpha=0.5
    actual_ratio   = q90_X2 / q90_X1

    assert abs(actual_ratio - expected_ratio) / expected_ratio < 0.15, (
        f"Scaling ratio {actual_ratio:.4f} should be close to {expected_ratio:.4f} "
        f"(within 15%)"
    )


# ===========================================================================
# stable_samplers — Cauchy weighted sum
# ===========================================================================

def test_cauchy_weighted_sum():
    """
    By 1-stability, w*X1 + (1-w)*X2 ~ Cauchy(scale=c) when Xi ~ Cauchy(scale=c).
    The IQR of the weighted sum should match the IQR of a single sample.
    """
    scale = 1.0
    N     = 8000
    w     = 0.4
    X1 = sample_cauchy(scale=scale, size=N, t=1.0, seed=42)
    X2 = sample_cauchy(scale=scale, size=N, t=1.0, seed=43)
    B  = w * X1 + (1.0 - w) * X2

    iqr_X1 = float(np.percentile(X1, 75) - np.percentile(X1, 25))
    iqr_B  = float(np.percentile(B,  75) - np.percentile(B,  25))

    # Both should be ≈ 2*scale = 2.0; allow 25% relative error
    assert abs(iqr_B - iqr_X1) / iqr_X1 < 0.25, (
        f"IQR of weighted Cauchy sum ({iqr_B:.4f}) should be close to "
        f"IQR of single sample ({iqr_X1:.4f})"
    )


# ===========================================================================
# dominance — stochastic_dominance_check
# ===========================================================================

def test_stochastic_dominance_reflexivity():
    """A <=_st A must always hold (reflexivity)."""
    rng = np.random.default_rng(42)
    A   = rng.exponential(1.0, size=3000)
    dom = stochastic_dominance_check(A, A)
    assert dom['dominates'] is True


def test_stochastic_dominance_basic():
    """If B = A + 1 then A <=_st B (A is smaller than B stochastically)."""
    rng = np.random.default_rng(42)
    A   = rng.exponential(1.0, size=5000)
    B   = A + 1.0     # B is always 1 larger than A
    dom = stochastic_dominance_check(A, B)
    assert dom['dominates'] is True, (
        f"A <=_st A+1 should hold; max_violation={dom['max_violation']:.6f}"
    )


def test_violation_metric_zero():
    """violation_metric(A, A) must be essentially zero."""
    rng  = np.random.default_rng(42)
    A    = rng.normal(0, 1, size=4000)
    viol = violation_metric(A, A)
    assert viol < 1e-3, f"violation_metric(A, A) = {viol:.6f}, expected < 1e-3"


# ===========================================================================
# compound_poisson — simulate_cp_terminal
# ===========================================================================

def test_compound_poisson_zero_prob():
    """
    P(X_t = 0) = P(N_t = 0) = exp(-lambda*t) for any CP process.
    Verified with exponential jump sizes (choice doesn't affect zero-count prob).
    """
    intensity = 2.0
    t         = 1.0
    N         = 10000
    sampler   = lambda size, rng: rng.exponential(1.0, size=size)

    X = simulate_cp_terminal(intensity, sampler, t, N, seed=42)
    p0_mc      = float(np.mean(X == 0.0))
    p0_theory  = np.exp(-intensity * t)

    assert abs(p0_mc - p0_theory) < 0.02, (
        f"P(X=0) MC={p0_mc:.4f}, theory={p0_theory:.4f}; diff exceeds 0.02"
    )


def test_compound_poisson_mean():
    """
    E[X_t] = lambda * t * E[Y].
    For exponential jumps with rate 1: E[Y] = 1.0.
    """
    intensity = 2.0
    t         = 1.0
    N         = 10000
    sampler   = lambda size, rng: rng.exponential(1.0, size=size)

    X         = simulate_cp_terminal(intensity, sampler, t, N, seed=42)
    mean_mc   = float(np.mean(X))
    mean_theory = intensity * t * 1.0   # E[Y] = 1 for Exp(1)

    assert abs(mean_mc - mean_theory) / mean_theory < 0.05, (
        f"E[X_t] MC={mean_mc:.4f}, theory={mean_theory:.4f}; rel err > 5%"
    )


# ===========================================================================
# dominance — empirical_cdf
# ===========================================================================

def test_empirical_cdf_monotone():
    """The F values returned by empirical_cdf must be strictly non-decreasing."""
    rng      = np.random.default_rng(42)
    samples  = rng.normal(0, 1, size=500)
    x_sorted, F_vals = empirical_cdf(samples)

    assert np.all(np.diff(F_vals) >= 0), "CDF values must be non-decreasing"
    assert F_vals[-1] == pytest.approx(1.0), "Last CDF value must be 1.0"
    assert F_vals[0]  >  0.0


# ===========================================================================
# majorization — is_majorized, convex_weights_sweep
# ===========================================================================

def test_is_majorized_uniform_min():
    """
    The uniform vector (1/n,...,1/n) is majorized by ANY other simplex vector.
    Verified for n=3 against several non-uniform vectors.
    """
    uniform = np.array([1/3, 1/3, 1/3])
    non_uniform_vecs = [
        np.array([0.5, 0.3, 0.2]),
        np.array([0.8, 0.1, 0.1]),
        np.array([0.0, 0.5, 0.5]),
        np.array([0.0, 0.0, 1.0]),
    ]
    for eta in non_uniform_vecs:
        assert is_majorized(uniform, eta), (
            f"uniform (1/3,1/3,1/3) should be majorized by {eta}"
        )


def test_convex_weights_sweep_n2():
    """convex_weights_sweep(n=2) must return shape (n_points, 2)."""
    n_points = 21
    W = convex_weights_sweep(n=2, n_points=n_points)
    assert W.shape == (n_points, 2), f"Expected shape ({n_points}, 2), got {W.shape}"
    assert np.allclose(W.sum(axis=1), 1.0), "Each row must sum to 1.0"
    assert np.all(W >= 0.0), "All weights must be non-negative"


# ===========================================================================
# dominance — violation detects ordering
# ===========================================================================

def test_violation_detects_order_failure():
    """
    For A ~ Uniform(0,1) and B ~ Uniform(0,2):
      - A <=_st B holds  (A has lighter/smaller values) → violation_metric(A,B) ≈ 0
      - B <=_st A fails  (B is larger stochastically)   → violation_metric(B,A) > 0.1
    """
    rng = np.random.default_rng(42)
    A   = rng.uniform(0, 1, size=6000)
    B   = rng.uniform(0, 2, size=6000)

    viol_AB = violation_metric(A, B)   # A <=_st B: should be small
    viol_BA = violation_metric(B, A)   # B <=_st A: should show violation

    assert viol_AB < 0.05, (
        f"violation_metric(A, B) = {viol_AB:.4f} should be < 0.05 "
        f"since A~U(0,1) <=_st B~U(0,2)"
    )
    assert viol_BA > 0.1, (
        f"violation_metric(B, A) = {viol_BA:.4f} should be > 0.1 "
        f"since B~U(0,2) does NOT stochastically dominate A~U(0,1)"
    )
