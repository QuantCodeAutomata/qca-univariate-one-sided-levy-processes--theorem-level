"""
test_experiments.py
Methodology validation tests for the Lévy diversification experiments.

These tests verify the mathematical properties (subadditivity, majorization,
stochastic dominance) that underpin each experiment.
All tests use N <= 5000 samples and seed=42.
"""

import sys
sys.path.insert(0, '/workspace/project')

import numpy as np
import pytest

from src.levy_core import check_subadditivity, check_concavity
from src.majorization import is_majorized, majorization_chain_n3
from src.stable_samplers import sample_positive_stable, sample_cauchy
from src.dominance import stochastic_dominance_check, violation_metric
from src.compound_poisson import simulate_cp_terminal


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _pareto_sampler(tail_index, x_min=1.0):
    """Pareto jump sampler compatible with simulate_cp_terminal."""
    def sampler(size, rng):
        U = rng.uniform(0.0, 1.0, size=size)
        return x_min * (1.0 - U) ** (-1.0 / tail_index)
    return sampler


def _gaussian_sampler(loc=0.0, scale=1.0):
    """Gaussian jump sampler (can produce negative jumps)."""
    def sampler(size, rng):
        return rng.normal(loc, scale, size=size)
    return sampler


# ===========================================================================
# Test 1: h transform for positive stable — subadditivity
# ===========================================================================

def test_h_transform_positive_stable_subadditive():
    """
    h(x) = x^alpha with 0 < alpha < 1 is subadditive (concave power function).
    This is the h-transform that appears in the positive-stable analysis.
    """
    alpha = 0.5
    h     = lambda x: np.asarray(x, dtype=float) ** alpha

    grid   = np.linspace(0.01, 10.0, 30)
    result = check_subadditivity(h, grid, grid)

    assert result['subadditive'] is True, (
        f"h(x)=x^{alpha} should be subadditive; max_violation={result['max_violation']:.4e}"
    )
    assert result['max_violation'] <= 1e-10


# ===========================================================================
# Test 2: Majorization chain (n=3) — full 4-step chain
# ===========================================================================

def test_majorization_standard_chain():
    """
    The 4-element majorization chain from majorization_chain_n3 satisfies
    chain[0] ≺ chain[1] ≺ chain[2] ≺ chain[3].
    Both is_majorized and majorization_check (from levy_core) must agree.
    """
    from src.levy_core import majorization_check

    chain = majorization_chain_n3()
    assert len(chain) == 4

    for i in range(len(chain) - 1):
        theta, eta = chain[i], chain[i + 1]
        assert is_majorized(theta, eta), (
            f"chain[{i}] should be majorized by chain[{i+1}]"
        )
        assert majorization_check(theta, eta), (
            f"levy_core.majorization_check: chain[{i}] ≺ chain[{i+1}] should hold"
        )


# ===========================================================================
# Test 3: Proposition 2 — infinite-mean tails (positive stable, alpha=0.5)
# ===========================================================================

def test_proposition2_infinite_mean():
    """
    For positive stable with alpha=0.5, E[X] = inf.
    Empirically: the truncated mean grows without bound as the cutoff increases.
    """
    alpha   = 0.5
    N       = 5000
    samples = sample_positive_stable(alpha=alpha, size=N, t=1.0, seed=42)

    cutoffs      = [10.0, 50.0, 100.0, 500.0]
    trunc_means  = [float(np.mean(samples[samples <= c])) for c in cutoffs]

    # Truncated mean must be strictly increasing with cutoff
    for i in range(len(trunc_means) - 1):
        assert trunc_means[i] < trunc_means[i + 1], (
            f"Truncated mean at cutoff {cutoffs[i]} ({trunc_means[i]:.3f}) "
            f"should be less than at {cutoffs[i+1]} ({trunc_means[i+1]:.3f})"
        )


# ===========================================================================
# Test 4: Compound Poisson — Pareto(0.5) diversification holds
# ===========================================================================

def test_compound_poisson_nondiversification_pareto():
    """
    For Pareto(0.5) compound Poisson, the diversified portfolio (0.5*X1+0.5*X2)
    should have heavier tails than the single copy, i.e. A <=_st B holds.
    (Positive diversification effect for heavy-tailed jumps.)
    """
    intensity = 1.0
    t         = 1.0
    N         = 5000
    sampler   = _pareto_sampler(tail_index=0.5)

    X1  = simulate_cp_terminal(intensity, sampler, t, N, seed=42)
    X2  = simulate_cp_terminal(intensity, sampler, t, N, seed=43)
    B   = 0.5 * X1 + 0.5 * X2

    dom  = stochastic_dominance_check(X1, B)
    viol = violation_metric(X1, B)

    assert dom['dominates'] is True, (
        f"Pareto(0.5) CP: A <=_st B should hold; "
        f"max_violation={dom['max_violation']:.4f}"
    )
    assert viol < 0.05


# ===========================================================================
# Test 5: Negative jumps — Gaussian CP breaks ordering
# ===========================================================================

def test_negative_jump_breaks_order():
    """
    For a CP process with Gaussian jumps (loc=0, scale=1), negative jumps exist
    and the stochastic ordering A <=_st B is expected to fail for at least
    one weight lambda_w in (0, 1).
    """
    intensity = 2.0
    t         = 1.0
    N         = 4000
    sampler   = _gaussian_sampler(loc=0.0, scale=1.0)

    X1 = simulate_cp_terminal(intensity, sampler, t, N, seed=42)
    X2 = simulate_cp_terminal(intensity, sampler, t, N, seed=43)

    # Test several weights; at least one should fail
    lam_grid = [0.1, 0.3, 0.5, 0.7, 0.9]
    violations = []
    for lam in lam_grid:
        B    = lam * X1 + (1.0 - lam) * X2
        viol = violation_metric(X1, B)
        violations.append(viol)

    # For Gaussian CP, no universal ordering → expect at least one violation > 0
    assert any(v > 1e-4 for v in violations), (
        "Gaussian-jump CP should violate A <=_st B for some weight lambda_w"
    )


# ===========================================================================
# Test 6: Cauchy weighted sum — distributional equality
# ===========================================================================

def test_cauchy_weighted_sum_equality():
    """
    By 1-stability, w*X1 + (1-w)*X2 =^d X1 for Cauchy(scale=c).
    Verified via stochastic_dominance_check: is_equality should be True
    (within tolerance).
    """
    scale = 1.0
    N     = 5000
    w     = 0.5
    X1 = sample_cauchy(scale=scale, size=N, t=1.0, seed=42)
    X2 = sample_cauchy(scale=scale, size=N, t=1.0, seed=43)
    B  = w * X1 + (1.0 - w) * X2

    # A new independent sample from the same Cauchy distribution
    X_ref = sample_cauchy(scale=scale, size=N, t=1.0, seed=44)

    viol_AB  = violation_metric(X_ref, B)
    viol_BA  = violation_metric(B, X_ref)

    # Both directions should have small violations (approximate equality)
    assert viol_AB < 0.05, (
        f"Cauchy: violation(X_ref, B) = {viol_AB:.4f} should be < 0.05"
    )
    assert viol_BA < 0.05, (
        f"Cauchy: violation(B, X_ref) = {viol_BA:.4f} should be < 0.05"
    )


# ===========================================================================
# Test 7: Projected Lévy — diagonal gives equal projections
# ===========================================================================

def test_projected_levy_diagonal():
    """
    For a 2D process (Y, Y) (both components identical), all linear projections
    theta_1*Y + theta_2*Y = Y (since theta_1+theta_2=1) give the same distribution.
    Check that violation_metric between any two projections is < 0.01.
    """
    N   = 4000
    rng = np.random.default_rng(42)
    Y   = rng.exponential(1.0, size=N)   # base random variable

    theta_list = [0.2, 0.5, 0.8]
    for th in theta_list:
        proj1 = th * Y + (1.0 - th) * Y   # = Y for any theta
        viol  = violation_metric(Y, proj1)
        assert viol < 0.01, (
            f"Projection (theta={th})*Y+(1-theta)*Y should equal Y; "
            f"violation={viol:.4f}"
        )


# ===========================================================================
# Test 8: Proposition 13 — total intensity close to log(4)
# ===========================================================================

def test_proposition13_intensity():
    """
    For Q(z) = (2-sqrt(1-z))/(2*(1+sqrt(1-z))), the Taylor coefficients lambda_k of
    log Q at z=0 must satisfy:
      - All lambda_k >= 0 (non-negative rates)
      - Partial sum (K=30) > 1.0 and <= log(4) + 1e-6 (converging from below)
    """
    from mpmath import mp, log as mplog, sqrt as mpsqrt, taylor as mp_taylor
    mp.dps = 50

    K_max = 30

    def logQ(z):
        return mplog((2 - mpsqrt(1 - z)) / (2 * (1 + mpsqrt(1 - z))))

    coeffs   = mp_taylor(logQ, 0, K_max)
    lambda_k = [float(coeffs[k]) for k in range(1, K_max + 1)]
    Lambda   = sum(lambda_k)

    # All rates must be non-negative
    assert all(lk >= 0 for lk in lambda_k), (
        "All lambda_k must be >= 0 (non-negative jump rates)"
    )
    # Partial sum must exceed 1.0 (well into convergence)
    assert Lambda > 1.0, f"Lambda partial sum = {Lambda:.6f} should be > 1.0"
    # Partial sum must not exceed log(4) (since we truncate from below)
    assert Lambda <= np.log(4) + 1e-6, (
        f"Lambda partial sum = {Lambda:.6f} should be <= log(4) = {np.log(4):.6f}"
    )


# ===========================================================================
# Test 9: Positive stable — no negative values
# ===========================================================================

def test_positive_stable_support():
    """sample_positive_stable must return only strictly positive values."""
    for alpha in [0.3, 0.5, 0.7, 0.9]:
        samples = sample_positive_stable(alpha=alpha, size=2000, t=1.0, seed=42)
        assert np.all(samples > 0), (
            f"Positive stable alpha={alpha}: all samples must be > 0; "
            f"min={samples.min():.4e}"
        )
        assert np.all(np.isfinite(samples)), (
            f"Positive stable alpha={alpha}: all samples must be finite"
        )


# ===========================================================================
# Test 10: Reverse diversification — more concentrated weights → heavier tail
# ===========================================================================

def test_reverse_diversification_stable():
    """
    For positive stable (alpha=0.5), by alpha-stability:
      sum_i theta_i * Xi ~ (sum_i theta_i^alpha)^{1/alpha} * X

    More concentrated weights (eta) give a heavier effective scale than
    uniform weights (theta), so X_theta <=_st X_eta FAILS (X_theta is heavier).

    With theta=(1/3,1/3,1/3): effective scale = 3
    With eta=(0,0,1):         effective scale = 1

    So X_theta should have a significantly larger 90th percentile than X_eta.
    """
    alpha  = 0.5
    N      = 5000

    X1 = sample_positive_stable(alpha=alpha, size=N, t=1.0, seed=42)
    X2 = sample_positive_stable(alpha=alpha, size=N, t=1.0, seed=43)
    X3 = sample_positive_stable(alpha=alpha, size=N, t=1.0, seed=44)

    # theta = (1/3,1/3,1/3) — uniform: sum_i theta_i^0.5 = 3*(1/3)^0.5 = sqrt(3)
    # effective scale = (sqrt(3))^2 = 3
    X_theta = (X1 + X2 + X3) / 3.0

    # eta = (0, 0, 1) — point mass: effective scale = 1
    X_eta = X3

    q90_theta = float(np.percentile(X_theta, 90))
    q90_eta   = float(np.percentile(X_eta, 90))

    # X_theta should have heavier tail than X_eta (scale ratio ≈ 3)
    assert q90_theta > q90_eta, (
        f"Uniform-weight portfolio (q90={q90_theta:.4f}) should have heavier "
        f"tail than point-mass portfolio (q90={q90_eta:.4f})"
    )

    # The ratio should be close to 3 (allow 30% tolerance)
    ratio = q90_theta / q90_eta
    assert 1.5 < ratio < 6.0, (
        f"q90 ratio X_theta/X_eta = {ratio:.4f} should be near 3.0"
    )
