"""
levy_core.py
Core mathematical objects and checks for Lévy process diversification theory.
"""

import numpy as np
from scipy import integrate


class LevyTriplet:
    """
    Represents a Lévy triplet (A, nu, gamma0) where:
      A      : diffusion coefficient (>=0)
      nu_func: Lévy measure density function nu(x), callable
      gamma0 : drift / centering constant

    The characteristic exponent of the Lévy process is
        Psi(z) = A*z^2/2 + gamma0*iz + integral(e^{izx}-1-iz*h(x)) nu(dx)
    """

    def __init__(self, A=0, nu_func=None, gamma0=0.0):
        self.A = A
        self.nu_func = nu_func
        self.gamma0 = gamma0

    def bounded_variation_check(self, grid):
        """
        Numerically check whether the process has bounded variation by
        evaluating  integral_{|x|<=1} |x| nu(dx).

        Uses the supplied grid (assumed positive, for x in (0,1]) and mirrors
        it to cover the negative side.  Returns a dict with:
          integral_value : estimated value of the integral
          is_finite      : True if integral < inf (always True numerically)
          is_bv          : True if the integral is finite (BV condition met)
        """
        if self.nu_func is None:
            return {"integral_value": 0.0, "is_finite": True, "is_bv": True}

        pos_grid = grid[(grid > 0) & (grid <= 1.0)]

        # Positive side
        def integrand_pos(x):
            return np.abs(x) * self.nu_func(x)

        # Negative side (mirror)
        def integrand_neg(x):
            return np.abs(x) * self.nu_func(-x)

        val_pos, _ = integrate.quad(
            lambda x: np.abs(x) * self.nu_func(x), 1e-8, 1.0
        )
        try:
            val_neg, _ = integrate.quad(
                lambda x: np.abs(x) * self.nu_func(-x), 1e-8, 1.0
            )
        except Exception:
            val_neg = 0.0

        total = val_pos + val_neg
        return {
            "integral_value": total,
            "is_finite": np.isfinite(total),
            "is_bv": np.isfinite(total),
        }


# ---------------------------------------------------------------------------
# Tail-measure transform
# ---------------------------------------------------------------------------

def h_transform(nu_tail_func, x_grid):
    """
    Compute h(x) = nu((x^{-1}, +inf)) for each x in x_grid.

    Parameters
    ----------
    nu_tail_func : callable
        nu_tail_func(t) returns nu((t, +inf)), the Lévy measure tail.
    x_grid : array-like
        Points at which to evaluate h.

    Returns
    -------
    h_vals : np.ndarray
        Array of h values, same shape as x_grid.
    """
    x_grid = np.asarray(x_grid, dtype=float)
    h_vals = np.array([nu_tail_func(1.0 / x) for x in x_grid])
    return h_vals


# ---------------------------------------------------------------------------
# Subadditivity check
# ---------------------------------------------------------------------------

def check_subadditivity(h_func, a_grid, b_grid, tol=1e-6):
    """
    Check whether h is subadditive: h(a+b) <= h(a) + h(b) for all (a,b).

    Parameters
    ----------
    h_func  : callable  — h(x), scalar or array input.
    a_grid  : array-like
    b_grid  : array-like
    tol     : float     — numerical tolerance for declaring violation.

    Returns
    -------
    dict with keys:
      max_violation : float  — max over grid of (h(a+b) - h(a) - h(b))
      subadditive   : bool   — True if max_violation <= tol
    """
    a_grid = np.asarray(a_grid, dtype=float)
    b_grid = np.asarray(b_grid, dtype=float)

    A, B = np.meshgrid(a_grid, b_grid)
    A_flat = A.ravel()
    B_flat = B.ravel()

    h_apb = h_func(A_flat + B_flat)
    h_a   = h_func(A_flat)
    h_b   = h_func(B_flat)

    residuals = h_apb - h_a - h_b
    max_violation = float(np.max(residuals))

    return {
        "max_violation": max_violation,
        "subadditive": max_violation <= tol,
    }


# ---------------------------------------------------------------------------
# Concavity check
# ---------------------------------------------------------------------------

def check_concavity(h_func, a_grid, b_grid, tol=1e-6):
    """
    Check whether h is concave: h((a+b)/2) >= (h(a)+h(b))/2 for all (a,b),
    equivalently 2*h((a+b)/2) - h(a) - h(b) >= 0.

    Parameters
    ----------
    h_func  : callable  — h(x).
    a_grid  : array-like
    b_grid  : array-like
    tol     : float     — tolerance.

    Returns
    -------
    dict with keys:
      min_residual : float  — min over grid of (2*h((a+b)/2) - h(a) - h(b))
      concave      : bool   — True if min_residual >= -tol
    """
    a_grid = np.asarray(a_grid, dtype=float)
    b_grid = np.asarray(b_grid, dtype=float)

    A, B = np.meshgrid(a_grid, b_grid)
    A_flat = A.ravel()
    B_flat = B.ravel()

    mid = (A_flat + B_flat) / 2.0
    residuals = 2.0 * h_func(mid) - h_func(A_flat) - h_func(B_flat)
    min_residual = float(np.min(residuals))

    return {
        "min_residual": min_residual,
        "concave": min_residual >= -tol,
    }


# ---------------------------------------------------------------------------
# Negative jump mass check
# ---------------------------------------------------------------------------

def check_negative_jump_mass(nu_neg_mass):
    """
    Return True if there is no negative jump mass (pure positive-jump process).

    Parameters
    ----------
    nu_neg_mass : float — total mass nu((-inf, 0)).

    Returns
    -------
    bool
    """
    return nu_neg_mass == 0


# ---------------------------------------------------------------------------
# Majorization check
# ---------------------------------------------------------------------------

def majorization_check(theta, eta):
    """
    Return True if theta is majorized by eta (theta ≺ eta).

    theta ≺ eta iff
      sum_{i=1}^{k} theta_{[i]} <= sum_{i=1}^{k} eta_{[i]}  for all k,
    with equality for k = n,
    where [i] denotes the i-th largest component.

    Parameters
    ----------
    theta, eta : array-like of the same length.

    Returns
    -------
    bool
    """
    theta = np.asarray(theta, dtype=float)
    eta   = np.asarray(eta,   dtype=float)
    if theta.shape != eta.shape:
        return False
    if not np.isclose(np.sum(theta), np.sum(eta)):
        return False
    theta_sorted = np.sort(theta)[::-1]
    eta_sorted   = np.sort(eta)[::-1]
    return bool(np.all(np.cumsum(theta_sorted) <= np.cumsum(eta_sorted) + 1e-12))


# ---------------------------------------------------------------------------
# Simplex check
# ---------------------------------------------------------------------------

def simplex_check(theta, tol=1e-10):
    """
    Return True if theta lies in the standard simplex Delta_n:
      theta_i >= 0  for all i, and sum(theta) == 1.

    Parameters
    ----------
    theta : array-like
    tol   : float — tolerance for non-negativity and sum constraint.

    Returns
    -------
    bool
    """
    theta = np.asarray(theta, dtype=float)
    return bool(np.all(theta >= -tol) and np.isclose(np.sum(theta), 1.0, atol=tol))
