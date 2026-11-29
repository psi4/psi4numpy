"""
Strong Wolfe line search (bracketing + bisection zoom), for use by
GDM_RHF.py.

References:
- Algorithm from [Nocedal:2006] Sec. 3.5 (Algorithms 3.5/3.6), simplified
  to bisection in the zoom phase rather than cubic/quadratic
  interpolation, which is easier to get right and is fine given how cheap
  a RHF Fock build is for the molecule sizes this script targets.

Why a full Wolfe line search rather than plain backtracking: a
backtracking-Armijo-only line search (sufficient decrease, no curvature
check) converges the energy smoothly but leaves the orbital-gradient RMS
plateaued orders of magnitude above the requested d_conv even while dE
keeps shrinking -- the classic symptom of L-BFGS curvature pairs that
satisfy y.s > 0 "by accident" (any small enough step into a locally-
convex bowl has positive curvature) but don't actually satisfy the Wolfe
curvature condition, so the BFGS Hessian approximation never converges to
the true one and superlinear convergence never kicks in. Enforcing the
curvature condition directly is the textbook fix.
"""

__authors__ = "Salmon-Benedict"
__credits__ = ["Salmon-Benedict"]

__copyright__ = "(c) 2014-2018, The Psi4NumPy Developers"
__license__ = "BSD-3-Clause"
__date__ = "2026-11-28"

import numpy as np


def strong_wolfe(eval_fn, dirderiv_fn, E0, dirderiv0,
                  c1=1e-4, c2=0.9, alpha_max=4.0, max_iter=20):
    """
    Parameters
    ----------
    eval_fn : callable(alpha) -> (E, grad_flat)
        Evaluates the energy and flattened gradient at step size alpha
        along the fixed search direction (mutates whatever state the
        caller is tracking, e.g. the current orbitals).
    dirderiv_fn : callable(grad_flat) -> float
        Projects a gradient onto the search direction.
    E0, dirderiv0 : float
        Energy and directional derivative at alpha = 0.
    c1, c2 : float
        Armijo and curvature constants (0 < c1 < c2 < 1).

    Returns
    -------
    alpha, E, grad_flat : the accepted step and the energy/gradient there.
    """
    alpha_prev = 0.0
    E_prev = E0

    alpha = 1.0
    for i in range(max_iter):
        E_a, grad_a = eval_fn(alpha)
        dirderiv_a = dirderiv_fn(grad_a)

        if (E_a > E0 + c1 * alpha * dirderiv0) or (i > 0 and E_a >= E_prev):
            return _zoom(eval_fn, dirderiv_fn, E0, dirderiv0,
                         alpha_prev, E_prev, alpha, c1, c2, max_iter)

        if abs(dirderiv_a) <= -c2 * dirderiv0:
            return alpha, E_a, grad_a

        if dirderiv_a >= 0:
            return _zoom(eval_fn, dirderiv_fn, E0, dirderiv0,
                         alpha, E_a, alpha_prev, c1, c2, max_iter)

        alpha_prev, E_prev = alpha, E_a
        alpha = min(2 * alpha, alpha_max)

    return alpha, E_a, grad_a


def _zoom(eval_fn, dirderiv_fn, E0, dirderiv0, lo, E_lo, hi, c1, c2, max_iter):
    E_a, grad_a, alpha = E_lo, None, lo
    for _ in range(max_iter):
        alpha = 0.5 * (lo + hi)
        E_a, grad_a = eval_fn(alpha)
        dirderiv_a = dirderiv_fn(grad_a)

        if (E_a > E0 + c1 * alpha * dirderiv0) or (E_a >= E_lo):
            hi = alpha
        else:
            if abs(dirderiv_a) <= -c2 * dirderiv0:
                return alpha, E_a, grad_a
            if dirderiv_a * (hi - lo) >= 0:
                hi = lo
            lo, E_lo = alpha, E_a

        if abs(hi - lo) < 1e-14:
            break

    return alpha, E_a, grad_a
