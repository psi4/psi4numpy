"""
Minimal preconditioned limited-memory BFGS (two-loop recursion), for use
by GDM_RHF.py.

References:
- L-BFGS two-loop recursion from [Nocedal:2006] Algorithm 7.4

Not fully generic: GDM_RHF.py's orbital-rotation parameters don't live in
one fixed Euclidean space across iterations. Each GDM step is defined as a
rotation *relative to the current orbitals*, so the occ-virt-block vectors
this module stores are tangent vectors at a *different point* every
iteration -- naively combining them with ordinary dot products (as plain
L-BFGS does) silently assumes they live in a common frame, which they
don't. `transport_pairs` below fixes that by conjugating every stored pair
by the actual rotation taken, moving it into the new point's local frame
before it's reused. For a step of the size GDM actually takes, skipping
this transport gives a vector whose discrepancy from the correctly-
transported one is comparable to the vector's own norm, not a small
correction -- so this isn't optional bookkeeping.
"""

__authors__ = "Salmon-Benedict"
__credits__ = ["Salmon-Benedict"]

__copyright__ = "(c) 2014-2018, The Psi4NumPy Developers"
__license__ = "BSD-3-Clause"
__date__ = "2026-11-28"

import numpy as np


def _embed_antisym(block, ndocc, nvirt):
    nbf = ndocc + nvirt
    full = np.zeros((nbf, nbf))
    full[:ndocc, ndocc:] = block
    full[ndocc:, :ndocc] = -block.T
    return full


def transport(v_flat, U, ndocc, nvirt):
    """
    Move a flattened occ-virt-block tangent vector from the local frame at
    the old point to the local frame at the new point, where U = C_old.T
    @ C_new is the exact orthogonal rotation actually taken. This is the
    adjoint/conjugation transport for the orthogonal group, Ad_{U^-1}(V) =
    U.T @ V @ U, restricted back to the occ-virt block afterward.

    The occ-occ and virt-virt blocks that conjugation mixes into are
    dropped, not approximated away: for a single RHF determinant, rotating
    the occupied orbitals among themselves (or the virtuals among
    themselves) leaves the density matrix, and therefore the energy,
    exactly unchanged. Those components are gauge freedom, not physically
    meaningful tangent directions, so discarding them is exact for this
    problem, not an extra approximation on top of the transport itself.
    """
    V = _embed_antisym(v_flat.reshape(ndocc, nvirt), ndocc, nvirt)
    Vt = U.T.dot(V).dot(U)
    return Vt[:ndocc, ndocc:].ravel()


class LBFGSHistory(object):
    def __init__(self, history_size=15):
        self.history_size = history_size
        self.s = []  # steps:     s_k = x_{k+1} - x_k
        self.y = []  # grad diffs: y_k = grad_{k+1} - grad_k

    def transport_pairs(self, transport_fn):
        """Transport every stored (s, y) pair into the new point's local
        frame. Call this once per iteration, BEFORE adding that iteration's
        own new pair (which is already correctly expressed in the new
        frame). `transport_fn(v_flat) -> transported v_flat` does the actual
        work -- for GDM_RHF.py's single occ-virt block it's `lambda v:
        transport(v, U, ndocc, nvirt)`.

        Re-validates curvature after transporting: a pair can pass the
        y.s > 0 check at add() time and still have its curvature degrade
        below threshold after enough repeated conjugations accrue floating-
        point error (observed in practice -- a pair's curvature drifted to
        ~0 after many transports, blowing up 1/(y.s) in direction() into
        inf/NaN). Since NaN <= threshold is False in IEEE754, a corrupted
        pair would otherwise slip straight past add()'s own check too and
        silently poison every later step."""
        s_new, y_new = [], []
        for s, y in zip(self.s, self.y):
            s_t = transport_fn(s)
            y_t = transport_fn(y)
            sy = np.dot(y_t, s_t)
            if np.isfinite(sy) and sy > 1e-10:
                s_new.append(s_t)
                y_new.append(y_t)
        self.s, self.y = s_new, y_new

    def add(self, s, y):
        """Store a (s, y) pair, skipping it if the curvature condition
        y.s > 0 fails (keeps the implied Hessian approximation positive
        definite) or either vector is non-finite; drops the oldest pair
        once history_size is exceeded."""
        sy = np.dot(y, s)
        if not (np.isfinite(sy) and sy > 1e-10):
            return
        self.s.append(s)
        self.y.append(y)
        if len(self.s) > self.history_size:
            self.s.pop(0)
            self.y.pop(0)

    def direction(self, grad, h0inv_diag):
        """
        Two-loop recursion. Returns r such that r ~= H_k^{-1} @ grad, where
        H_k is the L-BFGS approximation to the Hessian seeded with the
        variable diagonal preconditioner h0inv_diag = diag(H_0^{-1}).
        The caller takes the descent step as -r (this function does not
        negate -- it mirrors the textbook recursion exactly).
        """
        q = grad.copy()
        m = len(self.s)
        alpha = np.zeros(m)
        rho = np.zeros(m)

        for i in reversed(range(m)):
            rho[i] = 1.0 / np.dot(self.y[i], self.s[i])
            alpha[i] = rho[i] * np.dot(self.s[i], q)
            q = q - alpha[i] * self.y[i]

        r = h0inv_diag * q

        for i in range(m):
            beta = rho[i] * np.dot(self.y[i], r)
            r = r + (alpha[i] - beta) * self.s[i]

        return r
