"""
Restricted Hartree-Fock via Geometric Direct Minimization (GDM): rather
than diagonalizing the Fock matrix each cycle (as RHF_DIIS.py does) or
taking a full Newton step on the orbital-rotation Hessian (as SORHF.py
does), GDM treats the HF energy as a function of the orbital-rotation
parameters directly and minimizes it with a quasi-Newton method (L-BFGS)
under a line search that enforces the strong Wolfe conditions. Every
accepted step satisfies the Armijo sufficient-decrease condition, so the
energy provably cannot increase between iterations -- unlike DIIS, which
has no energy-based acceptance test at all and can, from a bad enough
starting guess, let the energy swing by several Hartree before
recovering (see e.g. F-/aug-cc-pVDZ from a core guess) or even converge
confidently to the wrong stationary point (seen on UHF O2- superoxide,
not reproduced here since this file is RHF-only).

References:
- [Van Voorhis:2002] T. Van Voorhis & M. Head-Gordon, "A geometric
  approach to direct minimization," Mol. Phys. 100, 1713 (2002)
- RHF equations & algorithms from [Szabo:1996]
- Orbital rotation parameterization (exponential map, truncated Taylor
  expansion + Schmidt orthogonalization) from [Helgaker:2000], same
  convention `rotate_orbitals()` in helper_HF.py and SORHF.py already use
- L-BFGS two-loop recursion and strong Wolfe line search from
  [Nocedal:2006] (see lbfgs.py / linesearch.py)

Implementation note -- this is the one piece of GDM that isn't just
"plug the orbital-rotation gradient into an off-the-shelf L-BFGS": each
GDM step rotates the orbitals *relative to the current point*, so the
(s, y) pairs L-BFGS stores are tangent vectors at a different point every
iteration. Reusing them with ordinary Euclidean dot products (as plain
L-BFGS does) silently assumes they share one frame, which they don't --
for a step of the size GDM actually takes, skipping this correction gives
an error comparable to the vector's own norm, not a small one. lbfgs.py's
`transport`/`transport_pairs` fix this by conjugating every stored pair
into the new frame (via the orthogonal-group adjoint action) before
reuse; see that file's docstring for the full explanation.

On a plain core guess, GDM needs more iterations than DIIS to converge
(water/cc-pVDZ: ~90 vs. ~12) -- it is not being proposed as a faster
replacement for the easy case. The motivation in psi4/psi4#2214 is
robustness: a fallback that cannot diverge or lock onto the wrong
stationary point when DIIS struggles.
"""

__authors__ = "Salmon-Benedict"
__credits__ = ["Salmon-Benedict", "Daniel G. A. Smith"]

__copyright__ = "(c) 2014-2018, The Psi4NumPy Developers"
__license__ = "BSD-3-Clause"
__date__ = "2026-11-28"

import time
import numpy as np
np.set_printoptions(precision=5, linewidth=200, suppress=True)
from helper_HF import helper_HF, rotate_orbitals
from lbfgs import LBFGSHistory, transport
from linesearch import strong_wolfe
import psi4

# Memory for Psi4 in GB
psi4.set_memory('2 GB')
psi4.core.set_output_file('output.dat', False)

mol = psi4.geometry("""
O
H 1 1.1
H 1 1.1 2 104
symmetry c1
""")

psi4.set_options({'basis': 'cc-pvdz',
                   'scf_type': 'df',
                   'guess': 'core',
                   'e_convergence': 1e-10,
                   'd_convergence': 1e-10})

# Set defaults
maxiter = 250
E_conv = 1e-10
D_conv = 2e-8
history_size = 15

hf = helper_HF(mol, scf_type='DF', guess='CORE')
ndocc = hf.ndocc
nvirt = hf.nvirt

print('\nNumber of occupied orbitals: %d' % ndocc)
print('Number of basis functions: %d' % (ndocc + nvirt))

history = LBFGSHistory(history_size=history_size)


def orbital_gradient(moF):
    # dE/dx_ia = 4 * F_ia -- same convention SORHF.py's gn = -4 *
    # moF[:ndocc, ndocc:] uses (negated there into a descent direction;
    # kept as the true, non-negated gradient here for standard L-BFGS
    # notation).
    return (4 * moF[:ndocc, ndocc:]).ravel()


def eval_at(C0, d, alpha):
    """Rotate from C0 by alpha*d, rebuild the Fock matrix there, and
    return (E, grad_flat). Leaves hf's state set to this point."""
    C_trial = rotate_orbitals(C0, alpha * d)
    hf.set_Cleft(C_trial)
    F = hf.build_fock()
    E = hf.compute_hf_energy()
    moF = hf.Ca.T.dot(F).dot(hf.Ca)
    return E, orbital_gradient(moF)


print('\nStart SCF iterations:\n')
t = time.time()
Eold = 0.0

# Prime the loop with E/grad at the initial guess
F = hf.build_fock()
E = hf.compute_hf_energy()
moF = hf.Ca.T.dot(F).dot(hf.Ca)
grad_flat = orbital_gradient(moF)

for SCF_ITER in range(1, maxiter + 1):
    grad = grad_flat.reshape(ndocc, nvirt)
    grms = np.sqrt(np.mean(grad ** 2))

    print('GDM Iteration %3d: Energy = %4.16f   dE = % 1.5E   dRMS = %1.5E'
          % (SCF_ITER, E, E - Eold, grms))
    if (abs(E - Eold) < E_conv) and (grms < D_conv):
        break
    Eold = E

    # Diagonal preconditioner from the current orbital-energy gaps -- the
    # diagonal of the exact orbital Hessian SORHF.py builds in full
    # (Biajb).
    eps = np.diag(moF)
    h0 = 4 * (eps[ndocc:][None, :] - eps[:ndocc][:, None])
    h0 = np.maximum(h0, 0.02)
    h0inv_diag = (1.0 / h0).ravel()

    r = history.direction(grad_flat, h0inv_diag)
    d_flat = -r
    d = d_flat.reshape(ndocc, nvirt)

    # Cap the rotation step size ([Van Voorhis:2002] reports ||s||_inf <= 0.5)
    step_cap = 0.5
    dmax = np.max(np.abs(d))
    if dmax > step_cap:
        d = d * (step_cap / dmax)
        d_flat = d.ravel()

    grad_before = grad_flat  # the gradient at C0, before this step
    C0 = hf.Ca.copy()
    dirderiv0 = np.dot(grad_flat, d_flat)
    if dirderiv0 >= 0:
        # L-BFGS direction isn't a descent direction (can happen after a
        # bad curvature pair); fall back to preconditioned steepest
        # descent for this step only.
        d_flat = -grad_flat * h0inv_diag
        d = d_flat.reshape(ndocc, nvirt)
        dirderiv0 = np.dot(grad_flat, d_flat)

    alpha, E, grad_flat = strong_wolfe(
        eval_fn=lambda a: eval_at(C0, d, a),
        dirderiv_fn=lambda g: np.dot(g, d_flat),
        E0=E, dirderiv0=dirderiv0)
    moF = hf.Ca.T.dot(hf.F).dot(hf.Ca)

    # GDM's rotation is defined relative to the *current* orbitals every
    # iteration, so the history vectors need transporting into the new
    # local frame before reuse -- see lbfgs.py's docstring and the module
    # docstring above.
    U = C0.T.dot(hf.Ca)
    history.transport_pairs(lambda v: transport(v, U, ndocc, nvirt))
    s_new = transport((alpha * d).ravel(), U, ndocc, nvirt)
    grad_before_transported = transport(grad_before, U, ndocc, nvirt)
    history.add(s_new, grad_flat - grad_before_transported)

    if SCF_ITER == maxiter:
        psi4.core.clean()
        raise Exception("Maximum number of SCF cycles exceeded.")

print('Total time taken for SCF iterations: %.3f seconds \n' % (time.time() - t))

print('Final SCF energy:     %.8f hartree' % E)

# Compare to Psi4
SCF_E_psi = psi4.energy('SCF')
psi4.compare_values(SCF_E_psi, E, 6, 'SCF Energy')
