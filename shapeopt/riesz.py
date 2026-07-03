"""Riesz map: turn a gradient *covector* g into a gradient *vector* A^-1 g.

A = M           -> L2 inner product (de-lumps the raw nodal sensitivity)
A = alpha^2 S+M -> H1 inner product (Helmholtz / screened-Poisson smoothing)

This is the discrete face of the Hilbertian regularization in NOTES.md:
the same operation regularizes the gradient *and* maps it to a vector.
"""

import numpy as np
import scipy.sparse.linalg as spla


def riesz(g, M, S, alpha=0.0):
    """Solve (alpha^2 S + M) x = g column-wise. alpha=0 gives the L2 map M^-1 g."""
    A = M if alpha == 0.0 else (alpha ** 2) * S + M
    g = np.asarray(g)
    if g.ndim == 1:
        return spla.spsolve(A.tocsc(), g)
    return np.column_stack([spla.spsolve(A.tocsc(), g[:, k]) for k in range(g.shape[1])])
