"""JAX (differentiable-in-coordinates) versions of the P1 operators.

These are the DTO side: we assemble the discrete objective as a function of node
coordinates V and let jax.grad produce the discrete gradient/adjoint.
"""

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def _tri(V, F):
    p0, p1, p2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    if V.shape[1] == 2:
        z = jnp.zeros((F.shape[0], 1))
        p0, p1, p2 = (jnp.concatenate([p, z], 1) for p in (p0, p1, p2))
    n = jnp.cross(p1 - p0, p2 - p0)
    area2 = jnp.linalg.norm(n, axis=1)
    return (p0, p1, p2), area2


def area(V, F):
    """Total surface area (Example A objective)."""
    _, area2 = _tri(V, F)
    return 0.5 * jnp.sum(area2)


def mass(V, F, n):
    _, area2 = _tri(V, F)
    A = 0.5 * area2
    loc = jnp.array([[2., 1., 1.], [1., 2., 1.], [1., 1., 2.]]) / 12.0
    M = jnp.zeros((n, n))
    for a in range(3):
        for b in range(3):
            M = M.at[F[:, a], F[:, b]].add(loc[a, b] * A)
    return M


def stiffness(V, F, n):
    (p0, p1, p2), area2 = _tri(V, F)
    pts = [p0, p1, p2]
    S = jnp.zeros((n, n))
    for c in range(3):
        a, b = (c + 1) % 3, (c + 2) % 3
        cot = jnp.sum((pts[a] - pts[c]) * (pts[b] - pts[c]), axis=1) / area2
        w = 0.5 * cot
        S = S.at[F[:, a], F[:, b]].add(-w).at[F[:, b], F[:, a]].add(-w)
        S = S.at[F[:, a], F[:, a]].add(w).at[F[:, b], F[:, b]].add(w)
    return S


def thermal_compliance(V, F, f, free):
    """Solve -div grad u = f (u=0 on boundary), return compliance f^T M u.

    Differentiating this wrt V IS the discrete adjoint (compliance is
    self-adjoint, p = u).
    """
    n = V.shape[0]
    M = mass(V, F, n)
    S = stiffness(V, F, n)
    rhs = (M @ f)[free]
    u_free = jnp.linalg.solve(S[jnp.ix_(free, free)], rhs)
    u = jnp.zeros(n).at[free].set(u_free)
    return f @ (M @ u), u
