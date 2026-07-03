"""P1 finite-element operators on a triangle mesh.

Coords may be 2D (planar solid) or 3D (surface/shell); every routine works for
both. Returns scipy sparse matrices so the same code serves the disk Poisson
problem and the hemisphere Laplace-Beltrami / geometry.
"""

import numpy as np
import scipy.sparse as sp


def _tri_geom(V, F):
    """Per-triangle edge vectors, doubled area, and area."""
    p0, p1, p2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    if V.shape[1] == 2:  # embed planar coords in 3D for cross products
        z = np.zeros((len(V), 1))
        p0, p1, p2 = (np.hstack([p, z[F[:, k]]]) for k, p in enumerate((p0, p1, p2)))
    n = np.cross(p1 - p0, p2 - p0)
    area2 = np.linalg.norm(n, axis=1)          # = 2 * triangle area
    return (p0, p1, p2), n, area2, 0.5 * area2


def mass(V, F):
    """Consistent P1 mass matrix M_ij = <phi_i, phi_j>_L2."""
    _, _, _, A = _tri_geom(V, F)
    loc = np.array([[2.0, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 2.0]]) / 12.0
    rows, cols, vals = [], [], []
    for a in range(3):
        for b in range(3):
            rows.append(F[:, a]); cols.append(F[:, b]); vals.append(loc[a, b] * A)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(len(V), len(V)))


def stiffness(V, F):
    """Cotangent Laplacian S_ij = <grad phi_i, grad phi_j> (SPD up to nullspace)."""
    (p0, p1, p2), _, area2, _ = _tri_geom(V, F)
    pts = [p0, p1, p2]
    rows, cols, vals = [], [], []
    for c in range(3):  # angle at local vertex c, opposite edge (a, b)
        a, b = (c + 1) % 3, (c + 2) % 3
        e1, e2 = pts[a] - pts[c], pts[b] - pts[c]
        cot = np.sum(e1 * e2, axis=1) / area2   # cot(theta_c) = (e1.e2)/|e1 x e2|
        w = 0.5 * cot
        ia, ib = F[:, a], F[:, b]
        rows += [ia, ib, ia, ib]; cols += [ib, ia, ia, ib]; vals += [-w, -w, w, w]
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(len(V), len(V)))


def node_areas(V, F):
    """Lumped (barycentric) nodal area, i.e. diag of the lumped mass matrix."""
    _, _, _, A = _tri_geom(V, F)
    out = np.zeros(len(V))
    for a in range(3):
        np.add.at(out, F[:, a], A / 3.0)
    return out


def node_normals(V, F):
    """Area-weighted, unit-length outward node normals (3D surfaces)."""
    _, n, _, _ = _tri_geom(V, F)
    out = np.zeros((len(V), 3))
    for a in range(3):
        np.add.at(out, F[:, a], n)              # n already scales with area
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def boundary_nodes(F):
    """Indices of nodes on the mesh boundary (edges used by a single triangle)."""
    edges = {}
    for tri in F:
        for a in range(3):
            e = tuple(sorted((tri[a], tri[(a + 1) % 3])))
            edges[e] = edges.get(e, 0) + 1
    bset = set()
    for (i, j), cnt in edges.items():
        if cnt == 1:
            bset.update((i, j))
    return np.array(sorted(bset), dtype=int)
