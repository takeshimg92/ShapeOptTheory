"""Simple toy meshes: a hemisphere shell (3D) and a unit disk (2D)."""

import numpy as np
import pyvista as pv


def hemisphere(nsub=4, jitter=0.0, seed=0):
    """Unit upper hemisphere as (V[n,3], F[m,3]) from a subdivided icosphere.

    Clipping at z=0 gives a clean rim (vertices are snapped onto the unit
    equator so every node lies exactly on the unit sphere -> mean curvature
    H = 2 is exact). `jitter` slides interior nodes tangentially (and we
    renormalise) to make the triangulation irregular without leaving the
    sphere, exposing the mesh-dependence of the raw DTO gradient.
    """
    s = pv.Icosphere(nsub=nsub).clip(
        normal=(0, 0, 1), origin=(0, 0, 0), invert=False
    ).extract_surface().triangulate().clean()
    V = np.asarray(s.points, float)
    F = s.faces.reshape(-1, 4)[:, 1:]
    rim = np.abs(V[:, 2]) < 1e-6                    # snap rim onto unit circle
    V[rim, 2] = 0.0
    V[rim, :2] /= np.linalg.norm(V[rim, :2], axis=1, keepdims=True)
    if jitter:
        rng = np.random.default_rng(seed)
        interior = ~rim
        V[interior] += jitter * rng.standard_normal(V[interior].shape)
        V[interior] /= np.linalg.norm(V[interior], axis=1, keepdims=True)
    return V, F


def disk(n_boundary=80, n_interior=900, seed=0):
    """Unit disk as (V[n,2], F[m,3]) via Delaunay; outer ring is the boundary."""
    from scipy.spatial import Delaunay

    rng = np.random.default_rng(seed)
    ang = np.linspace(0, 2 * np.pi, n_boundary, endpoint=False)
    ring = np.column_stack([np.cos(ang), np.sin(ang)])
    # rejection-sample interior points strictly inside the circle
    pts = rng.uniform(-1, 1, (3 * n_interior, 2))
    pts = pts[np.linalg.norm(pts, axis=1) < 0.985][:n_interior]
    V = np.vstack([ring, pts])
    F = Delaunay(V).simplices
    return V, F
