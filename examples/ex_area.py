"""Example A -- geometric shape derivative on a hemisphere shell.

Objective J = surface area.
  DTO : g = d(area)/dV via JAX  -> a noisy, mesh-dependent *covector*
  OTD : J'(Omega) = int_dOmega H (theta.n) ds, so the field is v_Omega n = H n,
        with H = 2 on the unit sphere -> smooth, mesh-independent *vector*.
The Riesz map A^-1 g (A = M, or alpha^2 S + M) turns the covector into a vector
and recovers / smooths the OTD field. Writes figures/area_*.png.
"""

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import jax
import matplotlib.pyplot as plt
import pyvista as pv

from shapeopt import mesh, fem, jfem
from shapeopt.riesz import riesz

pv.OFF_SCREEN = True

V, F = mesh.hemisphere(nsub=4, jitter=0.008)
M, S = fem.mass(V, F), fem.stiffness(V, F)

# --- figure 0: the mesh itself --------------------------------------------
_faces0 = np.hstack([np.full((len(F), 1), 3), F]).ravel()
_p = pv.Plotter(off_screen=True, window_size=(700, 600))
_p.add_mesh(pv.PolyData(V, _faces0), color="lightsteelblue",
            show_edges=True, edge_color="midnightblue", line_width=0.8)
_p.camera_position = [(2.4, -2.4, 1.7), (0, 0, 0.35), (0, 0, 1)]
_p.add_text(f"{len(V)} nodes, {len(F)} triangles", font_size=10)
_p.screenshot("figures/hemisphere_mesh.png")
print("wrote figures/hemisphere_mesh.png")
nrm = fem.node_normals(V, F)
A = fem.node_areas(V, F)
interior = V[:, 2] > 0.1             # drop rim band (open-boundary effects)

# --- DTO covector and OTD ground-truth field -------------------------------
g = np.asarray(jax.grad(jfem.area)(V, F))          # covector  dArea/dV  ( = S @ V)
truth = 2.0 * nrm                                  # v_Omega n = H n, H = 2

fields = {
    "raw g (covector)":       g,
    "L2 lumped  g/A":         g / A[:, None],
    "L2 consistent  M^-1 g":  riesz(g, M, S, 0.0),
    "H1  a=0.05":             riesz(g, M, S, 0.05),
    "H1  a=0.2":              riesz(g, M, S, 0.2),
    "OTD truth  H n":         truth,
}


def roughness(x):  # Dirichlet seminorm sqrt(x^T S x), summed over components
    return float(np.sqrt(sum(x[:, k] @ (S @ x[:, k]) for k in range(3))))


def rel_err(x):    # direction+magnitude error vs analytic field, interior only
    return float(np.linalg.norm((x - truth)[interior]) / np.linalg.norm(truth[interior]))


print(f"{'field':18s}  rel_err(interior)   roughness")
for name, x in fields.items():
    print(f"{name:18s}  {rel_err(x):12.3e}   {roughness(x):10.3e}")

# --- figure 1: glyph panels -------------------------------------------------
faces = np.hstack([np.full((len(F), 1), 3), F]).ravel()
cam = [(2.6, -2.6, 1.7), (0, 0, 0.35), (0, 0, 1)]
pl = pv.Plotter(shape=(2, 3), off_screen=True, window_size=(1500, 1000))
for k, (name, x) in enumerate(fields.items()):
    pl.subplot(k // 3, k % 3)
    surf = pv.PolyData(V, faces)
    xd = x.copy()
    xd[~interior] = 0.0                                  # hide rim/open-boundary
    nv = xd / (np.linalg.norm(xd, axis=1).max() + 1e-30) # per-panel scale
    surf["vec"], surf["mag"] = nv, np.linalg.norm(nv, axis=1)
    pl.add_mesh(surf, color="lightgray", opacity=0.55, show_edges=True,
                edge_color="gray", line_width=0.3)
    pl.add_mesh(surf.glyph(orient="vec", scale="mag", factor=0.28),
                scalars="GlyphVector", cmap="viridis", show_scalar_bar=False)
    mx = float(np.linalg.norm(x[interior], axis=1).max())
    e = rel_err(x)
    pl.add_text(f"{name}\nmax|.|={mx:.2g}  err={e:.2g}", font_size=8)
    pl.camera_position = cam
    pl.reset_camera_clipping_range()
pl.screenshot("figures/area_fields.png")
print("wrote figures/area_fields.png")

# --- figure 2: alpha sweep --------------------------------------------------
alphas = np.geomspace(1e-3, 1.0, 24)
errs = [rel_err(riesz(g, M, S, a)) for a in alphas]
roughs = [roughness(riesz(g, M, S, a)) for a in alphas]

fig, ax1 = plt.subplots(figsize=(6, 4))
ax2 = ax1.twinx()
ax1.semilogx(alphas, errs, "o-", color="C0", label="rel. error to H n")
ax2.loglog(alphas, roughs, "s-", color="C1", label="roughness sqrt(x^T S x)")
ax1.axhline(rel_err(g), ls="--", color="C0", alpha=.4)
ax2.axhline(roughness(g), ls="--", color="C1", alpha=.4)
ax1.set_xlabel("alpha (H1 smoothing length)")
ax1.set_ylabel("rel. error to analytic field", color="C0")
ax2.set_ylabel("roughness (Dirichlet seminorm)", color="C1")
ax1.set_title("Hemisphere area: fidelity vs smoothness\n(dashed = raw covector g)")
fig.tight_layout()
fig.savefig("figures/area_sweep.png", dpi=130)
print("wrote figures/area_sweep.png")
