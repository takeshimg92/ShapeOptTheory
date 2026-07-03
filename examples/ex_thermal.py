"""Example B -- thermal compliance shape derivative on a 2D disk.

PDE   : -div(grad u) = f in Omega,  u = 0 on dOmega.   Take f = 1.
Objective J(Omega) = compliance = int f u = f^T M u  (self-adjoint, p = u).

OTD truth.  On the unit disk, u = (1 - r^2)/4 so du/dn|_{r=1} = -1/2 and the
classical Hadamard formula  J'(Omega)(theta) = (du/dn)^2 int_{dOmega} theta . n
gives a *constant* boundary density  v_Omega = +1/4  (closed form, sign-checked
against J(R) = pi R^4 / 8  =>  J'(R) = pi R^3 / 2).

DTO.  g = d/dV [ f^T M(V) u(V) ] via jax.grad through the linear solve;
AD-through-solve IS the discrete adjoint (here p = u, so it just IS u).

Two distinct Riesz maps from NOTES:

  - Boundary L2:  g_i / arclength_i  on the rim
    Recovers the *density* v_Omega directly. Best L2 estimate of v_Omega.

  - Volume H1:    (alpha^2 S + M)^-1 g  on the whole disk
    Solves the Hilbertian-extension PDE  -alpha^2 dDelta(theta) + theta = 0  with
    a Robin condition encoding v_Omega.  Produces the smooth volume deformation
    field actually used to evolve the shape.  alpha = 0 reduces to L2(M) which
    is ill-conditioned for a boundary-supported g (de-lumping ringing).
"""

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import scipy.sparse.linalg as spla

from shapeopt import mesh, fem, jfem
from shapeopt.riesz import riesz


V, F = mesh.disk(n_boundary=120, n_interior=900, seed=1)
n = len(V)
bnd = fem.boundary_nodes(F)
free = np.setdiff1d(np.arange(n), bnd)
f = np.ones(n)
n_out = V / np.linalg.norm(V, axis=1, keepdims=True)        # outward 2D normal

# nodal arclength on the rim (lumped boundary mass): order rim by angle, sum
# half-lengths of incident rim edges.
ang = np.arctan2(V[bnd, 1], V[bnd, 0])
order = np.argsort(ang)
rim = bnd[order]                                            # rim nodes CCW
edge_len = np.linalg.norm(V[rim] - V[np.roll(rim, -1)], axis=1)
arclen = 0.5 * (edge_len + np.roll(edge_len, 1))            # lumped, per node

# --- figure 0: the mesh itself --------------------------------------------
_tri0 = mtri.Triangulation(V[:, 0], V[:, 1], F)
_fig0, _ax0 = plt.subplots(figsize=(5.2, 5.2))
_ax0.triplot(_tri0, color="midnightblue", lw=0.4)
_ax0.plot(V[bnd, 0], V[bnd, 1], "o", color="red", ms=3, label="boundary")
_ax0.set_aspect("equal"); _ax0.axis("off")
_ax0.set_title(f"disk mesh: {n} nodes, {len(F)} triangles  (rim in red)")
_ax0.legend(loc="lower right", fontsize=9)
_fig0.savefig("figures/disk_mesh.png", dpi=140, bbox_inches="tight")
print("wrote figures/disk_mesh.png")

# --- forward solve, sanity check against u = (1 - r^2)/4 -------------------
M_np, S_np = fem.mass(V, F), fem.stiffness(V, F)
u = np.zeros(n)
u[free] = spla.spsolve(S_np[np.ix_(free, free)].tocsc(), (M_np @ f)[free])
r = np.linalg.norm(V, axis=1)
print(f"forward u  max err vs (1-r^2)/4 = {np.abs(u-(1-r**2)/4).max():.3e}")

# --- DTO: discrete adjoint via jax.grad through the solve ------------------
Fj, fj, freej = jnp.asarray(F), jnp.asarray(f), jnp.asarray(free)


def J(Vj):
    val, _ = jfem.thermal_compliance(Vj, Fj, fj, freej)
    return val


g = np.asarray(jax.grad(J)(jnp.asarray(V)))                # (n, 2) covector

# AD <-> central FD spot-check
print("AD vs central FD on 3 random nodes:")
rng = np.random.default_rng(0)
for idx in rng.choice(n, 3, replace=False):
    h = 1e-5
    Vp, Vm = V.copy(), V.copy(); Vp[idx, 0] += h; Vm[idx, 0] -= h
    fd = (float(J(jnp.asarray(Vp))) - float(J(jnp.asarray(Vm)))) / (2 * h)
    print(f"  node {idx:4d}  AD={g[idx,0]:+.3e}  FD={fd:+.3e}  "
          f"rel={abs(g[idx,0]-fd)/(abs(fd)+1e-30):.1e}")

# boundary-supported check
print(f"||g|| median:  interior={np.median(np.linalg.norm(g[free],axis=1)):.2e}  "
      f"rim={np.median(np.linalg.norm(g[bnd],axis=1)):.2e}  "
      f"(Hadamard: shape derivative lives on the boundary)")

# --- (1) Boundary L2 Riesz: recover the density v_Omega = +1/4 ------------
density = (g[rim] * n_out[rim]).sum(1) / arclen             # (n_rim,) ~ v_Omega
print(f"boundary L2  mean v_Omega = {density.mean():+.4f}   (analytic +0.2500)")

# --- (2) Volume H1 Riesz: the deformation field theta over the disk --------
theta_L2 = riesz(g, M_np, S_np, 0.0)
theta_H1_s = riesz(g, M_np, S_np, 0.04)
theta_H1_l = riesz(g, M_np, S_np, 0.2)

# --- figure 1: u contour + volume deformation fields (whole disk) ----------
tri = mtri.Triangulation(V[:, 0], V[:, 1], F)
panels = [("raw g (covector)", g),
          ("L2  (a^2 S + M)^-1 g,  a=0", theta_L2),
          ("H1  a=0.04", theta_H1_s),
          ("H1  a=0.2", theta_H1_l)]
fig, axes = plt.subplots(1, 4, figsize=(18, 5.5))
for ax, (name, x) in zip(axes, panels):
    c = ax.tripcolor(tri, u, cmap="magma", shading="gouraud")
    ax.triplot(tri, color="white", lw=0.15, alpha=0.4)
    # boundary glyphs (cyan): always shown, per-panel-scaled
    sb = 0.18 / (np.linalg.norm(x[bnd], axis=1).max() + 1e-30)
    ax.quiver(V[bnd, 0], V[bnd, 1], x[bnd, 0] * sb, x[bnd, 1] * sb,
              color="cyan", scale=1, angles="xy", scale_units="xy", width=0.006)
    # interior glyphs (yellow): scaled by *boundary* max so we see how much
    # of the gradient leaks/extends into the volume relative to the rim
    si = 0.18 / (np.linalg.norm(x[bnd], axis=1).max() + 1e-30)
    sub = free[::5]
    ax.quiver(V[sub, 0], V[sub, 1], x[sub, 0] * si, x[sub, 1] * si,
              color="yellow", scale=1, angles="xy", scale_units="xy", width=0.005)
    ax.set_aspect("equal"); ax.set_title(name, fontsize=11); ax.axis("off")
fig.colorbar(c, ax=axes, shrink=0.7, label="u")
fig.suptitle("Disk thermal compliance: u and the volume deformation field "
             "(alpha^2 S + M)^-1 g")
fig.savefig("figures/thermal_fields.png", dpi=140, bbox_inches="tight")
print("wrote figures/thermal_fields.png")

# --- figure 2: boundary density (= boundary L2 Riesz) vs analytic ----------
fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))
theta_deg = np.degrees(ang[order])

ax1.axhline(0.25, color="k", ls="--", lw=1.2, label="OTD truth  v_Omega = +1/4")
ax1.plot(theta_deg, density, "o-", ms=3, lw=1.0, color="C2",
         label="boundary L2  g / arclength")
ax1.set_xlabel("angle around rim (deg)")
ax1.set_ylabel("v_Omega  (boundary density)")
ax1.set_title("Boundary L2 Riesz recovers the shape-derivative density")
ax1.legend(fontsize=9); ax1.grid(alpha=.3)

# Right panel: shape (after per-curve normalisation) of the volume Riesz
# boundary trace vs alpha.  Normalisation removes the alpha-dependent scaling
# inherent to the Hilbertian extension, so we compare *uniformity*.
ax2.axhline(1.0, color="k", ls="--", lw=1.2, label="analytic (constant)")
for a, col in [(0.0, "C0"), (0.02, "C1"), (0.05, "C3"), (0.2, "C4")]:
    x = riesz(g, M_np, S_np, a)
    trace = (x[rim] * n_out[rim]).sum(1)
    ax2.plot(theta_deg, trace / np.mean(np.abs(trace)),
             label=f"vol Riesz  a={a}", lw=1.2, color=col)
ax2.set_xlabel("angle around rim (deg)")
ax2.set_ylabel("(theta . n) / mean|theta . n|")
ax2.set_title("Volume H1 Riesz trace -- shape vs analytic constant")
ax2.set_ylim(-2, 4); ax2.legend(fontsize=9); ax2.grid(alpha=.3)

fig2.tight_layout(); fig2.savefig("figures/thermal_sweep.png", dpi=140)
print("wrote figures/thermal_sweep.png")
