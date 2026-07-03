# Toy experiments: DTO vs OTD shape derivatives

`NOTES.md` argues that

1. shape optimization by **discretize-then-optimize (DTO)** and **optimize-then-discretize (OTD)** do not, in general, commute;
2. the raw AD / adjoint gradient is a **covector** $\mathbf g$, not a vector — to use it as a deformation field it must be mapped through a metric, $\operatorname{grad}J = A^{-1}\mathbf g$;
3. the choice $A=\alpha^{2}\mathbf S+\mathbf M$ (Hilbertian / Helmholtz regularization) simultaneously **maps and smooths**.

These notes describe two minimal numerical experiments that make all three points concrete and quantitative.

## Common machinery

P1 finite elements on triangles (works in 2D and on a 3D surface). For node coordinates $V\in\mathbb R^{N\times d}$ and topology $F$ we need three operators.

**Consistent mass matrix.** The exact Galerkin discretization of the L² inner product,
$$
\mathbf M_{ij} = \langle\phi_i,\phi_j\rangle_{L^2} \;=\; \int_\Omega \phi_i\phi_j\,dx,
$$
which assembles per triangle of area $A$ as
$$
\mathbf M = \frac{A}{12}\begin{bmatrix}2&1&1\\1&2&1\\1&1&2\end{bmatrix}.
$$
It is sparse but *not* diagonal: nodes that share a triangle have nonzero off-diagonal coupling.

**Lumped mass / nodal area.** A diagonal approximation obtained by row-summing the consistent mass,
$$
A_i \;=\; \mathbf M^{\text{lump}}_{ii} \;=\; \sum_j \mathbf M_{ij} \;=\; \int_\Omega \phi_i\,dx \;=\; \sum_{T\ni i} \frac{|T|}{3}.
$$
Both $\mathbf M$ and $\mathbf M^{\text{lump}}$ are valid quadratures for $\langle\cdot,\cdot\rangle_{L^2}$ and converge to the same continuous object under refinement, but they behave very differently *under inversion*: $\mathbf M^{-1}$ amplifies high-frequency (checkerboard) modes — a well-known artifact also responsible for spurious oscillations in explicit time-stepping schemes — whereas $1/A_i$ is benign. Both Riesz maps will be visible in the experiments below.

**Cotangent stiffness.** The Galerkin discretization of $\langle\nabla\phi_i,\nabla\phi_j\rangle_{L^2}$. On triangles it reduces to the classical cotangent formula
$$
\mathbf S_{ij} \;=\; -\frac{1}{2}\bigl(\cot\alpha_{ij}+\cot\beta_{ij}\bigr) \quad (i\neq j),\qquad \mathbf S_{ii} \;=\; -\sum_{j\neq i}\mathbf S_{ij},
$$
where $\alpha_{ij},\beta_{ij}$ are the two angles of the triangles opposite the edge $(i,j)$. The row-sum is zero ($\mathbf S\mathbf 1=0$); the matrix is symmetric positive semidefinite.

**The Riesz map** (`shapeopt/riesz.py`) is one linear solve:
$$
\operatorname{grad}J \;=\; (\alpha^{2}\mathbf S+\mathbf M)^{-1}\mathbf g, \qquad \alpha=0\;\Rightarrow\;\mathbf M^{-1}\mathbf g.
$$
We will also use the lumped variant $\mathbf g/A_i$, which is the cheap diagonal approximation of the L² Riesz step.

DTO autodifferentiation is done in JAX (`shapeopt/jfem.py`): exactly the same assembly, but differentiable in $V$.

---

## Example A — geometric, on a shell

**Geometry.** Upper unit hemisphere, built from a clipped icosphere with the rim snapped to the unit equator so every node sits exactly on the unit sphere; mild tangential jitter (renormalized to the sphere) makes the triangulation irregular. ~1340 nodes, ~2600 triangles.

![hemisphere mesh](figures/hemisphere_mesh.png)

**Objective.** Total surface area, $J(\Omega) = \int_{\Omega} ds$.

**DTO.** We assemble the total area in JAX as
$$
J_h(V) \;=\; \sum_T |T| \;=\; \sum_T \tfrac12\,\|\mathbf e_1\times\mathbf e_2\|,
$$
where for each triangle $T=(\mathbf p_0,\mathbf p_1,\mathbf p_2)$ the vectors $\mathbf e_1 = \mathbf p_1-\mathbf p_0$ and $\mathbf e_2 = \mathbf p_2-\mathbf p_0$ are simply two of its edges, and the cross product produces $2|T|$ together with the (oriented) face normal. Then $\mathbf g = \nabla_V J_h$ is read off by JAX.

*Derivation of the closed form for $\mathbf g$.* Vary one vertex $\mathbf x_i$ of a single triangle: a standard calculation (e.g. Meyer et al., *Discrete differential-geometry operators for triangulated 2-manifolds*) gives
$$
\frac{\partial |T|}{\partial \mathbf x_i} \;=\; \frac{1}{2}\bigl[\cot\theta_j\,(\mathbf x_i-\mathbf x_k) + \cot\theta_k\,(\mathbf x_i-\mathbf x_j)\bigr],
$$
with $\theta_j,\theta_k$ the angles of $T$ at the other two vertices. Summing over the triangles incident to node $i$ collects two cotangent contributions per neighbour edge:
$$
\mathbf g_i \;=\; \frac{\partial J_h}{\partial \mathbf x_i} \;=\; \frac{1}{2}\sum_{j\,\sim\, i} (\cot\alpha_{ij} + \cot\beta_{ij})\,(\mathbf x_i-\mathbf x_j).
$$
But this is exactly $(\mathbf S V)_i$, since by construction
$$
(\mathbf S V)_i \;=\; \sum_j \mathbf S_{ij}\,\mathbf x_j \;=\; -\sum_{j\neq i}\mathbf S_{ij}(\mathbf x_i-\mathbf x_j) \;=\; \tfrac12\sum_{j\sim i}(\cot\alpha+\cot\beta)(\mathbf x_i-\mathbf x_j).
$$
The identity $\mathbf g = \mathbf S V$ is verified numerically to $10^{-14}$. (Geometrically, $\mathbf g_i$ is the area-weighted *discrete mean-curvature normal* at node $i$, which is why dividing by the nodal area $A_i$ recovers a curvature-scaled field.)

**OTD.** Hadamard's shape derivative of area is

$$
J'(\Omega)(\boldsymbol\theta) \;=\; \int_{\partial\Omega} H \,\boldsymbol\theta\!\cdot\!\mathbf n\, ds,
$$

i.e. the boundary density is $v_\Omega = H$ (sum of principal curvatures). On the unit sphere $H=\kappa_1+\kappa_2=2$, so the analytic deformation field is the constant $\mathbf{v}_\Omega\mathbf n = 2\mathbf n$.

**Maps compared.** Raw $\mathbf g$; lumped L² ($\mathbf g/A$); consistent L² ($\mathbf M^{-1}\mathbf g$); H¹ at two values of $\alpha$; analytic truth $2\mathbf n$.

All rows except the first and the last are Riesz maps $\operatorname{grad}J = A^{-1}\mathbf g$ for different choices of the metric $A$.

| field                          | rel. err to $2\mathbf n$ (interior) | roughness $\sqrt{\mathbf x^{\top}\mathbf S\mathbf x}$ |
|--------------------------------|-------:|--------:|
| raw $\mathbf g$ (covector)      | 0.995  | 0.77    |
| L² lumped $\;\mathbf g/A_i$ (i.e. $A=\mathbf M^{\text{lump}}$)         | **0.025**  | 765 |
| L² consistent $\;\mathbf M^{-1}\mathbf g$ (i.e. $A=\mathbf M$) | 0.529  | 1709 |
| H¹ $\;(\alpha^2\mathbf S+\mathbf M)^{-1}\mathbf g,\;\alpha=0.05$  | 0.178  | 149     |
| H¹ $\;(\alpha^2\mathbf S+\mathbf M)^{-1}\mathbf g,\;\alpha=0.20$  | 0.497  | 22      |
| OTD truth $H\mathbf n$          | 0      | 7.3     |

![hemisphere fields](figures/area_fields.png)

The covector $\mathbf g$ is per-node-area-weighted (`max|·|≈0.014` per node), so its raw magnitude is tiny and uninterpretable as a deformation. The two L² maps illustrate the gulf between the "right" inner product on paper and what discrete inversion actually does:

- the *lumped* L² (just divide by $A_i$) is the discrete mean-curvature normal and gives $\approx 2\mathbf n$ to ~2% even on a perturbed mesh;
- the *consistent* L² is the textbook $\mathbf M^{-1}\mathbf g$ but is famously oscillatory — de-lumping amplifies high-frequency modes, and in the figure several arrows visibly flip *inward*.

This is the standard motivation, recalled in `NOTES.md`, for using the Hilbertian H¹ map instead. The α-sweep makes the fidelity–smoothness tradeoff explicit:

![alpha sweep on the hemisphere](figures/area_sweep.png)

The error to $H\mathbf n$ is **U-shaped** in $\alpha$ (minimum ≈ 0.04 at $\alpha\!\approx\!0.03$), while the Dirichlet roughness decreases monotonically with $\alpha$. Below the sweet spot the consistent-mass ringing dominates; above it the field is over-smoothed and biased.

---

## Example B — thermal compliance, on a solid

**Geometry.** Unit disk; 120 boundary nodes uniformly on $r=1$, ~900 random interior nodes, triangulated by Delaunay.

![disk mesh](figures/disk_mesh.png)

**Forward problem.** $-\Delta u = f$ in $\Omega$, $u=0$ on $\partial\Omega$, with $f\equiv 1$. Discretely $\mathbf S_{\text{free}}\mathbf u = (\mathbf M\mathbf f)_{\text{free}}$. The numerical $\mathbf u$ matches the analytic $$u=(1-r^{2})/4$$ to $10^{-3}$ (P1 discretization error).

**Objective.** Thermal compliance $$J(\Omega)=\int_\Omega f u\,dx = \mathbf f^{\top}\mathbf M\mathbf u$$.

**DTO (discrete adjoint via AD).** $$\mathbf g = \nabla_V \mathbf f^{\top}\mathbf M(V)\mathbf u(V)$$
 with $\mathbf u(V)$ obtained from the JAX linear solve. Differentiating *through* the solve **is** the discrete adjoint — for compliance the problem is self-adjoint ($p=u$) so no separate adjoint solve is needed; the AD machinery rediscovers this on its own. Spot-checks against central finite differences agree to $\sim 10^{-6}$.

A first prediction from `NOTES.md` is verified: $\mathbf g$ is **boundary-supported**. Numerically, $\operatorname{median}\|\mathbf g_i\|$ on the rim is $1.3\!\times\!10^{-2}$ versus $2.1\!\times\!10^{-5}$ in the interior — a ratio of $\sim 600$.

**OTD (continuous adjoint).** Céa's formal method on the compliance Lagrangian gives, for this problem,

$$
J'(\Omega)(\boldsymbol\theta) \;=\; \int_{\partial\Omega} \Bigl(\frac{\partial u}{\partial n}\Bigr)^{\!2} \boldsymbol\theta\!\cdot\!\mathbf n \,ds,
$$

so $v_\Omega = (\partial u/\partial n)^{2}$. With $\partial u/\partial n = -1/2$ on $r=1$, the analytic density is the **constant** $v_\Omega = +1/4$ (the positive sign is cross-checked against $J(R)=\pi R^{4}/8 \Rightarrow J'(R) = \pi R^{3}/2 > 0$).

### Two distinct Riesz views

The shape derivative is a *boundary* linear functional in OTD, but the DTO gradient is a *volumetric* covector with components on every node (concentrated on the rim, but volumetric in type). This means there are two natural and *complementary* Riesz reconstructions:

**(i) Boundary L²** with the 1-D arclength mass: for a rim node $i$,
$$
v_\Omega^h(i) \;=\; \frac{\mathbf g_i\!\cdot\!\mathbf n_i}{\ell_i},\qquad \ell_i = \tfrac12(|\text{edge}_{i-1}| + |\text{edge}_i|).
$$
This is the right yardstick for the **density**. Numerically it gives a mean of $+0.2494$ across the rim, against the analytic $+0.2500$ — a 0.24 % error.

**(ii) Volume H¹** $(\alpha^{2}\mathbf S+\mathbf M)^{-1}\mathbf g$ is the discretization of the Hilbertian-extension PDE from `NOTES.md`:
$$
-\alpha^{2}\Delta\boldsymbol\theta + \boldsymbol\theta = 0\ \text{in}\ \Omega,\qquad \alpha^{2}\frac{\partial\boldsymbol\theta}{\partial\mathbf n}= v_\Omega \mathbf n\ \text{on}\ \partial\Omega.
$$
It produces the smooth **volume deformation field** actually used to evolve the shape: a density on the rim, extended smoothly into the interior.

![disk fields](figures/thermal_fields.png)

In the figure, cyan arrows are rim glyphs and yellow are interior glyphs (both scaled per panel by the rim max so leakage into the volume is visible).

- *raw $\mathbf g$:* rim only — interior glyphs invisible because the covector has $\sim 600\times$ smaller magnitude there (Hadamard verified).
- *L² $\mathbf M^{-1}\mathbf g$ ($\alpha=0$):* the consistent-mass solve produces visible interior noise — the same de-lumping ringing as in Example A.
- *H¹ $\alpha=0.04$:* smoother interior leak; the rim density is being extended.
- *H¹ $\alpha=0.2$:* the volume is filled with smooth outward arrows — the Hilbertian extension.

The angular plots tell the same story quantitatively:

![disk sweep](figures/thermal_sweep.png)

Left: boundary L² $\mathbf g_i\!\cdot\!\mathbf n/\ell_i$ versus angle around the rim, with the analytic $+1/4$ as a dashed line; the green markers hover around $+0.25$ (mean $0.2494$). Right: the *boundary trace* of the volume Riesz map, normalized per curve (since the Hilbertian extension scales boundary values by an $\alpha$-dependent factor we are interested in **uniformity** here, not absolute scale). At $\alpha=0$ the trace is wildly oscillatory ($\pm 4\times$); by $\alpha=0.05$ it is essentially constant, matching the analytic flat density.

---

## What the experiments teach

- **The covector–vector distinction is not pedantic.** In Example A the raw $\mathbf g$ has `max|·|≈0.014` per node and is meaningless as a deformation; the same information becomes the analytical curvature field $2\mathbf n$ once divided by the right metric.
- **The consistent-mass L² map is *not* the safe default.** Although it is the "correct" L² Riesz on paper, $\mathbf M^{-1}\mathbf g$ amplifies high-frequency modes (visible ringing in `area_fields.png`, oscillation peaks of $\pm 4$ in the right panel of `thermal_sweep.png`). This is exactly why `NOTES.md` jumps from L² to H¹: the H¹ map is regularizing by construction.
- **Smoothing is part of the gradient, not a post-processing step.** The α-sweep on the hemisphere (`area_sweep.png`) shows that fidelity to the analytic field and smoothness of the deformation field trade off through one knob, $\alpha$.
- **Hadamard's "boundary-only" statement holds discretely.** In Example B the interior part of the discrete adjoint gradient is ~600× smaller than the rim part; the small-but-nonzero interior comes from the fact that $\mathbf M(V)$ also depends on interior coordinates and vanishes only in the continuous limit.
- **DTO and OTD agree, but only after the right Riesz step.** Boundary L² on the discrete gradient recovers the continuous density $v_\Omega = +1/4$ to 0.24 %, and the volume H¹ trace converges to the same constant as $\alpha$ grows. The "non-commutation" of `NOTES.md` is therefore not about disagreement of values but about the *choice of inner product* that one bakes in either before or after discretization.
