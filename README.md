# shapeopt — toy examples for DTO vs OTD

Tiny, from-scratch demos that make the discussion in `NOTES.md` concrete:
the discrete (AD) gradient of a shape functional is a **covector** and needs a
**metric** to become a usable gradient vector; the same metric simultaneously
**regularizes** it. P1 triangle FEM in numpy/scipy + JAX for the DTO autodiff;
PyVista + Matplotlib for figures.

## Run

```bash
uv sync
uv run python examples/ex_area.py     # writes figures/area_*.png
uv run python examples/ex_thermal.py  # writes figures/thermal_*.png
```

## Example A — geometric, shell  (`examples/ex_area.py`)

Unit upper hemisphere (clipped icosphere), J = surface area.

- **DTO:** `g = jax.grad(area)(V)` — the discrete area gradient (exactly equals
  the cotangent Laplacian applied to vertex coordinates, `g = S V`).
- **OTD truth:** Hadamard says `J'(Ω)(θ) = ∫ H θ·n ds`, so the density field is
  `v_Ω n = H n = 2 n` on the unit sphere.
- **Maps compared:** raw `g` (covector), lumped L² (`g/A`), consistent L²
  (`M⁻¹ g`), and H¹ (`(α²S+M)⁻¹ g`) for two `α`.

`figures/area_sweep.png` shows the fidelity-vs-smoothness tradeoff: error to
`Hn` is U-shaped in `α`; Dirichlet roughness is monotone decreasing. The
consistent-mass L² (α=0) panel exhibits the classic de-lumping ringing —
exactly why the H¹ Hilbertian map is needed.

## Example B — thermal, solid  (`examples/ex_thermal.py`)

Unit disk, `-Δu = f` with `f=1`, `u=0` on the rim. J = compliance `∫ f u`.

- **Forward sanity:** numerical `u` matches `(1-r²)/4` to P1 error.
- **DTO:** `g = jax.grad(J)(V)` differentiates through the linear solve =
  **discrete adjoint**. Self-adjoint (`p=u`); AD ↔ central FD matches to ~1e-6.
- **Hadamard check:** `‖g‖` on the rim is ~600× larger than in the interior —
  the shape derivative *lives on the boundary*, as predicted.
- **OTD truth:** the classical formula gives `v_Ω = +(∂u/∂n)² = +1/4` constant
  on the rim (sign cross-checked against `J(R)=πR⁴/8`).
- **Two Riesz views:**
  - *Boundary L²* (`g / arclength`) recovers the density: mean `v_Ω = +0.2494`
    against analytic `+0.2500`.
  - *Volume H¹* (`(α²S+M)⁻¹ g`) is the Hilbertian extension PDE — produces the
    smooth volume deformation field actually used to evolve the shape. As `α`
    grows, the boundary trace flattens to the analytic constant and the field
    extends smoothly into the disk interior (visible in `thermal_fields.png`).

## Layout

```
shapeopt/
  fem.py    # P1 mass, cotan stiffness, node areas/normals, boundary nodes (numpy/scipy)
  jfem.py   # same operators in JAX (differentiable wrt V) + thermal_compliance
  riesz.py  # (α²S+M)⁻¹ g — one-liner Riesz/Helmholtz map
  mesh.py   # hemisphere (clipped icosphere), disk (Delaunay)
examples/   # ex_area.py, ex_thermal.py
figures/    # output PNGs
```
