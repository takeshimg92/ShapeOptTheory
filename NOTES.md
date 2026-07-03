# Shape optimization: discretization & optimization don’t commute

Alessandro Morita, June 2026


## An overview

The task of **shape optimization (SO)** can be broadly described as follows:

- Choose a base geometry $\Omega \subset \mathbb R^3$, which represents your initial geometry.
- Pick your an objective $J(\Omega)$ to optimize (e.g. strain energy, maximum displacement, mass)
- Pick the partial differential equation (PDE) your degrees of freedom must satisfy, e.g.
    - Linear elasticity
    - The heat equation
    - The Navier-Stokes equations
  
  Call this the "state PDE". If we generically represent degrees of freedom with the letter $u$ (which can be a scalar field like temperature, a vector field like displacement, or a concatenation like pressure+velocity), then this means solving for $$u=u_\Omega.$$
- Pick a set of constraints to satisfy, which we generically write as $C(u_\Omega) \le 0$. These can be anything: mass requirements, manufacturability constraints, etc.

The mathematical problem of SO is then: solve, for a set of “admissible” shapes $\mathrm{Adm}$, the problem

$$
\min_{\Omega \in \mathrm{Adm}} J(\Omega) \quad \text{subject to} \quad C(\Omega) \leq 0.
$$

This is pretty much always done iteratively: starting with a shape $\Omega = \Omega_0$, we iterate via some gradient-based approach. The simplest possible example would be to evolve the points $\mathbf x$ representing the shape via gradient descent, i.e.

$$\mathbf x_{i+1} \leftarrow \mathbf x_{i} - \eta \nabla J(\mathbf x_{i}) $$

## The two approaches

In this article, we will discuss two methods to run shape optimization. Don't worry if some of the terms don't make sense now -- we will explain them later.

- **DTO (discretize, then optimize):** discretize the objective and state PDE first, then differentiate the resulting finite-dimensional program using the discrete adjoint
    - Most adopted by shape optimization software: **Fenicsx**, **Jax-FEM**, etc.
    - Most suitable to use automatic differentiation (AD)
- **ODT (optimize, then discretize)**: in the continuous, infinite-dimensional setting, obtain the desired derivatives via Hadamard shape calculus, including the *continuous adjoint*; then, compute all quantities via discretization (eg. FEM)
    - Our **solid SO block** uses this; it is the approach adopted by the French school.


## Optimize-then-discretize (OTD) approach

This is the one advocated for in Allaire et al 2021 (*Shape and Topology Optimization*). This program proposes:

1. **Shape derivative:** first, we learn how to move a shape along a vector field $\theta$, which represents displacements of the shape. Letting
    
    $$
    \Omega_\theta:=\{\mathbf x+\boldsymbol \theta(\mathbf x): \mathbf x \in \Omega\},
    $$
    
    Hadamard and this Braid blog post teach us how to calculate the *shape derivative* of the objective $J$ w.r.t. to movements of the mesh. Crucially, it is a **linear functional** and only depends on movements of the **surface:**
    
    $$
    J'(\Omega)(\boldsymbol \theta)=\int_{\partial \Omega}v_\Omega \; \boldsymbol \theta \cdot \boldsymbol n\; ds
    $$
    
    for some function $v_\Omega(x)$ which is problem-dependent, and needs to be calculated analytically.
    
2. **“Shape calculus”**: rigorously, or via Céa’s formal method, we build a Lagrangian out of $J$ and the weak form of PDE we care about, obtain $v_\Omega$
3. **Discretize:** this procedure will birth a few PDEs — the original one, plus one for adjoints, which need to be discretized and solved. They provide the ingredients for $v_\Omega$ above.
4. **Dualize & Regularize:** it turns out $v_\Omega$, is very noisy; what’s more, $J'(\Omega)$ as defined is a linear functional, not a vector field.
We can solve both problems — namely, regularize it and find its dual — in one fell swoop: solve the Hilbertian/Riesz extension PDE
    
    $$
    -\alpha^2 \Delta \boldsymbol \theta+\boldsymbol \theta=v_\Omega \boldsymbol n \quad \text{on}\;\partial\Omega.
    $$
    
    $\alpha$ here is a parameter with units of length. The result is an “admissible” vector field $\boldsymbol \theta$: the **shape gradient** we wanted, which serves as an actual deformation gradient.
    
5. With the gradient, we can it and the constraints into an optimizer like **MMA** and evolve the shape.

## Discretize-then-optimize (DTO) approach

This is conceptually the easiest approach. It is also the one that fits with automatic differentiation (AD) the best.

1. **Discretize:** choose a base representation — node coordinates and/or NURBS control points and/or material properties (e.g. thickness, SIMP density field). This gives you a **design vector** $\boldsymbol s \in \R^N$
    1. Ex 1: $\boldsymbol s = [x_1, y_1, z_1, x_2, y_2, z_2,\cdots, x_N, y_N, z_N]$ are all the $3N$ node coordinates of a mesh
    2. Ex 2: $\boldsymbol s = [x_1,  x_2,\cdots, x_N]$ are the $x$ coordinates of all the nodes
    3. Ex 3: $\boldsymbol s = [x_1, E_1, x_2, E_2, \ldots, x_N, E_N]$ are the $x$ coordinates and Young's moduli.
2. **Rewrite your objective:** $J$ can now be expressed, either directly or indirectly, as a function of the design vector, as a discretized version $J_h = J_h(\boldsymbol s)$.
3. **Compute derivatives**: we can compute, especially aided by AD implementations, $g_i=\partial J_h / \partial s_i$ for all the design variables.
4. **Regularize:** these gradients are always very noisy. Apply a filter. 
5. As before, with the gradient, we can it and the constraints into an optimizer like **MMA** and evolve the shape.

## Subtleties regarding the notion of gradients in DTO

Consider SO with respect to mesh node coordinates, for which $\mathbf{g} = \partial J_h/\partial \mathbf{x}$. This is naturally a covector with $Nd$ components. A naive implementation of a gradient descent method here would be, at point $i$,

$$
\mathbf x^i \leftarrow \mathbf x^i - \eta \mathbf g_i
$$

for some learning rate $\eta$. This method “compiles” since, for each node $i$, both $\mathbf x^i$ and the gradient $\mathbf g_i$ are $d$-dimensional arrays. However, this equation is flawed — positions are vectors, and gradients are covectors. In fact, this equation only makes sense if 

$$
\mathbf x^i \leftarrow \mathbf x^i - \eta \mathbf g^i
$$

i.e. we use the upstairs index for $\mathbf g$. 

The two expressions are only equivalent when

$$
\mathbf g_i=\mathbf g^i \iff  \mathbf g_i=\sum_j\delta^{ij}\mathbf g_j
$$

i.e. the inverse metric tensor is the Kronecker delta, a fact that is only true if the world is Euclidean. And it has no reason to be!

In fact, even in the simplest of cases, it makes little sense to expect an Euclidean inner product between vectors. Consider that, for FEM, we expand fields in terms of nodal shape functions $\phi_i$ as

$$
\boldsymbol \theta(\mathbf x)\approx \boldsymbol \theta_h( \mathbf x)\equiv\sum_i \boldsymbol \theta^i \phi_i(\mathbf x)
$$

where the support of $\phi_i$ is on a neighborhood of the $i$-th node. One can choose many inner products for these guys, a natural one being

$$
\langle \boldsymbol \theta_h,\boldsymbol \xi_h\rangle_{L^2}=\sum_{i,j} \boldsymbol \theta^i \cdot \boldsymbol \xi^j \langle\phi_i \phi_j \rangle_{L^2} \equiv \sum_{i,j} M_{ij} \boldsymbol \theta^i\cdot \boldsymbol \xi^j.
$$

This is called the *consistent* **mass** inner product since $M_{ij}$ is what would appear in the mass matrix of elasticity. In fact, this is just the discretization of the continuous inner product

$$
\langle \boldsymbol \theta,\boldsymbol \xi\rangle_{L^2}:= \int_{\Omega} \boldsymbol \theta(\mathbf x) \cdot \boldsymbol \xi(\mathbf x)\, d\mathbf x.
$$

The correct gradient *vector* in this inner product would then be 

$$
\mathbf{grad}\,J=\mathbf M^{-1}\mathbf g
$$

One is not limited to $L^2$, though. The most used variant of the mass matrix is the *lumped* mass matrix, extnsively used in modal analysis. It is the *diagonal* matrix $M_\mathrm{lumped}$ with elements

$$(M_\mathrm{lumped})_i= \delta_{ij} \sum_j M_{ij}$$

This turns out to be more stable -- see 

By the way, wee see that we are **free to choose an inner product** that benefits us. The $L^2$ inner product does not put a lot of strain on the regularity of the fields — we may pick an inner product that penalizes high derivative terms. One such product is

$$
\langle \boldsymbol \theta, \boldsymbol \xi\rangle_{H^1}:=  \int_\Omega \big [\textcolor{blue}{\alpha^2\nabla \boldsymbol\theta : \nabla \boldsymbol \xi} + \boldsymbol \theta \cdot \boldsymbol \xi\big]d\mathbf x
$$

which is equivalent to the usual Sobolev inner product in $H^1(\Omega)$. The derivative terms consider smoothness too, making them an appropriate choice.

This is, of course, the **Hilbertian regularization procedure** used in the continuous case. In terms of the discretized world, this amounts to

$$
\begin{align*}
\langle \boldsymbol \theta, \boldsymbol \xi\rangle_{H^1} &\approx \sum_{i,j} \big[\alpha^2 \langle \nabla \phi_i, \nabla \phi_j\rangle_{L^2} +\langle\phi_i,\phi_j\rangle_{L^2}] \boldsymbol \theta^i\cdot \boldsymbol \xi^j\\
&=\sum_{i,j}[\alpha^2 S_{ij}+M_{ij}]\boldsymbol \theta^i\cdot \boldsymbol \xi^j\\
\end{align*}
$$

where we see the mass matrix and the **stiffness** matrix $S_{ij}$ naturally appearing. Again, here, the *vector* gradient would be 

$$
\mathbf{grad}\;J=(\alpha^2\mathbf S+\mathbf M)^{-1}\mathbf g
$$

In both cases, we see the same pattern:  the vector-representation of the covector $\mathbf g=\nabla J$ is not $\mathbf g$ itself, but

$$
\mathbf{grad}\;J=A^{-1} \mathbf g
$$

for some matrix $A$. This procedure does two things: (1) it maps the gradient *covector* to a *vector* (2) it regularizes the gradient based on the choice of inner product behind $A$ itself.

Of course, this is exactly what **Hilbertian regularization does in the continuous case: c**onsider then the problem of finding the Riesz representation of a the linear operator $J'(\Omega)$ under the last inner product we used, i.e. find $\boldsymbol \theta$ such that 

$$
\langle \boldsymbol \theta, \boldsymbol \xi\rangle_{H^1} = J'(\Omega)(\boldsymbol \xi) 
$$

i.e.

$$
\int_\Omega \big [{\alpha^2\nabla \boldsymbol\theta : \nabla \boldsymbol \xi} + \boldsymbol \theta \cdot \boldsymbol \xi\big]d\mathbf x = \int_{\partial \Omega } v_\Omega \boldsymbol \xi \cdot \mathbf n \, ds,\quad \forall \boldsymbol \xi.
$$

This looks like the weak form of a PDE. In fact, by integrating by parts as

$$
\nabla \boldsymbol \theta : \nabla \boldsymbol\xi=\nabla \cdot(\boldsymbol\xi \cdot \nabla \boldsymbol\theta)-\boldsymbol\xi \Delta \boldsymbol\theta,
$$

one finds the following strong-form PDE:

$$
\begin{cases}
-\alpha^2 \Delta \boldsymbol\theta+\boldsymbol\theta=0 & \text{ in } \Omega\\
\displaystyle \alpha^2 \frac{\partial \boldsymbol\theta}{\partial \boldsymbol n} = v_\Omega & \text{on } \partial\Omega
\end{cases}
$$

The PDE itself is a screened-Poisson equation — the same one used in Helmholtz filtering, with a Neumann boundary condition that captures the shape derivative. 

### Not all libraries think about this

Some that do:

- **Fireshape** (Paganini, Wechsung 2021): very explicit about choosing an inner product
- **dolfin-adjoint / pyadjoint** (Mitusch et al 2019): also create Riesz maps with a user-specified inner product
- **OpenFOAM v2112** (`adjointOptimisationFoam`) — Laplace–Beltrami smoothing of sensitivities

## Numerical considerations

The expression 

$$\mathrm{\mathbf{grad}}\;J = \mathbf M^{-1} \mathbf g,\quad M_{ij}=\langle \phi_i, \phi_j\rangle_{L^2}$$

using the consistent mass matrix is theoretically sane as the exact L2 Riesz representative of $\mathbf g$. Unfortunately, in practice, it turns out to be an unstable choice. Its *inverse* exceedingly amplifies high-frequency components of $\mathbf g$; this will not be the case for the lumped mass matrix, whose diagonal $i$-th element is

$$(M_\mathrm{lumped})_{ii}=\sum_j M_{ij}=\int_\Omega \phi_i \left(\sum_j \phi_j \right)dx=\int_\Omega \phi_i \, dx$$

where we used the partition of unity property of the shape functions.

Let's study an example. Consider a uniform 1D P1 mesh of spacing $h$, where $\mathbf M$ becomes a tridiagonal matrix:

$$
\mathbf M = \frac{h}{6}\begin{bmatrix}
2 & 1 & 0 & 0 & \cdots& 0 & 0 \\
1 & 4 & 1 & 0 & & 0 & 0\\
0 & 1 & 4 & 1 & & 0 & 0\\
0 & 0 & 1 & 4 & & 0 & 0\\
\vdots &  &  &  & \ddots &  & \\
0 & 0 & 0 & 0 & & 4 & 1 \\
0 & 0 & 0 & 0 & & 1 & 2
\end{bmatrix}
$$

Note that every row is $\tfrac h6 [1,4,1]$ aside from the endpoints. 

The lumped variant is easily computed by summing over the columns, 

$$
\mathbf M_\mathrm{lumped} = h \;\mathrm{diag}(\frac 12, 1,1,\cdots ,1,1,\frac 12)$$

Note that every element is $h$ aside from the endpoints. From now on, we only focus on the "bulk" nodes excluding the endpoints, since they don't matter for the discussion.

The eigenvectors of the consistent mass matrix are the discrete Fourier modes $\phi_k(x_j)=e^{ikjh}$ for $k\in[-\pi/h,\,\pi/h]$, with eigenvalues (the so-called *symbol*)

$$
\mu_M(k)\;=\;\frac{h}{6}\bigl(e^{-ikh}+4+e^{ikh}\bigr)\;=\;\frac{h}{3}\bigl(2+\cos kh\bigr).
$$

At the constant mode ($k=0$) this gives $\mu_M=h$, exactly the lumped diagonal; at the **Nyquist** mode ($kh=\pi$, the "$+\!-\!+\!-$" checkerboard) it collapses to $\mu_M = h/3$.

For the same reasoning, the lumped mass matrix has a flat symbol $\mu_{M_\mathrm{lumped}}(k)=h$; and the $H^1$ metric (using the standard 1D P1 stiffness stencil $\tfrac1h[-1,2,-1]$ with symbol $\mu_S(k)=\tfrac4h\sin^2(kh/2)$) gives $\mu_M(k)+\alpha^2\mu_S(k)$. Tabulating the inverses (which are what actually get applied to $\mathbf g$):

| metric $A$ | symbol of $A$ | symbol of $A^{-1}$ |
| --- | --- | --- |
| Lumped $\mathbf M_\mathrm{lumped}$ | $h$ | $1/h$ (flat) |
| Consistent $\mathbf M$ | $\dfrac h3(2+\cos kh)$ | $\dfrac{3}{h} \dfrac{1}{(2+\cos kh)}$ |
| Hilbertian $\alpha^2\mathbf S+\mathbf M$ | $\dfrac h3(2+\cos kh)+\dfrac{4\alpha^2}{h}\sin^2(kh/2)$ | $\sim\dfrac{1}{h} \dfrac{1}{(1+\alpha^2k^2)}$ at low $k$ |

The cleanest way to see what consistent-$M$ does is to look at its **amplification relative to the lumped baseline**:

$$
A(k)\;:=\;\frac{(\mathbf M^{-1})_k}{(\mathbf M_\mathrm{lumped}^{-1})_k}\;=\;\frac{3}{2+\cos kh}.
$$

Sampling across the frequencies:

| $kh$ | $0$ | $\pi/3$ | $\pi/2$ | $2\pi/3$ | $5\pi/6$ | $\pi$ |
| --- | --- | --- | --- | --- | --- | --- |
| wavelength | $\infty$ | $6h$ | $4h$ | $3h$ | $\approx 2.4h$ | $2h$ |
| $A(k)$ | $1$ | $1.2$ | $1.5$ | $2$ | $2.65$ | $3$ |

So the amplification is a smooth ramp across an entire band of high-frequency content. Anything with wavelength shorter than about $3h$ ($kh\gtrsim 2\pi/3$) is boosted by a factor of $2$ or more, peaking at $3\times$ for the checkerboard. The whole upper-frequency band participates.

This matters because the discrete shape gradient $\mathbf g$ generically *has* high-frequency content due to several numerical issues:
* Mesh irregularity (TODO: specify why this would cause high frequencies);
* Super thin triangles (TODO: specify why this would cause high frequencies);
* The way the cotangent Laplacian behaves near boundaries (TODO: specify what is this behavior)

All these factors add noise, which is then boosted by consistent-$\mathbf M^{-1}$. The visible **checkerboard ringing** in $\mathbf M^{-1}\mathbf g$ (arrows that should all point outward will, in patches, flip inward) is the superposition of many amplified modes, not a single mode in isolation. 

On the other hand, the lumped map $\mathbf g/A_i$, with its symbol being constant across frequencies, does not enhance the noise as much. The tradeoff here is that it does not capture the exact Galerkin inner product.

FInally, the $H^1$ behaves as follows. At low $k$ its symbol simplifies to

$$
\bigl[(\alpha^2\mathbf S+\mathbf M)^{-1}\bigr](k)\;\sim\;\frac{1}{h}\,\frac{1}{1+\alpha^2 k^2},
$$

which we recognize as a Lorentzian **low-pass filter** on the lumped baseline $1/h$, with cutoff wavelength

$$
\lambda_\mathrm{cutoff}\;\approx\;2\pi\alpha.
$$

Modes longer than $\sim 2\pi\alpha$ pass through unchanged (symbol $\approx 1/h$, same as lumped); modes shorter than that are smoothly suppressed. So the three Riesz maps occupy three qualitatively distinct positions on the same spectral axis:

- **Consistent $\mathbf M^{-1}$**: high-pass relative to lumped (boosts shorter wavelengths up to $3\times$).
- **Lumped $\mathbf M_\mathrm{lumped}^{-1}$**: flat (no mode-dependent gain).
- **Hilbertian $(\alpha^2\mathbf S+\mathbf M)^{-1}$**: low-pass with parameter $\alpha$ (suppresses wavelengths $\lesssim 2\pi\alpha$).

That is the analytical reason the $H^1$ choice fixes the noise problem — and not by accident: it actively damps the band that consistent-$M$ amplifies. Smoothing isn't a post-processing trick added on top of the Riesz step; it *is* the Riesz step, under a different inner product.
