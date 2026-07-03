
# Dual vector spaces (for shape optimization)

### Finite-dimensional case

Let $V$ be a finite-dimensional real vector space, with dimension $n$. 

We consider the space $V^*$ of *linear operators* on $V$. These are functions $\ell:V\to \R$, taking vectors into real numbers, which are linear, i.e.

$$
\ell(\alpha u+\beta v)=\alpha \ell(u)+ \beta \ell(v),\quad \text{for constants }\alpha,\beta\in\R.
$$

Elements of the dual space go by different names: *covectors, dual vectors,* or *1-forms.*

In general, one can prove that there exists a 1-1 correspondence between $V$ and $V^*$. To construct one, we need:
* A choice of basis for $V$, and
* A *non-degenerate bilinear form* — or, in particular, an *inner product*.

Then, every element $\ell$ of $V^*$ can be **represented** by a vector $v_\ell$ in $V$ via

$$
\ell(\cdot)=\langle v_\ell,\;\cdot\;\rangle
$$

This can also be seen represented through matrix representations under a choice of basis. If we represent a vector’s components as a column matrix, then its dual will be a row matrix:

$$
v_\ell=\begin{bmatrix} a \\ b \\ \vdots \\ d \end{bmatrix} \quad \leftrightarrow \quad \ell=[a' \;b'\; \cdots \;d']
$$

### Explicitly dislaying the duality

Lots of different notations exist to express the duality between spaces, depending on the community:

| **Domain** | **Vector** | **Covector** | **Notes** |
| --- | --- | --- | --- |
| General relativity/ continuum mechanics | $v^a$ | $v_a$ | “Up and down” indices |
| Quantum mechanics | $\vert v \rangle$ | $\langle v \vert$ | Dirac bra/kets |
| Riemannian geometry | $v$ | $v^\flat$ | Musical isomorphisms (the dual of a covector $\omega$ is written $\omega^\sharp$) |
| Matrix algebra | $\mathbf v$ | $\mathbf v^\top$ | Using the vector = column matrix convention |

Let's focus on *up and down* index notation for now (we will shift to Dirac notation later). A vector in $V$ is written as a linear combination of the basis $\{e_a\}$ with “indices upstairs”:

$$
\mathbf u=\sum_a u^a \mathbf{e}_a
$$

In contrast, covectors in the dual space $V^*$  are written with “downstairs” indices:

$$
\boldsymbol \omega=\sum_b \omega_b \boldsymbol\epsilon^b
$$

The dual basis $\{\boldsymbol\epsilon^b\}$ is picked such that each element's action, as a linear form, on a basis element is given by

$$
\boldsymbol\epsilon^a(\mathbf e_b)=\delta^a_b=\begin{cases} 1 & \text{if} \;a=b \\ 0 & \text{otherwise} \end{cases}
$$

Any non-degenerate bilinear form in $V$ can be written as 

$$
\langle \mathbf  u,\mathbf v \rangle =\sum_{a,b} g_{ab} u^a v^b;
$$

for some set of coefficients $g_{ab}$. In fact, the choice of this form is what allows us to construct the dual basis. First, think of the $g_{ab}$ as coefficients of a matrix $\mathbf g$, and define its inverse with indices upstairs: 

$$
g^{ab} := (\mathbf g^{-1})_{ab}
$$

We *define* the dual basis then as $\boldsymbol\epsilon^a = \sum_a g^{ab} \mathbf e_b$. From this, we can find the dual versions of any vector as follows: let, for a vector $\mathbf u$, its dual $\boldsymbol u$ is 

$$
\boldsymbol  u = \sum_a u_a \boldsymbol \epsilon^a, \qquad u_a:= \sum_bg_{ab} u^b,\quad 
$$

Let us indeed show that $\boldsymbol u$, as defined, is the dual of $\mathbf u$; that is, when applied to any vector, it acts as $\mathbf u$ under the “inner product” $g$. Let’s check this directly: for any $\mathbf v \in V$,

$$
\begin{align}
\boldsymbol u(\mathbf v) &= \left(\sum_a u_a \boldsymbol \epsilon^a\right)\left(\sum_b v^b \mathbf e_b \right)\\
&= \sum_{a,b} u_a v^b \boldsymbol{\epsilon}^a(\mathbf e_b)\\
&= \sum_{a,b} u_a v^b \delta^a_b\\
&= \sum_a u_a v^a \\
&= \sum_{a,b} g_{ab} u^b v^b\\
&=\langle \mathbf u, \mathbf v\rangle
\end{align}
$$

In step (1), we expanded both quantities in their basis representations; in (2), we used the linearity of sums to put them together; in (3-4), we used the Kronecker delta property of the dual bases to kill one of the sums. Finally, in (5) we recalled that the downstairs $u_a$ is written in terms of the $g_{ab}$ coefficients, and recognized that it was just the bilinear form.

Name-wise, the matrix $\mathbf g$ with coefficients $g_{ab}$ is known in linear algebra as the Gram matrix; another more suitable name is the **metric tensor**, as used in differential geometry. 

In a sentence: **we need an invertible metric to be able to map vectors to covectors, and vice-versa. In terms of index gymnastics, this reads as: the metric is used to lower indices of vectors, and the inverse metric is used to raise indices of vectors.**

## Gradients are covectors

This is the key point we want to cover, and the reason why this text exists in the first place. 

The derivative of a scalar function is a *covector*, not a vector. Take an objective $J:V\to\R$. Its derivative at a point $x$ is defined through the first-order expansion

$$J(x+h) = J(x) + dJ(x)[h] + o(\|h\|).$$

The object $dJ(x)$ eats a perturbation $h$ and returns the linear change in $J$; being linear in $h$, it is an element of $V^*$. This is the *differential* (rigorously, this is called the Gâteaux/Fréchet derivative and works in very general spaces).

What we usually call the **gradient** $\nabla J$ is a different beast: the *vector* that represents this covector through the metric,

$$dJ(x)[h] = \langle \nabla J(x), h\rangle.$$

In other words, the gradient is the differential with its index raised, $\nabla J = \mathbf g^{-1}\, dJ$. In plain $\R^n$ under the identity metric the two have identical components, which is why the distinction is usually swept under the rug. However, once the metric is no longer the identity, they differ.

This matters because gradient descent marches along the *vector* $-\nabla J$: the step we take depends on the metric we picked, even though the differential $dJ$ does not.

In shape calculus the same story plays out, now in infinite dimensions. The shape derivative, as defined by Hadamard, measures the first-order change of an objective $J$ when the domain is deformed by a velocity field $\boldsymbol\theta$. It is linear in $\boldsymbol\theta$, hence a covector on the space of deformation fields. Turning it into a shape *gradient* requires choosing an inner product on that space. 


## Infinite-dimensions

The infinite-dimensional vector spaces that interest us in FEA are all **(real) Hilbert spaces**. Without getting too technical, these are spaces with inner products, and as such they inherit many of the nice properties of finite-dimensional spaces.

The existence of a vector's dual is also true for Hilbert spaces, through the so-called Riesz representation theorem. In a real Hilbert space $\mathcal H$, equipped with an inner product $\langle\cdot,\cdot\rangle$ one also finds that for any (continuous) linear functional $\varphi \in \mathcal H'$ there exists a **Riesz representation** $v \in \mathcal H$ such that 

$$
\varphi(u)=\langle v, u\rangle\quad\forall u \in \mathcal H.
$$

Hence, as long as we live in Hilbert spaces, we can always count on this representation and move back and forward between a vector and a linear form.

> An attentive reader will note we wrote $\mathcal H'$ and not $\mathcal H^*$ for the dual. The latter exists and is the space of all linear functionals; the former is the subset of all *continuous/bounded* functionals, which are much more useful. From now on, you may think of all functionals as living on this space.


In fact, the types of Hilbert spaces that we care about are **function** spaces:
* $L^2(\Omega)$: the function space of square-integrable functions, with inner product $$\langle f,g \rangle_{L^2(\Omega)} = \int_\Omega f(x) g(x) dx$$
* $H^1(\Omega)$: the space of functions whose square and square (weak) derivatives are integrable, with inner product $$\langle f, g \rangle_{H^1(\Omega)} = \int_\Omega (f(x)g(x)+ \nabla f(x)\cdot \nabla g(x)) dx$$
* $H_0^1(\Omega)$: the subspace of $H^1(\Omega)$ with null Dirichlet conditions. In this subspace, an equivalent inner product is just $$\langle f, g \rangle_{H^1_0(\Omega)} = \int_\Omega  \nabla f(x)\cdot \nabla g(x) dx$$

> Strictly speaking, these are spaces of *equivalence classes* of functions, for almost-everywhere equality. Such a distinction will be of no interest to us.

Linear operators living in the duals are *functionals* that eat a function and output a number. For example, the map $S:L^2(\R)\to\R$ given by

$$
f \mapsto S[f] =\int_\R f(x) e^{-x^2}dx
$$

is linear on the argument $f$.

## There are two metrics in shape optimization

Two inner products show up in a shape optimization problem, living on two different spaces and doing two different jobs. 

**1. The state metric.** The physics in weak form tends to be written in a common language as the task to find the state $u$ (displacement, temperature, …) such that

$$a(u,v) = \ell(v)\quad\forall v.$$

When the bilinear form $a$ is symmetric and coercive it is itself an inner product on the state space, often called the *energy* inner product. This is the operator we invert to solve the PDE (and, transposed, to solve the adjoint). Its job is to fix the physical solution.

**2. The gradient metric.** The design variable is the _shape_, moved by a deformation field $\theta$. As we saw above, the shape derivative $dJ(\Omega)[\theta]$ is a covector on this *design* space; to represent it as a descent direction we must pick an inner product $b(\cdot,\cdot)$ on the deformation fields. This step is what becomes a smoothing/regularization one — $L^2$ returns the raw gradient, $H^1$ a smoothed one.

The point is that these live on different spaces and play different roles. The state metric $a$ determines the value of everything: the state, the objective, and even the shape derivative $dJ$ itself (which is computed through the adjoint). The gradient metric $b$ only decides *which* descent direction we extract from that already-fixed covector — swap it and $dJ$ is unchanged, only the step changes.

One important point to notice is that the "smoothing" metric $b$ is often taken to be a *fictitious* linear-elasticity operator on $\theta$ (under the name "traction method"). One can perfectly regularize a purely thermal problem with a fake-elasticity metric. 

## Bases in Hilbert spaces
There is more than one notion of basis in infinite dimensions.

In *finite* dimensions, the program is straightforward: we keep building larger and larger sets of linearly independent vectors. At some point we reach a wall: adding any new vectors makes an otherwise independent set into a dependent one. We then count how many vectors are in our set, and call it the *dimension*, and call that set a *basis*. Any other basis we find has the same dimension, so we conclude the dimension is something intrinsic to the space we are in.

In an infinite-dimensional Hilbert space $\mathcal H$, there are at least 3 different notions of basis:
* _Hamel basis_: not useful, won't cover here.
* **_Hilbert basis_**: this is a *countable* set $\{e_n\}_{n \in \mathbb N}$ of vectors in $\mathcal H$ that is orthonormal -- so $\langle e_n, e_m\rangle = \delta_{nm}$ -- and complete: any vector/function can be written as the infinite sum

  $$f = \sum_{n=0}^\infty \langle e_n, f\rangle e_n \equiv \sum_{n = 0}^\infty f_n e_n$$

  Since the sum is now infinite, we have to prescribe exactly how it converges. For a Hilbert basis, the coefficients generate a square summable series, meaning that $$\sum_{n=0}^\infty f_n^2 < \infty.$$

  Not all Hilbert spaces in the wild admit a Hilbert basis, but the ones we care about (called _separable_ spaces) do. 

  A few examples:

  * **Fourier basis in $L^2([0, 2\pi])$**: the normalized exponentials $e_n(x) = e^{inx}/\sqrt{2\pi}$, for $n \in \mathbb Z$, are orthonormal and complete; the coefficients $f_n = \langle e_n, f\rangle$ are the usual Fourier coefficients, and square-summability is Parseval's identity.
  * **Hermite functions in $L^2(\mathbb R)$**: the Hermite polynomials $H_n$ are orthogonal only against the Gaussian weight $e^{-x^2}$, so to get an orthonormal basis of $L^2(\mathbb R)$ we absorb the weight and normalize, defining $e_n(x) \propto H_n(x)\,e^{-x^2/2}$. These are complete and, conveniently, are the eigenfunctions of the quantum harmonic oscillator.


* A **_continuous "basis"_**: this notion is based on the definition of the Dirac delta "function": 

  $$\int_\mathbf{R} f(y) \delta(x-y) dy = f(x),$$
  
  i.e. it "picks up" the value of $f$ at $y$. Rewrite this identity as 
  
  $$f = \int f^y \delta_y\,dy$$
  
  with $f^y = f(y)$ and $\delta_y(x) =\delta(x-y)$. Now strain your eyes to see the parallelism with a regular basis expansion of "vector = 
  
  $$
  \begin{align*}
  f &= &\int dx \quad & f^x &\delta_x \\
  \mathbf u &= &\sum_a \quad &u^a &\mathbf e_a\\
  \end{align*}$$
  
  The reason this analogy is only formal (hence the quotation marks around "basis" above) is because the Dirac delta is not a function, but a distribution: **it lives outside the Hilbert space**. To make this notion rigorous, one has to introduce the concept of a Gelfand triple and rigged Hilbert spaces, which we won't.

  We won't pursue the "index analogy" further - it is not really good for calculations. Below, we will see how to use Dirac's notation instead.

### What basis type do we care about the most?

It may seem intuitive to use Hilbert bases. After all, they provide a well-behaved, *discrete* way to represent a function, namely its coefficients $\{f_n\}_{n\in\mathbb N}$, and don't require extra structure outside the Hilbert space like continuous bases do.

However, in FEA, the "native" inner product of the space $\langle\cdot,\cdot\rangle$ may not be what we care about.

There are two issues:
* First, the finite element basis is not a Hilbert basis: it is a set of *local*, compactly-supported "hat" functions $\{\phi_i\}$ attached to nodes, chosen for sparsity rather than orthonormality. The key point is that the Gram matrix — the so-called *mass matrix* under the $L^2$ product, or *stiffness* under the $H^1_0$ product — is not the identity:

  $$g_{ij} = \langle \phi_i, \phi_j\rangle \neq \delta_{ij}$$
  
  so raising and lowering indices genuinely requires inverting it; this is exactly the finite-dimensional machinery from before.

* Second, and more importantly, *which* inner product we pick is a modeling choice, not a given. **A gradient is born as a covector** (a linear functional), and turning it into an actual descent direction means choosing a metric to represent it. The $L^2$ product returns the "raw" gradient; the $H^1$ product returns a *smoothed* one, since inverting the stiffness matrix diffuses the update. This is precisely what we exploit later for regularizing shape derivatives.

With that being said, there *are* branches of applied mathematics using Hilbert bases. TODO: continue

## Continuous basis calculus

Let's get one thing straight: this section is **handwavy** when it comes to precise mathematics. The proper definitions lies in the theory of distributions, namely of rigged Hilbert spaces with Schwartz functions and tempered distributions. This is a fun subject and I recommend very strongly.

I is useful for us to follow the guidelines of 1939's quantum mechanics and *base off* Dirac's notation. It is a surprisingly efficient means of communication, as long as all parties agree on the premises; the issue with it is that it is **overfit to the $L^2$ space**, and conflates covectors with their L2-Riesz representatives.

Hence, we will adopt a slighly modified version. First, let $\mathcal H$ be our Hilbert space of functions.

> More precisely, we consider a rigged Hilbert space with a smooth subspace where pointwise values are well-defined. An example would be the space of Schwartz functions.

Then:
$$
% mismatched-delimiter bra/ket with explicit metric labels ──
\newcommand{\rbra}[1]{\left( #1 \right\rvert}                             % (phi|     native covector in H*
\newcommand{\pair}[2]{\left( #1 \middle\vert #2 \right\rangle}           % (phi|u>   duality pairing  H* x H
\newcommand{\ip}[3]{\left\langle #1 \,,\, #2 \right\rangle_{#3}}  % <u|v>_a   inner product, metric a
\newcommand{\lbra}[2]{\left( #1 _{#2}\right\rvert}                       % (u|_a     lowered bra = flat_a(u)
$$

* We will write functions in this space as $\ket f$  (read as "ket $f$") instead of $f$. This is to indicate that we now think of these functions as **vectors**;

* Covectors, i.e. continuous linear functionals living in $\mathcal H'$, will be denoted with a "round bra": $\rbra \omega$.

  * This is where we depart from Dirac notation, which would just write them as a sharp $\bra \omega$; see explanation below.

* Pairing between a covector and a vector are written with a "round bra-ket": $$\pair\omega   f \in \mathbb R$$

* Inner products between two vectors $\ket f, \ket g$ are written with as $\ip f g \alpha$, and cannot be "raw"; they must indicate their type with $\alpha$:
  $$\ip f g \; \rightarrow \text{bad},\quad \ip f g {L^2} \checkmark,\quad \ip f g {H^1} \checkmark$$

* With a prescription of an inner product, we can consider the Riesz map from $\mathcal H$ to $\mathcal H'$ and vice versa. Under an inner product $\alpha$, which can be $L^2$, $H^1$, $H^1_0$ and so on, we have:

  $$\ket u \longrightarrow \lbra u \alpha\qquad \text{so that }\quad  \lbra u \alpha  f \rangle =\ip u f \alpha$$

  Similarly, Riesz runs the map backwards: to every covector $\rbra \omega$ it assigns a unique **representative vector**, its raised  version $\ket{\omega_\alpha}$, pinned down by demanding that it reproduce the pairing:

  $$\rbra\omega \longrightarrow \ket{\omega_\alpha}\qquad\text{so that}\qquad \ip{\omega_\alpha}{f}{\alpha} = \pair\omega f\quad\forall\,\ket f\in\mathcal H.$$

  This is exactly the inverse of the lowering map: lowering then raising, both under the same $\alpha$, is the identity. In finite-dimensional indices it is the raising $\omega^a = \sum_b g^{ab}\omega_b$; the metric label $\alpha$ is essential, since a different inner product hands back a different representative


* Note that this naturally allows us to equip the dual space $\mathcal H'$ with its *own inner product* by pushing forward the one on $\mathcal H$ across the Riesz map. For two covectors $\rbra\omega, \rbra\eta$ we *define*

  $$\ip{\omega}{\eta}{\alpha} := \ip{\omega_\alpha}{\eta_\alpha}{\alpha} = \pair{\omega}{\eta_\alpha} = \pair{\eta}{\omega_\alpha},$$

* The Dirac delta $\delta_x$, which picks up point $x$, will be denoted as a *vector*: $\ket x$
  * We write it as a vector, even though we have established above that this is really a distribution, and does not live in $\mathcal H$.

* There is another covector, called $\bra x$, which is the linear map that, acting on a function $\ket f$, returns the number $f(x)$: $$\braket {x \mid f} :=f(x).$$
  * This is a *metric-free* object, pinned down purely by how it acts — exactly like the dual basis $\boldsymbol\epsilon^a(\mathbf e_b)=\delta^a_b$, with no inner product anywhere
  * In general, this is **not** the dual $\lbra x \alpha$ of $\ket x$ - we explain better below.
  * For $L^2$, it is outside the space, just like $\ket x$. This is not the case in $H^1$ - see below.

### The dual of $\ket x$

As we have defined, $\bra x$ is  **metric-free**: it is fixed by $\braket{x\mid f}=f(x)$, no inner product involved. However, in $L^2$ it actually has two coinciding roles:

* It is the metric-free "pointwise evaluation" covector $E_x:\ket f\mapsto f(x)$;
* **(Riesz)** It is also the covector obtained by *lowering* the vector $\ket x=\delta_x$ with a metric, $\lbra x \alpha$. 

Under $L^2$ they agree:

$$\lbra x {L^2} f \rangle = \ip{\delta_x}{f}{L^2}=\int\delta(y-x)f\,dy=f(x)=E_x(f),$$


which is why quantum mechanics writes a single $\bra x$. 
However, **under any other metric, they are different**. 

Let us prove that.

First








Using $\ip{u}{v}{H^1}=\bra u\hat A\ket v_{L^2}$ with $\hat A=1-\partial_x^2$,

$$\lbra x {H^1}(f)=\ip{\delta_x}{f}{H^1}=\big(\hat A\delta_x\big)(f)=f(x)-f''(x),$$

so lowering $\ket x$ with $H^1$ produces the *more* singular distribution $\delta_x-\delta_x''$, not evaluation. Conversely, raising the fixed covector $E_x$ with $H^1$ (its Riesz representative) gives the *less* singular, honest function $\ket{x_{H^1}}=\ket{K_x}$, $K_x(y)=\tfrac12 e^{-|y-x|}$, from $\hat A K_x=\delta_x$. Keeping the metric label explicit:

| metric $\alpha$ | flat of $\ket x$: $\lbra x \alpha$ | Riesz rep of $E_x$: $\ket{x_\alpha}$ |
| --- | --- | --- |
| $L^2$ | $E_x = f\mapsto f(x)$ | $\delta_x$ (not in the space) |
| $H^1$ | $f\mapsto f(x)-f''(x)$ | $K_x=\tfrac12 e^{-\lvert y-x\rvert}$ (honest $H^1$ function) |

**The position expansion carries over unchanged — because it never used a metric.** The identity

$$\ket f=\int_\mathbb R \braket{x\mid f}\,\ket x\,dx=\int_\mathbb R f(x)\,\delta_x\,dx$$

is just the sifting property of the delta: the coefficient $\braket{x\mid f}=f(x)$ is the metric-free pairing, and the basis vectors $\ket x$ are the same in every space. Equivalently it is the resolution of identity $\mathbb 1=\int\ket x\bra x\,dx$ with the *dual-basis* $\bra x=E_x$. (Lowering instead, $\int\ket x\lbra x {H^1}\,dx$, would give $\hat A$, not $\mathbb 1$.)

What *does* depend on the metric is only how you read the coefficient off as an inner product. The single number $f(x)$ has a representative on each side:

$$f(x)=\braket{x\mid f}=\ip{\delta_x}{f}{L^2}=\ip{K_x}{f}{H^1}.$$

Under $L^2$ the coefficient is an inner product against a distribution outside the space; under $H^1$ it is an inner product against a genuine $H^1$ function — this is the reproducing-kernel identity $\ip{K_x}{K_y}{H^1}=K_x(y)$. There is a matching *biorthogonal* expansion built from those honest kernels, and a general resolution of identity valid in any metric $\alpha$:

$$\ket f=\int_\mathbb R \big(\hat A f\big)(x)\,\ket{K_x}\,dx,\qquad \mathbb 1=\int_\mathbb R \ket{x_\alpha}\,\lbra x \alpha\,dx.$$

Pair the $\alpha$-Riesz representative $\ket{x_\alpha}$ with the $\alpha$-flat $\lbra x \alpha$. For $L^2$ this is the familiar $\int\ket x\bra x\,dx$; for $H^1$ it is $\int\ket{K_x}\lbra x {H^1}\,dx$, made to work by the biorthogonality $\lbra x {H^1}(K_y)=\big(\hat A K_y\big)(x)=\delta(x-y)$.



TODO: everything down from here is on older notation


We are now in position to "expand" a function $f$ in the position "basis" (this is the last time I use so many quotation marks; from now on they are implied). We write

$$\ket f= \int_\mathbb{R} \braket{x \mid f} \ket x dx$$

This expression is the analogous to the standard basis expansion in finite dimensions, with the integral taking the place of the sum.


| **Finite-dimensional**             | **Dirac notation** 
| --- | --- |
| index $a\in\{1,\dots,n\}$          | $x\in\mathbb{R}$                
| vector $v$                         | Function $\ket f$               
| sum $\sum_a$                       | integral $\int_{\mathbb{R}} dx$ 
| component $u^a$                    | $f(x)\equiv \braket{x \mid f}$  
| basis vector $\mathbf e_a$         | $\ket x$                        
| Kronecker delta $\delta^a_b$       | Dirac delta $\delta(x-y)$       
| dual basis $\boldsymbol\epsilon^a$ | $\bra x$, s.t. $\braket{x \mid f}= f(x)$                        
| pairing $\sum_a \omega_a u^a$  | $\braket{\omega \mid f}$ 


The defining property of the dual basis carries over verbatim, with one caveat. In finite dimensions $\boldsymbol\epsilon^a(\mathbf e_b)=\delta^a_b$; in the infinite-dimensional setup we created, we find

$$\braket{x \mid y} = \delta(x-y)$$

which of course has the same look and feel. The analogy breaks down if we try to do $x=y$; whereas this would give 1 in the finte case, it yields $$\braket{x \mid x}=\delta(0)=\infty$$ for the continuous case, and is thus ill-defined: the basis " vectors" (back with the quotations just for now) are not normalized, let alone square-integrable, and hence do not belong in the vector space as we had originally pointed out.

### Can we find duals of vector & covectors in infinite dimensions?

Having finished the introduction, we can now ask: how much of the machinery we developed for the finite case can be ported? 

One important question is that of finding duals: given a vector space $V$ equipped with a basis $\mathbf e_a$, we learned how to construct a dual basis in the dual; then, we learned how to construct the Gram matrix $g_{ab} = \langle \mathbf e_a, \mathbf e_b \rangle$ and used its inverse to map a vector $\mathbf u = \sum_a u^a \mathbf e_a$ to its dual $\boldsymbol u = \sum_a u_a \boldsymbol \epsilon^a$ with coefficients $$u_a = \sum_b g_{ab} u^b.$$

Similarly, to map a pre-existing co-vector $\boldsymbol \omega$ into its vector representative, we need the inverse $g^{ab}$:

$$\omega^a = \sum_b g^{ab} \omega_b.$$

In infinite dimensions the story is identical in spirit, but the metric $\mathbf g$ is no longer a matrix: it becomes an **operator**, and inverting it is no longer a matrix solve but the solution of a **PDE**. This is the key insight of this document, so let us make it concrete in the Dirac notation we just built.

### Dualizing is solving a PDE

Take the reference inner product to be the $L^2$ one, $\braket{f\mid g}_{L^2} := \int fg\,dx$. We will adopt the $H^1$ inner product as our metric for the deformation (remember the discussion above about two inner products being relevant in shape opt).

Integrating by parts (assuming decay at infinity)

$$\braket{f\mid g}_{H^1} = \int \big(fg + f'g'\big)\,dx = \int f\,(1-\partial_x^2)g\,dx = \bra f \hat A \ket g,\qquad \hat A := 1-\partial_x^2,$$

where the last pairing is the plain $L^2$ one. We reach a simple but useful conclusion: **the $H^1$ geometry is the $L^2$ geometry with a single operator $\hat A$ inserted**,

$$\braket{\,\cdot\,\mid\,\cdot\,}_{H^1} = \bra{\,\cdot\,}\hat A\ket{\,\cdot\,}_{L^2}.$$

This $\hat A$ is the exact infinite-dimensional analogue of the metric $\mathbf g$: it is self-adjoint and positive — the two properties that made $g_{ab}$ a legitimate inner product — and it is what "weighs" the pairing. In finite dimensions $\mathbf g$ was a matrix, but here it "becomes" a differential operator.

A functional rarely arrives already wearing the $H^1$ costume; it arrives as a density we integrate against. Say we are handed $g$, so the functional is $\Phi = \bra g \cdot_{L^2}$, acting by $\Phi(\ket f) = \braket{g\mid f}_{L^2} = \int gf\,dx$. "Finding its dual" means finding the vector $\ket v \in H^1$ that represents *this same functional* in the $H^1$ geometry:

$$\braket{v\mid f}_{H^1} = \braket{g\mid f}_{L^2}\qquad \text{for all } f.$$

> This last line trips people up: the two sides use *different* inner products, and that is the whole point, not a slip. The right-hand side is not a modelling choice — it is simply how the functional $\Phi$ was *handed* to us, as $L^2$-integration against $g$. The left-hand side is us *choosing* to re-express that same number through the $H^1$ product. One fixed functional, two geometries: the equation just says both representatives return the value $\Phi(f)$ on every $f$.

Insert the operator identity on the left and use that $\hat A$ is self-adjoint:

$$\bra v \hat A \ket f_{L^2} = \braket{g\mid f}_{L^2}\ \ \forall f \quad\Longrightarrow\quad \hat A \ket v = \ket g \quad\Longleftrightarrow\quad (1-\partial_x^2)\,v = g.$$

So the representative is $\ket v = \hat A^{-1}\ket g$, and

**representing a functional is applying $\hat A^{-1}$; and when $\hat A$ is a differential operator, applying $\hat A^{-1}$ is solving a PDE** — here $v = G * g$ with the Green's function $G(x) = \tfrac12 e^{-|x|}$.

The contrast is what makes it land. Under the $L^2$ metric, $\hat A = \mathbb 1$: the two pairings coincide, the representative of $\bra g$ is just $\ket g$, and dualizing costs nothing. The PDE appears *precisely because* the $H^1$ product weighs derivatives, i.e. because $\hat A \neq \mathbb 1$.

The sharpest single example is to dualize the most singular functional we have: point evaluation. The bra $\bra{x_0}$ acts by $\braket{x_0\mid f} = f(x_0)$; its $H^1$ representative $\ket{K_{x_0}}$ must satisfy $\braket{K_{x_0}\mid f}_{H^1} = f(x_0)$, and the same one line gives $\hat A\ket{K_{x_0}} = \ket{x_0}$, that is

$$(1-\partial_x^2)\,K_{x_0}(x) = \delta(x-x_0),\qquad K_{x_0}(x) = \tfrac12 e^{-|x-x_0|}.$$

The dual of "evaluate at $x_0$" is literally the solution of a PDE with a point source — a Green's function. As a bonus, $\braket{K_{x_0}\mid K_{x_1}}_{H^1} = K_{x_0}(x_1)$, the reproducing-kernel identity.

In a sentence: **the Riesz map hides an operator $\hat A$ inside the inner product; turning a vector into the functional it represents is applying $\hat A$, and turning a functional back into its representative is inverting $\hat A$ — which, for the differential $\hat A$ of a Sobolev inner product, is solving a boundary-value problem** (with a delta source when the functional is a point evaluation). This is the continuous mirror of the finite-dimensional mass/stiffness solve from before, and it is exactly the Hilbertian regularization we lean on for shape gradients.


----

Yes — you've put your finger on exactly the right subtlety. The catch is that "dual" is doing two different jobs, and they only coincide in $L^2$. Let me separate them.

Two things both called "dual"
(A) The duality pairing / dual-basis sense — metric-free.
The evaluation functional $E_x : f \mapsto f(x)$ is a covector, full stop. It's defined by how it acts on functions, not by any inner product. In the doc's dictionary this is the continuous analogue of the dual basis $\boldsymbol\epsilon^a$, which is fixed by $\boldsymbol\epsilon^a(\mathbf e_b)=\delta^a_b$ — a purely basis-vs-dual-basis relation, no metric anywhere. Correspondingly,
$$\braket{x\mid y}=\delta(x-y),\qquad \braket{x\mid f}=f(x)$$
require no inner product to make sense. In this sense $\bra x$ is dual to $\ket x = \delta_x$ always, $L^2$ or not.

(B) The Riesz representative sense — metric-dependent.
Here "the dual of the vector $\ket x$" means: take the vector $\delta_x$, and find the covector it represents through the inner product, $\ket x \mapsto \langle \delta_x, \cdot,\rangle$. Under $L^2$,
$$\langle \delta_x, f\rangle_{L^2} = \int \delta(y-x)f(y),dy = f(x) = E_x(f),$$
so the $L^2$-Riesz partner of $\delta_x$ is exactly evaluation. This is the sense in which standard Dirac notation writes $\bra x$ "as the bra belonging to $\ket x$" — QM's $\bra\psi$ always means the $L^2$-conjugate of $\ket\psi$. This step, and only this step, used $L^2$.

So: your statement is right, in sense (B)
The identification evaluation $\leftrightarrow \delta_x$ is an $L^2$ fact. Keep the covector $E_x$ (evaluation) fixed but switch the metric to $H^1$, and its Riesz representative is no longer $\delta_x$ — it's precisely the Green's function we just computed:
$$\langle K_x, f\rangle_{H^1} = f(x),\qquad \hat A K_x = \delta_x \ \Rightarrow\ K_x(y)=\tfrac12 e^{-|y-x|}.$$
So under $H^1$, evaluation is Riesz-dual to $K_x$, not to $\delta_x$. And notice the payoff: $K_x$ is an honest $H^1$ function, whereas the $L^2$ "representative" $\delta_x$ never even lived in the space. Changing the metric heals the singularity.

Why they collapse in $L^2$
The two senses agree exactly when the primal basis is orthonormal, because then the metric is the identity and the dual-basis element already is the Riesz representative. The position kets are $L^2$-orthonormal in the delta sense, $\braket{x\mid y}{L^2}=\delta(x-y)$, so (A) and (B) coincide. Under $H^1$ they are not orthonormal — their Gram "matrix" is $\braket{x\mid y}{H^1} = (1-\partial_x^2)\delta(x-y) \neq \delta(x-y)$ — so dual-basis $\bra x$ and Riesz-dual of $\ket x$ split apart.

This is the very same collapse as $\nabla J = dJ$ in $\R^n$ under the identity metric: the covector and its representing vector share components only when $g = \mathbb 1$.

One notational hazard worth flagging: because Dirac's $\bra x$ silently means "$L^2$-conjugate of $\ket x$," the notation itself bakes in the $L^2$ metric. When you move to $H^1$ it's cleaner to keep the covector abstract (call it $E_x$ or $\bra x$ as a fixed functional) and let only its representative vector carry the metric label — $\delta_x$ for $L^2$, $K_x$ for $H^1$. Want me to add a short remark to that effect right after the point-evaluation example? It would pre-empt exactly the confusion you just raised.