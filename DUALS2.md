
# Dual vector spaces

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

Let's focus on *up and down* index notation. A vector in $V$ is written as a linear combination of the basis $\{e_a\}$ with “indices upstairs”:

$$
\mathbf u=\sum_a u^a \mathbf{e}_a
$$

> In this text, we will *not* employ Einstein equation, where we get rid of the summation sign when there are repeated indices. I think it is a fairly low price to pay to keep the sums. If you are a long-term user of implied summation notation, feel free to use it in your notes.

In contrast, covectors in the dual space $V^*$  are written with **downstairs** indices:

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



## Infinite-dimensions

The infinite-dimensional vector spaces that interest us in FEA are all **(real) Hilbert spaces**. Without getting too technical, these are spaces with inner products, and as such they inherit many of the nice properties of finite-dimensional spaces.

The existence of a vector's dual is also true for Hilbert spaces, through the so-called Riesz representation theorem. In a real Hilbert space $\mathcal H$, equipped with an inner product $\langle\cdot,\cdot\rangle$ one also finds that for any (continuous) linear functional $\varphi \in \mathcal H'$ there exists a **Riesz representation** $v \in \mathcal H$ such that 

$$
\varphi(u)=\langle v, u\rangle\quad\forall u \in \mathcal H.
$$

Hence, as long as we live in Hilbert spaces, we can always count on this representation and move back and forward between a vector and a linear form.

> An attentive reader will note we wrote $\mathcal H'$ and not $\mathcal H^*$ for the dual. The latter exists and is the space of all linear functionals; the former is the subset of all *continuous/bounded* functionals, which are much more useful. From now on, you may think of all functionals as living on this space.

The types of Hilbert spaces that we care about are **function** spaces:
* $L^2(\Omega)$: the function space of square-integrable functions, with inner product $$\langle f,g \rangle_{L^2(\Omega)} = \int_\Omega f(x) g(x) dx$$
* $H^1(\Omega)$: the space of functions whose square and square (weak) derivatives are integrable, with inner product $$\langle f, g \rangle_{H^1(\Omega)} = \int_\Omega (f(x)g(x)+ \nabla f(x)\cdot \nabla g(x)) dx$$
* $H_0^1(\Omega)$: the subspace of $H^1(\Omega)$ with null Dirichlet conditions. In this subspace, an equivalent inner product is just $$\langle f, g \rangle_{H^1_0(\Omega)} = \int_\Omega  \nabla f(x)\cdot \nabla g(x) dx$$

> Strictly speaking, these are spaces of *equivalence classes* of functions, for almost-everywhere equality. Such a distinction will be of no interest to us.

Linear operators living in the duals are *functionals* that eat a function and output a number. For example, the map $S:L^2(\R)\to\R$ given by

$$
f \mapsto S[f] =\int_\R f(x) e^{-x^2}dx
$$

is linear on the argument $f$.

---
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

  * Fourier basis in $[0, 2\pi]$: TODO
  * Hermite polynomials in $\mathbb R$: TODO


* A **_continuous "basis"_**: this notion is based on the definition of the Dirac delta "function": 

  $$\int_\mathbf{R} f(y) \delta(x-y) dy = f(x),$$
  
  i.e. it "picks up" the value of $f$ at $y$. Rewrite this identity as 
  
  $$f = \int dy \;f^y \boldsymbol \delta_y$$
  
  with $f^y = f(y)$ and $\boldsymbol \delta_y(x) =\delta(x-y)$. Now strain your eyes to see the parallelism with a regular basis expansion:
  
  $$
  \begin{align*}
  f &= &\int dx \quad & f^x &\boldsymbol \delta_x \\
  \mathbf u &= &\sum_a \quad &u^a &\mathbf e_a\\
  \end{align*}$$
  
  The reason this analogy is only formal (hence the quotation marks around "basis" above) is because the Dirac delta is not a function, but a distribution: **it lives outside the Hilbert space**. To make this notion rigorous, one has to introduce the concept of a Gelfand triple and rigged Hilbert spaces, which we won't; we will settle, as do most physicists, with thinking about continuous bases.

### What basis type do we care about the most?

It may seem intuitive to use Hilbert bases. After all, they provide a well-behaved, *discrete* way to represent a function, namely its coefficients $\{f_n\}_{n\in\mathbb N}$, and don't require extra structure outside the Hilbert space like continuous bases do.

However, in FEA, the "native" inner product of the space $\langle\cdot,\cdot\rangle$ may not be what we care about

> TODO: expand
## Continuous basis calculus

Let's get one thing straight: this section is **handwavy** when it comes to precise mathematics. The proper definitions lies in the theory of distributions, namely of rigged Hilbert spaces with Schwartz functions and tempered distributions. This is a fun subject and I recommend very strongly.

For simplicity, we focus on square-integrable functions defined on the real line, $\mathcal H = L^2(\mathbb R)$.

> More precisely, we focus on the proper subset $\mathcal S(\mathbb R) \subset L^2(\mathbb R)$ of Schwartz functions, which are defined as the $C^\infty$ functions whose derivatives decay faster than any polynomials. A classic example is $e^{-x^2}$.


**We will _not_ follow standard notation here**. Two camps exist (that I know of):
* Quantum mechanics, which makes use of Dirac's 1939 bra-ket notation
* Pure mathematics, which runs away from index notations and is very proper into specifying where each entity lives.

Instead, we want a notation that naturally generalizes the index-based notation introduced for finite-dimensional spaces, while not being pedantic. The way to do this will be to slightly devate from Dirac notation, writing a 1-1 mapping to it.

### Lightning intro to Dirac notation

* Functions in our space are written as $\ket f$ (read as "ket f"), to emphasize that these are **vectors**
* The Dirac delta, which picks up point $x$, is denoted as a *vector* $\ket x$ 
  * We write it as a vector, even though we have established above that this is really a distribution, and does not live in $\mathcal H$.
* Its dual $\bra x$ (read "bra $x$") is the linear map that, when acting on a function $\ket f$, takes it to the number $f(x)$: $$\braket {x \mid f} :=f(x)$$
  * Same as $\ket x$, this is not really a proper co-vector. In fact, $f(x)$ isn't even well-defined for $L^2$ functions, so it is implicitly assumed here we are using the Schwartz space subset of $L^2$ for which this notion is defined. Then, $\bra x$ lives in the space of tempered distributions, $\mathcal S'(\mathbb R)$.

We are now in position to "expand" a function $f$ in the position "basis" (this is the last time I use so many quotation marks; from now on they are implied). We write

$$\ket f= \int_\mathbb{R} \braket{x \mid f} \ket x dx$$

Finally, a dual vector $\bra g$ (which is a linear operator) acts on a vector $\ket f$ through a "bra-ket": 

$$\braket{g \mid f} := \bra g (\ket f)  = \int_\mathbb R g(x) f(x) dx.$$

> In quantum mechanics, it would be $\bar g$, its complex conjugate, in the integral. Since we only deal with real spaces here, there is no difference.


### Mapping to indices

We will write $\boldsymbol \delta_x$ to represent the Delta basis function $\delta(x-y) = \ket x$. This maintains the "index downstairs for basis functions" spirit we had in finite dimensions, where we write the basis as $\mathbf e_a$. 

For the dual basis $\bra x$, a natural choice is to write $\boldsymbol \delta^x$, so that $$\boldsymbol\delta^x (f)=f(x)\equiv f^x$$

where we've introduced a consistent "upstairs" index to denote $$ taking a value at $x$. 

A vector / function can then be naturally expanded as $$f=\int_\mathbb R dy\;\, f^y \boldsymbol \delta_y.$$

Let's consider the inner product; for the time being, ignore that you know that $\langle f, g\rangle = \int f(x)g(x) dx$. Instead, proceed formally: let $g = \int dx\, g^x \boldsymbol \delta_x$, and think of the inner product as a bilinear operation that can pass through "sums" (integrals) and coefficients (like $f(x)$). Then

$$\begin{align*}
\braket{f,g} &= \left\langle \int dy \, f^y \boldsymbol\delta_y , \int dx \, g^x \boldsymbol\delta_x\right\rangle \\
&=\iint dy \, dx \, f^y g^x \langle \boldsymbol\delta_y, \boldsymbol\delta_x \rangle
\end{align*}$$

If we *define*

$$\boxed{\braket{\boldsymbol\delta_x, \boldsymbol\delta_y}\equiv \delta(x-y)}$$

then we retrieve the $L^2$ inner product:

$$\langle f, g\rangle = \iint dy\,dx\, f(y) g(x) \delta(x-y) = \int dx \, f(x)g(x) \checkmark.$$

Let us summarize the analogies so far into a table:
| **Finite-dimensional**             | **Dirac notation** | **Our notation**
| --- | --- |---|
| index $a\in\{1,\dots,n\}$          | $x\in\mathbb{R}$                | Same as Dirac
| vector $v$                         | Function $\ket f$               | Function $f$
| sum $\sum_a$                       | integral $\int_{\mathbb{R}} dx$ | Same as Dirac
| component $u^a$                    | $f(x)\equiv \braket{x \mid f}$  | $f^{x} \equiv f(x)$
| basis vector $\mathbf e_a$         | $\ket x$                        | $\boldsymbol \delta_x$
| Kronecker delta $\delta^a_b$       | Dirac delta $\delta(x-y)$       | Same as Dirac
| dual basis $\boldsymbol\epsilon^a$ | $\bra x$                        | $\boldsymbol\delta^x$


### Can we raise and lower indices?

Having finished the introduction, we can now ask: how much of the machinery we developed for the finite case can be ported? 

One important question is that of finding duals: given a vector space $V$ equipped with a basis $\mathbf e_a$, we learned how to construct a dual basis in the dual; then, we learned how to construct the Gram matrix $g_{ab}$ and used its inverse to map a vector $\mathbf u = \sum_a u^a \mathbf e_a$ to its dual $\boldsymbol u = \sum_a u_a \boldsymbol \epsilon^a$ with coefficients 

$$u_a = \sum_b g_{ab} u^b.$$

Then, we ask in the infinite-dimensional case: given $f^x$, how can I find $f_x$?

Above, we discused the space $L^2(\mathbb R$) or, more precisely, $L^2(\mathbb R, dx$) with the canonical measure. In fact, we can write the intermediate expression $$\langle f, g\rangle = \iint dx \, dy \, f^x g^y \langle \boldsymbol\delta_x, \boldsymbol\delta_y \rangle$$
as
$$\langle f, g\rangle = \iint dx \, dy \, g_{xy} f^x g^y,\qquad g_{xy} \equiv \langle \boldsymbol\delta_x, \boldsymbol\delta_y \rangle$$
with a "Gram matrix" $g_{xy}$ which is, in a way, the most trivial one. 

One very simple generaization would be to consider $L^2(\mathbb R, w \ dx)$ where the measure has a weight. 