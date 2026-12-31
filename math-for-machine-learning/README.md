# Mathematics for Machine Learning: First-Principles Portfolio

[![Python 3.12 tested](https://img.shields.io/badge/Python-3.12%20tested-blue.svg)](../START_HERE.md#run-locally)
[![NumPy](https://img.shields.io/badge/numpy-1.24+-green.svg)](https://numpy.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](../LICENSE)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nisaral/Casual_dynamical_AI/blob/main/math-for-machine-learning/01_linear_algebra/vector_spaces.ipynb)

> *"A certificate verifies that you studied mathematics; a mathematically substantial portfolio demonstrates that you can actually invent, debug, and reason with it."*

This is a first-principles learning portfolio for the mathematical foundations of
machine learning. Derive the algorithms, implement them in NumPy, and check them
against independent numerical references before connecting them to ML applications.

**New to the series?** [Start here](../START_HERE.md) for prerequisites and learning
paths, or use [the complete notebook / Colab index](../START_HERE.md#notebook-index).
All 17 math notebooks are implemented and the repository is [MIT-licensed](../LICENSE).
Keep the license notice when reusing the material; external references and software
retain their own licenses.

---

## 🎯 Pedagogical Framework: The 5-Step Loop

Every notebook in this portfolio adheres to an uncompromising 5-step research cycle:

```
┌─────────────────────────────────────────────────────────────┐
│ 1. DERIVE IT                                                │
│    Rigorous theorem formulations, geometric intuition,     │
│    and complete step-by-step mathematical proofs.           │
└──────────────────────────────┬──────────────────────────────┘
                               ▼
┌─────────────────────────────────────────────────────────────┐
│ 2. IMPLEMENT FROM SCRATCH                                   │
│    Pure NumPy/Python implementations with explicit linear   │
│    algebra routines (no high-level black-box solvers).       │
└──────────────────────────────┬──────────────────────────────┘
                               ▼
┌─────────────────────────────────────────────────────────────┐
│ 3. BENCHMARK & VERIFY                                       │
│    Direct numerical equivalence checks against NumPy,       │
│    SciPy, and PyTorch (relative tolerances, condition test).│
└──────────────────────────────┬──────────────────────────────┘
                               ▼
┌─────────────────────────────────────────────────────────────┐
│ 4. GEOMETRIC VISUALIZATION                                  │
│    Interactive, multi-panel matplotlib figures exposing     │
│    eigen-spaces, transformations, manifolds, and ellipses.  │
└──────────────────────────────┬──────────────────────────────┘
                               ▼
┌─────────────────────────────────────────────────────────────┐
│ 5. MACHINE LEARNING APPLICATION                             │
│    Direct connection to real-world architectures: LoRA,     │
│    PCA, Hessian dynamics, invariant representations, etc.   │
└──────────────────────────────┘
```

---

## 📂 Repository Roadmap & Structure

All four modules below are implemented: **17 self-contained notebooks**. Each new
Module 02–04 notebook includes a derivation, an explicit algorithm, numerical
assertions against independent references, plots, and an ML / robotics application.
The module numbers here are separate from the parent repo's causal-dynamical phases.

| Module | Scope | Notebooks | Status |
|--------|-------|-----------|--------|
| 01 | Linear algebra and decompositions | 4 | Implemented |
| 02 | Projections, least squares, pseudoinverse, ridge | 4 | Implemented |
| 03 | Gradient, Newton, nonlinear least squares, trust regions | 5 | Implemented |
| 04 | Equality constraints, duality, KKT, SVM | 4 | Implemented |

```text
math-for-machine-learning/
│
├── 01_linear_algebra/                       # Phase 1: Vector Spaces & Decompositions
│   ├── vector_spaces.ipynb                  # Vector spaces, span, basis, RREF, linear maps
│   ├── fundamental_subspaces.ipynb          # Strang's 4 fundamental subspaces & orthogonality
│   ├── eigenvalues.ipynb                    # Eigendecomposition, spectral theorem, quadratic forms
│   └── svd_from_scratch.ipynb               # SVD derivation, Eckart-Young, LoRA & PCA
│
├── 02_least_squares/                        # Phase 2: Geometry & Inverses
│   ├── projection_geometry.ipynb            # Orthogonal projectors, distance to subspaces
│   ├── normal_equations.ipynb               # Derivation of normal equations & geometric proof
│   ├── pseudoinverse.ipynb                  # Moore-Penrose pseudoinverse & minimum-norm solutions
│   └── ridge_regression.ipynb               # Tikhonov regularization & Bayesian MAP connection
│
├── 03_optimization/                         # Phase 3: Unconstrained Optimization & Dynamics
│   ├── gradient_descent.ipynb               # Lipschitz continuity, step-sizes, Polyak momentum
│   ├── newton_method.ipynb                  # Newton-Raphson, Hessian inversion, damping
│   ├── gauss_newton.ipynb                   # Non-linear least squares approximation
│   ├── levenberg_marquardt.ipynb            # Adaptive interpolation between GD and Gauss-Newton
│   └── trust_region_dogleg.ipynb            # Powell's dogleg & trust-region radius updates
│
├── 04_constrained_optimization/             # Phase 4: Duality & Support Vector Machines
│   ├── lagrange_multipliers.ipynb           # Equality constraints & geometric gradients
│   ├── duality.ipynb                        # Primal-dual formulation, weak & strong duality, Slater's
│   ├── kkt.ipynb                            # Karush-Kuhn-Tucker optimality conditions
│   └── svm_from_scratch.ipynb               # Hard & soft margin SVM derived via quadratic programming
│
└── README.md                                # Repository Master Index
```

---

## 🔬 Syllabus Deep-Dive

### Module 01: Linear Algebra & Matrix Decompositions
* **[vector_spaces.ipynb](01_linear_algebra/vector_spaces.ipynb)**: Axiomatic vector spaces, linear combinations, span, testing linear independence via Gaussian elimination / RREF from scratch, basis, dimension, linear mappings $T(x) = Ax$, coordinate transformations, and vector algebra in word/token embeddings.
* **[fundamental_subspaces.ipynb](01_linear_algebra/fundamental_subspaces.ipynb)**: The Fundamental Theorem of Linear Algebra (Gilbert Strang). Column space $\operatorname{Col}(A)$, Row space $\operatorname{Row}(A)$, Nullspace $\operatorname{Null}(A)$, and Left Nullspace $\operatorname{Null}(A^T)$. Orthogonal decompositions $\mathbb{R}^n = \operatorname{Row}(A) \oplus \operatorname{Null}(A)$, projection matrices, and deep network representation invariances.
* **[eigenvalues.ipynb](01_linear_algebra/eigenvalues.ipynb)**: The algebraic & geometric eigenvalue problem $Av = \lambda v$, characteristic polynomials, diagonalization $A = Q\Lambda Q^{-1}$, Spectral Theorem for symmetric matrices, positive definiteness ($x^T A x > 0$), power iteration & QR algorithm from scratch, and loss landscape Hessian curvature.
* **[svd_from_scratch.ipynb](01_linear_algebra/svd_from_scratch.ipynb)**: Singular Value Decomposition $A = U\Sigma V^T$ derived geometrically as Rotation $\to$ Scaling $\to$ Rotation. Full scratch implementation using symmetric eigendecomposition of $A^T A$, Eckart-Young-Mirsky optimal low-rank matrix approximation, image compression, LoRA (Low-Rank Adaptation in LLMs), and Principal Component Analysis.

### Module 02: Least Squares, Geometry & Inverses
* **[projection_geometry.ipynb](02_least_squares/projection_geometry.ipynb)**: Two-pass Gram–Schmidt, symmetric/idempotent projectors, orthogonal residuals, and tangent-plane robot commands.
* **[normal_equations.ipynb](02_least_squares/normal_equations.ipynb)**: Partial-pivot elimination, normal-equation versus QR conditioning, and linear controlled-system identification.
* **[pseudoinverse.ipynb](02_least_squares/pseudoinverse.ipynb)**: Greville recursion, all four Penrose identities, minimum-norm solutions, and redundant-arm Jacobian control.
* **[ridge_regression.ipynb](02_least_squares/ridge_regression.ipynb)**: Tikhonov damping, SVD shrinkage, exact Gaussian MAP equivalence, and validation-selected reward heads.

### Module 03: Unconstrained Optimization & Dynamics
* **[gradient_descent.ipynb](03_optimization/gradient_descent.ipynb)**: Descent lemma, spectral stability, Polyak heavy-ball, and gradient-trained transition models.
* **[newton_method.ipynb](03_optimization/newton_method.ipynb)**: Hessian solves, descent safeguards, Armijo backtracking, and a probabilistic contact classifier.
* **[gauss_newton.ipynb](03_optimization/gauss_newton.ipynb)**: Residual linearization, analytic/finite-difference Jacobian checks, and range-only localization.
* **[levenberg_marquardt.ipynb](03_optimization/levenberg_marquardt.ipynb)**: Model-agreement damping, rank-deficient Jacobians, and saturating-actuator calibration.
* **[trust_region_dogleg.ipynb](03_optimization/trust_region_dogleg.ipynb)**: Cauchy/Newton dogleg geometry, adaptive radius, and fixed-covariance Gaussian policy KL bounds.

### Module 04: Constrained Optimization & SVMs
* **[lagrange_multipliers.ipynb](04_constrained_optimization/lagrange_multipliers.ipynb)**: Equality-constrained bordered systems, tangent-space geometry, multiplier sensitivity, and thruster allocation.
* **[duality.ipynb](04_constrained_optimization/duality.ipynb)**: Weak/strong duality, Slater's condition, projected dual ascent, and shared actuator budgets.
* **[kkt.ipynb](04_constrained_optimization/kkt.ipynb)**: All four KKT residuals, small exact active-set QPs, infeasibility/redundancy checks, and command projection.
* **[svm_from_scratch.ipynb](04_constrained_optimization/svm_from_scratch.ipynb)**: Linear SMO with true hard-margin and soft-margin modes, zero-curvature pairs, support vectors, and primal–dual verification against SciPy QP solutions.

These are educational numerical algorithms, not production replacements for LAPACK,
industrial QP solvers, or robot safety controllers. Normal equations square condition
numbers; Greville recursion is conditioning-sensitive; active-set enumeration is
exponential. Convergence and safety assumptions are stated in the notebooks.

---

## 🚀 Getting Started

### Prerequisites
Python 3.12 is recommended; the full suite is verified on Python 3.12.10.
Follow [the environment setup](../START_HERE.md#run-locally), then from the
**parent repository root**:
```bash
python -m pip install -r requirements.txt
```

### Running the Notebooks
Launch Jupyter Lab / Notebook from this directory:
```bash
jupyter lab
```
Navigate to `01_linear_algebra/` to begin with `vector_spaces.ipynb`.

### Rebuild & Verify
From the parent repository root:
```bash
python scripts/build_math_portfolio.py
python scripts/verify_math_notebooks.py --report reports/math-validation.json
```
The builder generates all 17 notebooks. Verification discovers every math notebook,
uses a fresh kernel running the invoking Python interpreter, and exits nonzero on
failure. Run the full causal-dynamical series as well with:
```bash
python scripts/execute_notebooks.py --report reports/notebook-validation.json
```
Use `--no-write` to keep stored notebook outputs unchanged (cells may still save figures).
The next research / robotics expansion is described in [the parent roadmap](../ROADMAP.md).

---

## 📜 Resume Bullet Demonstration

For graduate admissions (SFU, Waterloo, Queen's, US Top-tier) and research positions:

> **Mathematical Foundations for Machine Learning — Independent Research Project**
> * Implemented SVD, Moore-Penrose pseudoinverse, QR decomposition, and PCA from first principles; validated against NumPy and PyTorch under floating-point tolerances ($\epsilon < 10^{-10}$).
> * Investigated low-rank matrix approximations (Eckart-Young Theorem) with applications to Low-Rank Adaptation (LoRA) parameter-efficient fine-tuning.
> * Derived and analyzed the 4 fundamental subspaces of linear transformations, connecting nullspace geometries to representation invariance and adversarial directions in neural networks.
> * Formulated unconstrained and constrained optimization algorithms (Gauss-Newton, Levenberg-Marquardt, KKT duality) with geometric loss-landscape visualizations.
