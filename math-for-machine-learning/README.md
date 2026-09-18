# Mathematics for Machine Learning: First-Principles Portfolio

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![NumPy](https://img.shields.io/badge/numpy-1.24+-green.svg)](https://numpy.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> *"A certificate verifies that you studied mathematics; a mathematically substantial portfolio demonstrates that you can actually invent, debug, and reason with it."*

This repository is an independent technical study and research-grade portfolio implementing the mathematical foundations of modern Machine Learning, Deep Learning, and Representation Learning **strictly from first principles**.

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

---

## 🚀 Getting Started

### Prerequisites
Make sure you have Python 3.10+ installed with scientific libraries:
```bash
pip install numpy scipy matplotlib torch jupyter nbformat
```

### Running the Notebooks
Launch Jupyter Lab / Notebook from this directory:
```bash
jupyter lab
```
Navigate to `01_linear_algebra/` to begin with `vector_spaces.ipynb`.

---

## 📜 Resume Bullet Demonstration

For graduate admissions (SFU, Waterloo, Queen's, US Top-tier) and research positions:

> **Mathematical Foundations for Machine Learning — Independent Research Project**
> * Implemented SVD, Moore-Penrose pseudoinverse, QR decomposition, and PCA from first principles; validated against NumPy and PyTorch under floating-point tolerances ($\epsilon < 10^{-10}$).
> * Investigated low-rank matrix approximations (Eckart-Young Theorem) with applications to Low-Rank Adaptation (LoRA) parameter-efficient fine-tuning.
> * Derived and analyzed the 4 fundamental subspaces of linear transformations, connecting nullspace geometries to representation invariance and adversarial directions in neural networks.
> * Formulated unconstrained and constrained optimization algorithms (Gauss-Newton, Levenberg-Marquardt, KKT duality) with geometric loss-landscape visualizations.
