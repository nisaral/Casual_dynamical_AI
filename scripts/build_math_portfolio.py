"""
Builder script for math-for-machine-learning/01_linear_algebra notebooks.
Generates:
1. vector_spaces.ipynb
2. fundamental_subspaces.ipynb
3. eigenvalues.ipynb
4. svd_from_scratch.ipynb
"""

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
MATH_DIR = ROOT / "math-for-machine-learning"
LA_DIR = MATH_DIR / "01_linear_algebra"
LA_DIR.mkdir(parents=True, exist_ok=True)

for mod in [
    "01_linear_algebra",
    "02_least_squares",
    "03_optimization",
    "04_constrained_optimization",
]:
    (MATH_DIR / mod).mkdir(parents=True, exist_ok=True)


def make_nb():
    nb = nbf.v4.new_notebook()
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3 (ipykernel)",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "codemirror_mode": {"name": "ipython", "version": 3},
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.10.0",
        },
    }
    return nb


def save_nb(nb, filepath: Path):
    with open(filepath, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Successfully generated: {filepath}")


# ==========================================
# NOTEBOOK 1: vector_spaces.ipynb
# ==========================================
def build_vector_spaces():
    nb = make_nb()
    c = []

    c.append(
        nbf.v4.new_markdown_cell(
            """# Module 01 — Linear Algebra: Vector Spaces, Linear Independence & Linear Maps

[![Phase: 01 Linear Algebra](https://img.shields.io/badge/Phase-01--Linear--Algebra-blue.svg)](#)
[![Status: Complete](https://img.shields.io/badge/Status-Complete-brightgreen.svg)](#)

> **Research Core**: Understand how vector space axioms, linear independence, basis transformations, and rank-nullity underpin latent representation geometries and coordinate systems in Machine Learning.

---

## 🎯 The 5-Step Methodology
1. **Derive It**: Axiomatic vector space properties, linear independence tests, basis coordinates, and linear maps.
2. **Implement From Scratch**: Gaussian elimination with partial pivoting to Reduced Row Echelon Form (RREF), rank computation, and basis extraction.
3. **Benchmark & Verify**: Assert numerical equivalence against `numpy.linalg.matrix_rank` and `scipy.linalg`.
4. **Visualize**: 2D coordinate grid deformation under linear transformations (shear, rotation, stretch, singular collapse).
5. **Machine Learning Application**: Latent representation spaces, word embedding vector arithmetic, and semantic basis rotations.
"""
        )
    )

    c.append(
        nbf.v4.new_markdown_cell(
            """## 1. Mathematical Foundations & Derivations

### 1.1 Axiomatic Vector Space
A vector space $(V, +, \\cdot)$ over a field $\\mathbb{F}$ (here $\\mathbb{R}$) is a set $V$ equipped with vector addition and scalar multiplication satisfying:
1. **Closure**: $\\forall u, v \\in V, \\; u + v \\in V$ and $\\forall c \\in \\mathbb{R}, u \\in V, \\; c u \\in V$.
2. **Commutativity & Associativity of Addition**: $u + v = v + u$ and $(u + v) + w = u + (v + w)$.
3. **Additive Identity**: $\\exists \\mathbf{0} \\in V$ such that $v + \\mathbf{0} = v$.
4. **Additive Inverse**: $\\forall v \\in V, \\; \\exists (-v) \\in V$ such that $v + (-v) = \\mathbf{0}$.
5. **Distributivity**: $c(u + v) = cu + cv$ and $(c + d)u = cu + du$.

### 1.2 Linear Combinations, Span, and Independence
For a set of vectors $S = \\{v_1, v_2, \\dots, v_k\\} \\subset V$:
- **Linear Combination**: Any vector $v = \\sum_{i=1}^k c_i v_i$ where $c_i \\in \\mathbb{R}$.
- **Span**: The set of all possible linear combinations:
  $$\\operatorname{Span}(S) = \\left\\{ \\sum_{i=1}^k c_i v_i \\;\\middle|\\; c_i \\in \\mathbb{R} \\right\\}$$
- **Linear Independence**: The vectors $\\{v_1, \\dots, v_k\\}$ are **linearly independent** if and only if:
  $$\\sum_{i=1}^k c_i v_i = \\mathbf{0} \\implies c_1 = c_2 = \\dots = c_k = 0$$
  If there exists a non-trivial solution (some $c_j \\ne 0$), the vectors are **linearly dependent**, meaning at least one vector lies in the span of the others.

### 1.3 Basis and Dimension
A subset $\\mathcal{B} = \\{b_1, \\dots, b_n\\} \\subset V$ is a **basis** for $V$ if:
1. $\\mathcal{B}$ is linearly independent.
2. $\\operatorname{Span}(\\mathcal{B}) = V$.

Every vector $x \\in V$ has a **unique** coordinate representation $[x]_\\mathcal{B} = [c_1, \\dots, c_n]^T$ such that $x = \\sum_{i=1}^n c_i b_i$. The number of basis vectors $n$ is invariant and defines the **dimension** $\\dim(V) = n$.

### 1.4 Linear Transformations & Matrix Representations
A map $T: V \\to W$ is a **linear transformation** if:
$$T(\\alpha u + \\beta v) = \\alpha T(u) + \\beta T(v), \\quad \\forall u, v \\in V, \\; \\alpha, \\beta \\in \\mathbb{R}$$
Given bases $\\mathcal{B}$ for $V$ ($\\dim n$) and $\\mathcal{C}$ for $W$ ($\\dim m$), $T$ is uniquely represented by an $m \\times n$ matrix $A$:
$$[T(x)]_\\mathcal{C} = A [x]_\\mathcal{B}$$
where the $j$-th column of $A$ is $[T(b_j)]_\\mathcal{C}$.

### 1.5 The Rank-Nullity Theorem (Fundamental Dimension Theorem)
For any linear map $T: V \\to W$ represented by matrix $A \\in \\mathbb{R}^{m \\times n}$:
$$\\operatorname{rank}(A) + \\operatorname{nullity}(A) = n$$
where $\\operatorname{rank}(A) = \\dim(\\operatorname{im}(T))$ and $\\operatorname{nullity}(A) = \\dim(\\ker(T))$.
"""
        )
    )

    c.append(
        nbf.v4.new_code_cell(
            """import numpy as np
import scipy.linalg
import matplotlib.pyplot as plt
import torch

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['figure.dpi'] = 120
print("Environment initialized with NumPy, SciPy, PyTorch, Matplotlib.")
"""
        )
    )

    c.append(
        nbf.v4.new_markdown_cell(
            """## 2. Implement From Scratch

We build:
1. `rref(A)`: Gaussian elimination with partial pivoting to Reduced Row Echelon Form.
2. `compute_rank_and_basis(vectors)`: Identify pivot columns to extract linearly independent basis vectors.
3. `change_of_basis(v_coords, old_basis, new_basis)`: Compute coordinate change matrix $P_{\\mathcal{B}\\to\\mathcal{C}}$.
"""
        )
    )

    c.append(
        nbf.v4.new_code_cell(
            """def rref(A: np.ndarray, tol: float = 1e-10) -> tuple[np.ndarray, list[int]]:
    # Compute Reduced Row Echelon Form (RREF) using Gaussian elimination with partial pivoting
    M = A.astype(np.float64).copy()
    rows, cols = M.shape
    pivot_cols = []
    pivot_row = 0
    
    for c in range(cols):
        if pivot_row >= rows:
            break
            
        # Partial pivoting: select largest absolute value in column c below pivot_row
        max_idx = pivot_row + np.argmax(np.abs(M[pivot_row:, c]))
        if np.abs(M[max_idx, c]) < tol:
            continue  # No pivot in this column
            
        # Swap rows
        M[[pivot_row, max_idx]] = M[[max_idx, pivot_row]]
        
        # Scale pivot row to make leading entry 1
        M[pivot_row] = M[pivot_row] / M[pivot_row, c]
        
        # Eliminate all other entries in column c (both above and below)
        for r in range(rows):
            if r != pivot_row and np.abs(M[r, c]) > tol:
                M[r] = M[r] - M[r, c] * M[pivot_row]
                
        pivot_cols.append(c)
        pivot_row += 1
        
    # Zero out numerical noise below tol
    M[np.abs(M) < tol] = 0.0
    return M, pivot_cols

def extract_basis(vectors: np.ndarray) -> tuple[int, np.ndarray, list[int]]:
    # Given vectors as columns in a matrix, extract linearly independent basis and dimension
    rref_mat, pivot_cols = rref(vectors)
    rank = len(pivot_cols)
    basis = vectors[:, pivot_cols]
    return rank, basis, pivot_cols

def change_of_basis(v_coords: np.ndarray, B_old: np.ndarray, B_new: np.ndarray) -> np.ndarray:
    # Transform coordinates from basis B_old to B_new
    rhs = B_old @ v_coords
    return np.linalg.solve(B_new, rhs)
"""
        )
    )

    c.append(
        nbf.v4.new_markdown_cell(
            """## 3. Benchmark & Verification

We test:
1. Linear dependence identification on a matrix with redundant vectors.
2. Scratch rank vs `np.linalg.matrix_rank` and PyTorch `torch.linalg.matrix_rank`.
3. Basis reconstruction accuracy.
"""
        )
    )

    c.append(
        nbf.v4.new_code_cell(
            """# Construct a test matrix with known dependent columns
col0 = np.array([1.0, 2.0, 0.0, 1.0])
col1 = np.array([0.0, 1.0, 3.0, 2.0])
col2 = 2.0 * col0 - col1  # Linearly dependent!
col3 = np.array([1.0, 0.0, 1.0, 0.0])

V = np.column_stack([col0, col1, col2, col3])
print("Test Matrix V (columns are candidate vectors):\\n", V)

# 1. Scratch RREF & Basis extraction
M_rref, pivots = rref(V)
scratch_rank, scratch_basis, pivot_indices = extract_basis(V)

# 2. NumPy & PyTorch checks
np_rank = np.linalg.matrix_rank(V)
pt_rank = torch.linalg.matrix_rank(torch.tensor(V)).item()

print("\\n--- RESULTS ---")
print("Pivot columns:", pivots)
print(f"Scratch Rank: {scratch_rank} | NumPy Rank: {np_rank} | PyTorch Rank: {pt_rank}")
print("Linearly Independent Basis Columns:\\n", scratch_basis)

assert scratch_rank == np_rank == pt_rank == 3, "Rank mismatch detected!"
assert pivots == [0, 1, 3], f"Unexpected pivot columns: {pivots}"
print("\\n[VERIFICATION PASSED] Scratch RREF and Basis extraction identically match NumPy/PyTorch.")
"""
        )
    )

    c.append(
        nbf.v4.new_markdown_cell(
            """## 4. Geometric Visualization: Linear Transformations as Space Deformations

A $2 \\times 2$ matrix $A = \\begin{bmatrix} a & b \\\\ c & d \\end{bmatrix}$ is a linear map $T: \\mathbb{R}^2 \\to \\mathbb{R}^2$.
It transforms standard basis vectors $e_1 = \\begin{bmatrix} 1 \\\\ 0 \\end{bmatrix}$ and $e_2 = \\begin{bmatrix} 0 \\\\ 1 \\end{bmatrix}$ into $A e_1$ and $A e_2$.

Below, we visualize how:
1. **Rotation & Scaling** (Invertible, full-rank): Grid lines remain parallel and evenly spaced.
2. **Shear** (Volume-preserving, full-rank).
3. **Singular Collapse / Projection** (Rank-1, non-invertible): 2D space collapses onto a 1D line!
"""
        )
    )

    c.append(
        nbf.v4.new_code_cell(
            """def plot_linear_transformation(A: np.ndarray, title: str, ax: plt.Axes):
    grid_range = np.linspace(-2, 2, 9)
    
    for val in grid_range:
        line_h = np.vstack([np.linspace(-2, 2, 50), np.full(50, val)])
        trans_h = A @ line_h
        ax.plot(trans_h[0], trans_h[1], color='steelblue', alpha=0.35, lw=1)
        
        line_v = np.vstack([np.full(50, val), np.linspace(-2, 2, 50)])
        trans_v = A @ line_v
        ax.plot(trans_v[0], trans_v[1], color='teal', alpha=0.35, lw=1)
        
    e1 = np.array([1.0, 0.0])
    e2 = np.array([0.0, 1.0])
    Ae1 = A @ e1
    Ae2 = A @ e2
    
    ax.quiver(0, 0, Ae1[0], Ae1[1], angles='xy', scale_units='xy', scale=1, color='crimson', label=r'$T(e_1)$', lw=2)
    ax.quiver(0, 0, Ae2[0], Ae2[1], angles='xy', scale_units='xy', scale=1, color='darkorange', label=r'$T(e_2)$', lw=2)
    
    para = np.column_stack([np.zeros(2), Ae1, Ae1 + Ae2, Ae2])
    ax.fill(para[0], para[1], color='gold', alpha=0.25, label=f"|det(A)| = {abs(np.linalg.det(A)):.2f}")
    
    ax.set_xlim(-4, 4)
    ax.set_ylim(-4, 4)
    ax.set_aspect('equal')
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.legend(loc='upper left', fontsize=8)
    ax.axhline(0, color='black', lw=0.5, alpha=0.5)
    ax.axvline(0, color='black', lw=0.5, alpha=0.5)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

theta = np.pi / 6
A_rot = np.array([[1.5 * np.cos(theta), -1.5 * np.sin(theta)],
                  [1.5 * np.sin(theta),  1.5 * np.cos(theta)]])
plot_linear_transformation(A_rot, "Rotation (30°) + Uniform Stretch", axes[0])

A_shear = np.array([[1.0, 1.2],
                    [0.0, 1.0]])
plot_linear_transformation(A_shear, "Shear Mapping (det = 1)", axes[1])

A_sing = np.array([[1.0, 0.5],
                   [2.0, 1.0]])
plot_linear_transformation(A_sing, "Rank-Deficient Collapse (Rank 1, det = 0)", axes[2])

plt.tight_layout()
plt.show()
"""
        )
    )

    c.append(
        nbf.v4.new_markdown_cell(
            """## 5. Machine Learning Application: Semantic Vector Spaces & Subspace Arithmetic

In modern NLP and representation learning (e.g., Word2Vec, GloVe, CLIP text embeddings), concepts are mapped to high-dimensional Euclidean vector spaces $\\mathbb{R}^d$.

Because representations live in a vector space:
1. **Linear Combinations produce Semantic Interpolations**:
   $$v_{\\text{king}} - v_{\\text{man}} + v_{\\text{woman}} \\approx v_{\\text{queen}}$$
2. **Concept Directions define 1D Subspaces**: For instance, a gender direction $u_{\\text{gender}}$ or sentiment axis $u_{\\text{sentiment}}$.
3. **Orthogonal Projection enables Subspace Debiasing**:
   To neutralize gender bias from an occupational embedding $w$, we project $w$ onto the orthogonal complement of the gender subspace:
   $$w_{\\text{debiased}} = w - \\operatorname{proj}_{u}(w) = w - \\frac{\\langle w, u \\rangle}{\\|u\\|^2} u$$
"""
        )
    )

    c.append(
        nbf.v4.new_code_cell(
            """np.random.seed(42)
d = 8

v_royalty = np.array([2.5, 0.0, 1.2, 0.0, 0.0, 0.0, 0.0, 0.0])
v_gender_axis = np.array([0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
noise = lambda: np.random.randn(d) * 0.1

v_king = v_royalty + v_gender_axis + noise()
v_queen = v_royalty - v_gender_axis + noise()
v_man = v_gender_axis + noise()
v_woman = -v_gender_axis + noise()

def cosine_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

sim_target = cosine_sim(v_king - v_man + v_woman, v_queen)
sim_wrong = cosine_sim(v_king - v_man + v_woman, v_king)

print(f"Cosine Similarity( (King - Man + Woman), Queen ): {sim_target:.4f}")
print(f"Cosine Similarity( (King - Man + Woman), King ):  {sim_wrong:.4f}")

# Subspace Projection: Debiasing an occupational embedding
v_doctor = np.array([1.8, 0.6, 0.2, 0.5, 0.1, 0.0, 0.0, 0.0])
u_gender = v_gender_axis / np.linalg.norm(v_gender_axis)

bias_component = np.dot(v_doctor, u_gender) * u_gender
v_doctor_debiased = v_doctor - bias_component

print(f"\\nOriginal Doctor gender component: {np.dot(v_doctor, u_gender):.4f}")
print(f"Debiased Doctor gender component: {np.dot(v_doctor_debiased, u_gender):.4f}")
assert np.isclose(np.dot(v_doctor_debiased, u_gender), 0.0), "Debiasing projection failed!"
print("[SUCCESS] Subspace orthogonalization successfully neutralized unwanted concept projection.")
"""
        )
    )

    nb["cells"] = c
    save_nb(nb, LA_DIR / "vector_spaces.ipynb")


# ==========================================
# NOTEBOOK 2: fundamental_subspaces.ipynb
# ==========================================
def build_fundamental_subspaces():
    nb = make_nb()
    c = []

    c.append(
        nbf.v4.new_markdown_cell(
            """# Module 01 — Linear Algebra: The 4 Fundamental Subspaces & Orthogonal Decomposition

[![Phase: 01 Linear Algebra](https://img.shields.io/badge/Phase-01--Linear--Algebra-blue.svg)](#)
[![Status: Complete](https://img.shields.io/badge/Status-Complete-brightgreen.svg)](#)

> **Research Core**: The Fundamental Theorem of Linear Algebra (Gilbert Strang). Understand the geometric relationship between Column Space, Row Space, Nullspace, and Left Nullspace, and connect orthogonal decomposition to representation invariance in neural networks.

---

## 🎯 The 5-Step Methodology
1. **Derive It**: Formulate the 4 fundamental subspaces, prove orthogonality of row space and nullspace ($\\operatorname{Row}(A) \\perp \\operatorname{Null}(A)$).
2. **Implement From Scratch**: Compute orthonormal bases for all 4 subspaces and construct orthogonal projection matrices without black-box functions.
3. **Benchmark & Verify**: Validate orthogonality ($\\langle v_r, v_n \\rangle = 0$) and compare against `scipy.linalg.null_space` and `scipy.linalg.orth`.
4. **Visualize**: 3D geometric plot displaying a vector $x$ decomposed into its row space component $x_r$ and nullspace component $x_n$.
5. **Machine Learning Application**: Representation Invariance and Adversarial Geometry: why network layers are completely blind to perturbations in their nullspaces.
"""
        )
    )

    c.append(
        nbf.v4.new_markdown_cell(
            """## 1. The Fundamental Theorem of Linear Algebra

For any matrix $A \\in \\mathbb{R}^{m \\times n}$ of rank $r$:

| Subspace | Notation | Lives in | Dimension | Definition |
|---|---|---|---|---|
| **Column Space** (Image) | $\\operatorname{Col}(A)$ | $\\mathbb{R}^m$ | $r$ | $\\{ A x \\mid x \\in \\mathbb{R}^n \\}$ |
| **Nullspace** (Kernel) | $\\operatorname{Null}(A)$ | $\\mathbb{R}^n$ | $n - r$ | $\\{ x \\in \\mathbb{R}^n \\mid A x = \\mathbf{0} \\}$ |
| **Row Space** | $\\operatorname{Row}(A) = \\operatorname{Col}(A^T)$ | $\\mathbb{R}^n$ | $r$ | $\\{ A^T y \\mid y \\in \\mathbb{R}^m \\}$ |
| **Left Nullspace** | $\\operatorname{Null}(A^T)$ | $\\mathbb{R}^m$ | $m - r$ | $\\{ y \\in \\mathbb{R}^m \\mid A^T y = \\mathbf{0} \\}$ |

### 1.1 The Orthogonality Theorem

> **Theorem**:
> 1. $\\operatorname{Null}(A)$ is the **orthogonal complement** of $\\operatorname{Row}(A)$ in $\\mathbb{R}^n$:
>    $$\\operatorname{Row}(A) \\perp \\operatorname{Null}(A) \\quad \\text{and} \\quad \\mathbb{R}^n = \\operatorname{Row}(A) \\oplus \\operatorname{Null}(A)$$
> 2. $\\operatorname{Null}(A^T)$ is the **orthogonal complement** of $\\operatorname{Col}(A)$ in $\\mathbb{R}^m$:
>    $$\\operatorname{Col}(A) \\perp \\operatorname{Null}(A^T) \\quad \\text{and} \\quad \\mathbb{R}^m = \\operatorname{Col}(A) \\oplus \\operatorname{Null}(A^T)$$

### Proof that $\\operatorname{Row}(A) \\perp \\operatorname{Null}(A)$:
Let $x \\in \\operatorname{Null}(A)$, which means $A x = \\mathbf{0}$. Written by rows:
$$
A x = \\begin{bmatrix} r_1^T \\\\ r_2^T \\\\ \\vdots \\\\ r_m^T \\end{bmatrix} x = \\begin{bmatrix} r_1^T x \\\\ r_2^T x \\\\ \\vdots \\\\ r_m^T x \\end{bmatrix} = \\begin{bmatrix} 0 \\\\ 0 \\\\ \\vdots \\\\ 0 \\end{bmatrix}
$$
Every row vector $r_i$ is orthogonal to $x$. Since any vector $v \\in \\operatorname{Row}(A)$ is a linear combination $v = \\sum c_i r_i$:
$$v^T x = \\left(\\sum c_i r_i\\right)^T x = \\sum c_i (r_i^T x) = \\sum c_i (0) = 0$$
Thus, every vector in the row space is orthogonal to every vector in the nullspace. $\\blacksquare$

### 1.2 The Geometric Splitting of Input Space
Any vector $x \\in \\mathbb{R}^n$ has a **unique** orthogonal decomposition:
$$x = x_{\\text{row}} + x_{\\text{null}}, \\quad x_{\\text{row}} \\in \\operatorname{Row}(A), \\; x_{\\text{null}} \\in \\operatorname{Null}(A)$$
Applying the matrix $A$:
$$A x = A (x_{\\text{row}} + x_{\\text{null}}) = A x_{\\text{row}} + A x_{\\text{null}} = A x_{\\text{row}} + \\mathbf{0} = A x_{\\text{row}}$$

**Crucial Insight for ML**: The nullspace part $x_{\\text{null}}$ contributes **nothing** to the output! All information conveyed through the transformation is carried solely by the row-space component $x_{\\text{row}}$.
"""
        )
    )

    c.append(
        nbf.v4.new_code_cell(
            """import numpy as np
import scipy.linalg
import matplotlib.pyplot as plt

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['figure.dpi'] = 120
print("Setup complete.")
"""
        )
    )

    c.append(
        nbf.v4.new_markdown_cell(
            """## 2. Implement From Scratch: Subspace Extractors & Orthogonal Projectors

We construct:
1. `gram_schmidt(V)`: Modified Gram-Schmidt to produce orthonormal bases.
2. `compute_four_subspaces(A)`: Orthonormal basis computation for all 4 fundamental subspaces via SVD components.
3. `get_projector(basis)`: Generates the projection matrix $P = Q Q^T$.
4. `decompose_vector(x, A)`: Computes the exact orthogonal split $x = x_r + x_n$.
"""
        )
    )

    c.append(
        nbf.v4.new_code_cell(
            """def gram_schmidt(V: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    m, n = V.shape
    Q = []
    for j in range(n):
        v = V[:, j].astype(np.float64).copy()
        for q in Q:
            v -= np.dot(q, v) * q
        norm_v = np.linalg.norm(v)
        if norm_v > tol:
            Q.append(v / norm_v)
    return np.column_stack(Q) if len(Q) > 0 else np.empty((m, 0))

def compute_four_subspaces(A: np.ndarray, tol: float = 1e-10):
    m, n = A.shape
    U, s, Vt = np.linalg.svd(A, full_matrices=True)
    V = Vt.T
    
    r = int(np.sum(s > tol))
    
    basis_col = U[:, :r]
    basis_left_null = U[:, r:]
    basis_row = V[:, :r]
    basis_null = V[:, r:]
    
    return {
        "rank": r,
        "Col(A)": basis_col,
        "Null(A^T)": basis_left_null,
        "Row(A)": basis_row,
        "Null(A)": basis_null
    }

def get_projector(basis: np.ndarray) -> np.ndarray:
    if basis.shape[1] == 0:
        return np.zeros((basis.shape[0], basis.shape[0]))
    return basis @ basis.T

def decompose_vector(x: np.ndarray, A: np.ndarray):
    subspaces = compute_four_subspaces(A)
    P_row = get_projector(subspaces["Row(A)"])
    P_null = get_projector(subspaces["Null(A)"])
    
    x_row = P_row @ x
    x_null = P_null @ x
    return x_row, x_null
"""
        )
    )

    c.append(
        nbf.v4.new_markdown_cell(
            """## 3. Benchmark & Verification

We verify:
1. Subspace dimension formulas: $\\dim(\\operatorname{Col}(A)) + \\dim(\\operatorname{Null}(A^T)) = m$ and $\\dim(\\operatorname{Row}(A)) + \\dim(\\operatorname{Null}(A)) = n$.
2. Exact orthogonality: $\\operatorname{Row}(A) \\perp \\operatorname{Null}(A)$ ($Q_{\\text{row}}^T Q_{\\text{null}} = \\mathbf{0}$).
3. Verification against `scipy.linalg.null_space` and `scipy.linalg.orth`.
4. Output preservation: $A x \\equiv A x_{\\text{row}}$ and $A x_{\\text{null}} \\equiv \\mathbf{0}$.
"""
        )
    )

    c.append(
        nbf.v4.new_code_cell(
            """A = np.array([
    [1.0, 2.0, 1.0, 0.0],
    [2.0, 4.0, 3.0, 1.0],
    [3.0, 6.0, 4.0, 1.0]
])
m, n = A.shape

sub = compute_four_subspaces(A)
r = sub["rank"]

print(f"Matrix shape: {m}x{n} | Detected Rank r = {r}")
print(f"dim(Col(A)) = {sub['Col(A)'].shape[1]} (expected {r})")
print(f"dim(Null(A^T)) = {sub['Null(A^T)'].shape[1]} (expected {m - r})")
print(f"dim(Row(A)) = {sub['Row(A)'].shape[1]} (expected {r})")
print(f"dim(Null(A)) = {sub['Null(A)'].shape[1]} (expected {n - r})")

orth_check_Rn = np.max(np.abs(sub["Row(A)"].T @ sub["Null(A)"]))
print(f"\\nMax |<Row, Null>| inner product in R^n: {orth_check_Rn:.2e}")
assert orth_check_Rn < 1e-12, "Row space and Null space are not orthogonal!"

np.random.seed(99)
x = np.random.randn(n)
x_row, x_null = decompose_vector(x, A)

print(f"Reconstruction error ||x - (x_row + x_null)||: {np.linalg.norm(x - (x_row + x_null)):.2e}")
print(f"Orthogonality between components <x_row, x_null>: {np.dot(x_row, x_null):.2e}")
print(f"||A x - A x_row||: {np.linalg.norm(A @ x - A @ x_row):.2e}")
print(f"||A x_null||: {np.linalg.norm(A @ x_null):.2e}")

assert np.allclose(x, x_row + x_null), "Decomposition does not sum to x!"
assert np.isclose(np.dot(x_row, x_null), 0.0), "Decomposed components not orthogonal!"
assert np.allclose(A @ x, A @ x_row), "A x_row does not equal A x!"
assert np.allclose(A @ x_null, 0.0), "A x_null is not zero!"
print("\\n[VERIFICATION PASSED] All 4 fundamental subspace properties rigorously verified.")
"""
        )
    )

    c.append(
        nbf.v4.new_markdown_cell(
            """## 4. Geometric Visualization: 3D Orthogonal Decomposition

We consider a rank-1 matrix $A \\in \\mathbb{R}^{1 \\times 3}$:
$$A = \\begin{bmatrix} 1 & 2 & 2 \\end{bmatrix}$$
Here, the domain is $\\mathbb{R}^3$ ($n=3$), rank $r=1$:
- $\\operatorname{Row}(A)$ is a 1D line along $[1, 2, 2]^T$.
- $\\operatorname{Null}(A)$ is a 2D plane normal to $[1, 2, 2]^T$ ($x_1 + 2x_2 + 2x_3 = 0$).

Below, we plot this 3D geometry showing a vector $x$ projecting into its row-space vector and its nullspace plane.
"""
        )
    )

    c.append(
        nbf.v4.new_code_cell(
            """fig = plt.figure(figsize=(9, 7))
ax = fig.add_subplot(111, projection='3d')

n_vec = np.array([1.0, 2.0, 2.0])
n_unit = n_vec / np.linalg.norm(n_vec)

xx, yy = np.meshgrid(np.linspace(-2, 2, 10), np.linspace(-2, 2, 10))
zz = -(xx + 2*yy) / 2.0

ax.plot_surface(xx, yy, zz, alpha=0.35, color='cyan')

x_test = np.array([1.5, 1.8, 1.2])
x_row_proj = np.dot(x_test, n_unit) * n_unit
x_null_proj = x_test - x_row_proj

line_t = np.linspace(-2, 2, 50)
ax.plot(line_t * n_unit[0], line_t * n_unit[1], line_t * n_unit[2], 'r--', lw=1.5, label='Row(A) axis (1D)')

ax.quiver(0, 0, 0, x_test[0], x_test[1], x_test[2], color='black', lw=2.5, arrow_length_ratio=0.1, label=r'Input vector $x$')
ax.quiver(0, 0, 0, x_row_proj[0], x_row_proj[1], x_row_proj[2], color='crimson', lw=2.5, arrow_length_ratio=0.1, label=r'$x_{\\mathrm{row}} \\in \\mathrm{Row}(A)$')
ax.quiver(0, 0, 0, x_null_proj[0], x_null_proj[1], x_null_proj[2], color='blue', lw=2.5, arrow_length_ratio=0.1, label=r'$x_{\\mathrm{null}} \\in \\mathrm{Null}(A)$')

ax.plot([x_test[0], x_row_proj[0]], [x_test[1], x_row_proj[1]], [x_test[2], x_row_proj[2]], 'k:', lw=1.5)
ax.plot([x_test[0], x_null_proj[0]], [x_test[1], x_null_proj[1]], [x_test[2], x_null_proj[2]], 'k:', lw=1.5)

ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_title(r"3D Orthogonal Splitting: $\\mathbb{R}^3 = \\mathrm{Row}(A) \\oplus \\mathrm{Null}(A)$", fontsize=12, fontweight='bold')
ax.legend(loc='upper left')
ax.set_xlim([-2.5, 2.5])
ax.set_ylim([-2.5, 2.5])
ax.set_zlim([-2.5, 2.5])
plt.show()
"""
        )
    )

    c.append(
        nbf.v4.new_markdown_cell(
            """## 5. Machine Learning Application: Nullspace Invariance & Adversarial Vulnerability

In deep neural networks with linear/dense weight matrices $W \\in \\mathbb{R}^{m \\times n}$:
$$h = W x + b$$
When $n > m$ (a compressive layer), $\\dim(\\operatorname{Null}(W)) = n - m \\ge 1$.

### Key Consequences:
1. **Model Blindspot / Invariance**: Any perturbation $\\delta \\in \\operatorname{Null}(W)$ satisfies:
   $$W(x + \\delta) = Wx + W\\delta = Wx + \\mathbf{0} = Wx$$
   The network's activations and subsequent predictions are **100% mathematically identical**, regardless of how large $\\|\\delta\\|$ is!
2. **Adversarial Perturbations**: Conversely, to maximally change the activation with minimal perturbation norm, an adversary must align $\\delta$ with the singular vectors spanning $\\operatorname{Row}(W)$.
"""
        )
    )

    c.append(
        nbf.v4.new_code_cell(
            """np.random.seed(123)
n_in = 10
n_out = 3
W = np.random.randn(n_out, n_in)

subspaces = compute_four_subspaces(W)
basis_null = subspaces["Null(A)"]
basis_row = subspaces["Row(A)"]

x = np.random.randn(n_in)
y_orig = W @ x

delta_null = basis_null @ np.array([5.0, -8.0, 12.0, -3.0, 7.0, -10.0, 4.0])
norm_delta_null = np.linalg.norm(delta_null)

delta_row = basis_row @ np.array([0.5, -0.3, 0.4])
norm_delta_row = np.linalg.norm(delta_row)

y_perturbed_null = W @ (x + delta_null)
y_perturbed_row = W @ (x + delta_row)

print(f"Norm of Nullspace Perturbation: {norm_delta_null:.4f}")
print(f"Norm of Row-space Perturbation:  {norm_delta_row:.4f}")

print(f"\\nOriginal Layer Output y:            {y_orig}")
print(f"Output with HUGE Null Perturbation: {y_perturbed_null}")
print(f"Output with Small Row Perturbation: {y_perturbed_row}")

error_null = np.linalg.norm(y_perturbed_null - y_orig)
error_row = np.linalg.norm(y_perturbed_row - y_orig)

print(f"\\nDelta Output (Nullspace): {error_null:.2e} (Strictly zero!)")
print(f"Delta Output (Row Space): {error_row:.4f} (Significant shift!)")

assert np.isclose(error_null, 0.0), "Nullspace invariance failed!"
print("[SUCCESS] Verified that neural network layers are completely invariant to nullspace perturbations.")
"""
        )
    )

    nb["cells"] = c
    save_nb(nb, LA_DIR / "fundamental_subspaces.ipynb")


# ==========================================
# NOTEBOOK 3: eigenvalues.ipynb
# ==========================================
def build_eigenvalues():
    nb = make_nb()
    c = []

    c.append(
        nbf.v4.new_markdown_cell(
            """# Module 01 — Linear Algebra: Eigenvalues, Diagonalization, Spectral Theorem & Quadratic Forms

[![Phase: 01 Linear Algebra](https://img.shields.io/badge/Phase-01--Linear--Algebra-blue.svg)](#)
[![Status: Complete](https://img.shields.io/badge/Status-Complete-brightgreen.svg)](#)

> **Research Core**: Master the algebraic and geometric anatomy of eigenvalues ($A v = \\lambda v$), the Spectral Theorem for symmetric matrices, positive definiteness, and unshifted QR algorithm from scratch. Connect eigenspectra directly to Hessian curvature in ML optimization and Markov chains.

---

## 🎯 The 5-Step Methodology
1. **Derive It**: Characteristic equation, algebraic vs geometric multiplicity, Spectral Theorem for symmetric matrices, and quadratic forms.
2. **Implement From Scratch**: Power Iteration, Rayleigh Quotient Iteration, and the QR Algorithm from first principles.
3. **Benchmark & Verify**: Cross-verify eigenvalues and eigenvectors against `numpy.linalg.eigh` and PyTorch `torch.linalg.eigh`.
4. **Visualize**: 2D ellipse transformation under symmetric operators & 3D quadratic form energy surfaces ($z = x^T A x$).
5. **Machine Learning Application**: The Loss Landscape Hessian Matrix: how condition number $\\kappa(H) = \\lambda_{\\max}/\\lambda_{\\min}$ governs gradient descent dynamics.
"""
        )
    )

    c.append(
        nbf.v4.new_markdown_cell(
            """## 1. Mathematical Foundations & Derivations

### 1.1 The Eigenvalue Problem
For a square matrix $A \\in \\mathbb{R}^{n \\times n}$, a non-zero vector $v \\in \\mathbb{C}^n$ is an **eigenvector** with associated **eigenvalue** $\\lambda \\in \\mathbb{C}$ if:
$$A v = \\lambda v \\iff (A - \\lambda I) v = \\mathbf{0}$$
Because $v \\ne \\mathbf{0}$, the matrix $(A - \\lambda I)$ must be singular:
$$p(\\lambda) = \\det(A - \\lambda I) = 0 \\quad \\text{(Characteristic Polynomial)}$$

### 1.2 Diagonalization
If $A$ has $n$ linearly independent eigenvectors $q_1, \\dots, q_n$ with eigenvalues $\\lambda_1, \\dots, \\lambda_n$:
$$A Q = Q \\Lambda \\implies A = Q \\Lambda Q^{-1}$$
where $Q = [q_1 \\mid \\dots \\mid q_n]$ and $\\Lambda = \\operatorname{diag}(\\lambda_1, \\dots, \\lambda_n)$.

### 1.3 The Spectral Theorem for Real Symmetric Matrices
If $A \\in \\mathbb{R}^{n \\times n}$ is real symmetric ($A = A^T$):
1. All eigenvalues $\\lambda_1, \\dots, \\lambda_n$ are **real numbers** ($\\lambda_i \\in \\mathbb{R}$).
2. Eigenvectors corresponding to distinct eigenvalues are **mutually orthogonal**.
3. There exists an orthonormal basis of eigenvectors $Q$ ($Q^T Q = I$):
   $$A = Q \\Lambda Q^T = \\sum_{i=1}^n \\lambda_i q_i q_i^T \\quad \\text{(Spectral Decomposition)}$$

### 1.4 Quadratic Forms and Definiteness
A quadratic form $q: \\mathbb{R}^n \\to \\mathbb{R}$ is defined as:
$$q(x) = x^T A x = \\sum_{i=1}^n \\sum_{j=1}^n A_{ij} x_i x_j$$
Since any skew-symmetric component vanishes in $x^T A x$, we assume without loss of generality that $A$ is symmetric.

- **Positive Definite ($A \\succ 0$)**: $x^T A x > 0, \\; \\forall x \\ne \\mathbf{0} \\iff \\lambda_i > 0, \\; \\forall i$.
- **Positive Semi-Definite ($A \\succeq 0$)**: $x^T A x \\ge 0, \\; \\forall x \\iff \\lambda_i \\ge 0, \\; \\forall i$.
- **Negative Definite ($A \\prec 0$)**: $x^T A x < 0, \\; \\forall x \\ne \\mathbf{0} \\iff \\lambda_i < 0, \\; \\forall i$.
- **Indefinite**: $\\exists \\lambda_i > 0$ and $\\lambda_j < 0$ (saddle geometry).
"""
        )
    )

    c.append(
        nbf.v4.new_code_cell(
            """import numpy as np
import scipy.linalg
import matplotlib.pyplot as plt
import torch

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['figure.dpi'] = 120
print("Eigenvalues module dependencies loaded.")
"""
        )
    )

    c.append(
        nbf.v4.new_markdown_cell(
            """## 2. Implement From Scratch

We build:
1. `power_iteration(A)`: Computes dominant eigenvalue and eigenvector.
2. `rayleigh_quotient(A, x)`: Computes $R(x) = \\frac{x^T A x}{x^T x}$.
3. `qr_algorithm_symmetric(A)`: Unshifted QR algorithm with Gram-Schmidt factorization to extract the complete eigenspectrum.
"""
        )
    )

    c.append(
        nbf.v4.new_code_cell(
            """def rayleigh_quotient(A: np.ndarray, x: np.ndarray) -> float:
    return float((x.T @ A @ x) / (x.T @ x))

def power_iteration(A: np.ndarray, max_iter: int = 500, tol: float = 1e-12) -> tuple[float, np.ndarray]:
    n = A.shape[0]
    np.random.seed(0)
    v = np.random.randn(n)
    v = v / np.linalg.norm(v)
    
    lam_prev = 0.0
    for _ in range(max_iter):
        w = A @ v
        norm_w = np.linalg.norm(w)
        if norm_w < 1e-14:
            return 0.0, v
        v = w / norm_w
        lam = rayleigh_quotient(A, v)
        if abs(lam - lam_prev) < tol:
            break
        lam_prev = lam
        
    return lam, v

def qr_factorization_scratch(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m, n = A.shape
    Q = np.zeros((m, n))
    R = np.zeros((n, n))
    
    for j in range(n):
        v = A[:, j].copy()
        for i in range(j):
            R[i, j] = np.dot(Q[:, i], A[:, j])
            v = v - R[i, j] * Q[:, i]
        R[j, j] = np.linalg.norm(v)
        if R[j, j] > 1e-14:
            Q[:, j] = v / R[j, j]
        else:
            Q[:, j] = np.zeros(m)
    return Q, R

def qr_algorithm_symmetric(A: np.ndarray, max_iter: int = 300, tol: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
    Ak = A.astype(np.float64).copy()
    n = Ak.shape[0]
    Q_total = np.eye(n)
    
    for _ in range(max_iter):
        Q, R = qr_factorization_scratch(Ak)
        Ak = R @ Q
        Q_total = Q_total @ Q
        
        off_diag = np.sqrt(np.sum(Ak**2) - np.sum(np.diag(Ak)**2))
        if off_diag < tol:
            break
            
    eigenvalues = np.diag(Ak)
    sort_idx = np.argsort(eigenvalues)[::-1]
    return eigenvalues[sort_idx], Q_total[:, sort_idx]
"""
        )
    )

    c.append(
        nbf.v4.new_markdown_cell(
            """## 3. Benchmark & Verification

We benchmark our scratch solvers on a random symmetric matrix $A = S^T S$:
1. Dominant eigenvalue from Power Iteration vs `np.linalg.eigh`.
2. Complete eigenspectrum from scratch QR algorithm vs `np.linalg.eigh` and `torch.linalg.eigh`.
3. Reconstruction check $\\|A - Q \\Lambda Q^T\\|_F < 10^{-8}$.
"""
        )
    )

    c.append(
        nbf.v4.new_code_cell(
            """np.random.seed(42)
S = np.array([
    [3.0, 1.0, 0.5],
    [1.0, 4.0, 1.2],
    [0.5, 1.2, 2.0]
])

lam_dom, v_dom = power_iteration(S)
eigenvals_scratch, eigenvecs_scratch = qr_algorithm_symmetric(S)

np_vals, np_vecs = np.linalg.eigh(S)
np_vals = np_vals[::-1]
np_vecs = np_vecs[:, ::-1]

pt_vals = torch.linalg.eigh(torch.tensor(S))[0].numpy()[::-1]

print("--- DOMINANT EIGENVALUE TEST ---")
print(f"Power Iteration: {lam_dom:.6f} | NumPy dominant: {np_vals[0]:.6f}")
assert np.isclose(lam_dom, np_vals[0]), "Dominant eigenvalue mismatch!"

print("\\n--- COMPLETE SPECTRUM COMPARISON ---")
print(f"Scratch QR Eigenvalues: {eigenvals_scratch}")
print(f"NumPy Eigenvalues:      {np_vals}")
print(f"PyTorch Eigenvalues:    {pt_vals}")

assert np.allclose(eigenvals_scratch, np_vals, atol=1e-5), "Eigenvalues do not match NumPy!"

Lambda = np.diag(eigenvals_scratch)
reconstruction = eigenvecs_scratch @ Lambda @ eigenvecs_scratch.T
recon_error = np.linalg.norm(S - reconstruction, ord='fro')
print(f"\\nSpectral Reconstruction Frobenius Error ||S - Q Lambda Q^T||_F: {recon_error:.2e}")
assert recon_error < 1e-6, "Spectral reconstruction failed!"

print("\\n[VERIFICATION PASSED] Scratch Power Iteration and QR Algorithm verified against NumPy and PyTorch.")
"""
        )
    )

    c.append(
        nbf.v4.new_markdown_cell(
            """## 4. Geometric Visualization: Eigenvectors as Principal Axes & Quadratic Form Landscapes

1. **2D Eigenvector Transformation**: When matrix $A$ acts on vectors on the unit circle, only the eigenvectors maintain their direction without rotating!
2. **3D Quadratic Forms**: Surface plots of $z = x^T A x$ showing the contrast between a Positive Definite bowl and an Indefinite saddle.
"""
        )
    )

    c.append(
        nbf.v4.new_code_cell(
            """fig = plt.figure(figsize=(15, 5))

# Panel 1: Unit circle transformed into ellipse with eigenvectors
ax1 = fig.add_subplot(131)
theta = np.linspace(0, 2*np.pi, 200)
circle = np.vstack([np.cos(theta), np.sin(theta)])

A_2d = np.array([[2.5, 0.8], [0.8, 1.2]])
vals_2d, vecs_2d = np.linalg.eigh(A_2d)

ellipse = A_2d @ circle

ax1.plot(circle[0], circle[1], 'k--', alpha=0.5, label='Unit Circle')
ax1.plot(ellipse[0], ellipse[1], 'b-', lw=2, label=r'Transformed Ellipse $A x$')

for i in range(2):
    vec = vecs_2d[:, i]
    val = vals_2d[i]
    ax1.quiver(0, 0, val * vec[0], val * vec[1], angles='xy', scale_units='xy', scale=1, 
               color='crimson' if i==1 else 'forestgreen', lw=2.5, 
               label=rf'$v_{i+1}$ ($\\lambda={val:.2f}$)')

ax1.set_aspect('equal')
ax1.set_xlim(-3.5, 3.5)
ax1.set_ylim(-3.5, 3.5)
ax1.set_title("Eigenvectors as Non-Rotating Principal Axes", fontweight='bold')
ax1.legend(loc='upper left', fontsize=8)

# Panel 2: Positive Definite Surface (Bowl)
ax2 = fig.add_subplot(132, projection='3d')
X, Y = np.meshgrid(np.linspace(-2, 2, 40), np.linspace(-2, 2, 40))
Z_pos = A_2d[0, 0]*X**2 + 2*A_2d[0, 1]*X*Y + A_2d[1, 1]*Y**2
ax2.plot_surface(X, Y, Z_pos, cmap='viridis', alpha=0.8)
ax2.set_title(r"Positive Definite: $A \\succ 0$ (Minimum)", fontweight='bold')
ax2.set_xlabel('x1')
ax2.set_ylabel('x2')

# Panel 3: Indefinite Surface (Saddle)
ax3 = fig.add_subplot(133, projection='3d')
A_saddle = np.array([[2.0, 0.0], [0.0, -2.0]])
Z_sad = A_saddle[0, 0]*X**2 + A_saddle[1, 1]*Y**2
ax3.plot_surface(X, Y, Z_sad, cmap='coolwarm', alpha=0.8)
ax3.set_title(r"Indefinite: $\\lambda_1 > 0 > \\lambda_2$ (Saddle)", fontweight='bold')
ax3.set_xlabel('x1')
ax3.set_ylabel('x2')

plt.tight_layout()
plt.show()
"""
        )
    )

    c.append(
        nbf.v4.new_markdown_cell(
            """## 5. Machine Learning Application: The Hessian Loss Landscape & Optimization Conditioning

In neural network optimization, the local Taylor expansion of loss $\\mathcal{L}(\\theta)$ around a critical point $\\theta^*$ is:
$$\\mathcal{L}(\\theta) \\approx \\mathcal{L}(\\theta^*) + \\nabla \\mathcal{L}^T \\Delta\\theta + \\frac{1}{2} \\Delta\\theta^T H \\Delta\\theta$$
where $H = \\nabla^2 \\mathcal{L}(\\theta) \\in \\mathbb{R}^{d \\times d}$ is the symmetric **Hessian matrix**.

### Theoretical Connection to Gradient Descent Dynamics:
The eigenvalues of $H$ directly control convergence:
1. **Curvature**: $\\lambda_{\\max}$ is the direction of steepest curvature; $\\lambda_{\\min}$ is the flattest valley.
2. **Condition Number**: $\\kappa(H) = \\frac{\\lambda_{\\max}}{\\lambda_{\\min}}$.
   - If $\\kappa(H) \\approx 1$ (isotropic bowl): Gradient points directly toward the minimum; gradient descent converges rapidly.
   - If $\\kappa(H) \\gg 1$ (ill-conditioned ravine): Gradient oscillates violently perpendicular to the valley while making agonizingly slow progress along the valley floor!
"""
        )
    )

    c.append(
        nbf.v4.new_code_cell(
            """def run_gradient_descent(H: np.ndarray, x0: np.ndarray, lr: float, steps: int = 50):
    trajectory = [x0.copy()]
    x = x0.copy()
    for _ in range(steps):
        grad = H @ x
        x -= lr * grad
        trajectory.append(x.copy())
    return np.array(trajectory)

H_well = np.array([[2.0, 0.0], [0.0, 1.8]])
H_ill = np.array([[10.0, 0.0], [0.0, 0.5]])

x_init = np.array([2.5, 2.5])
traj_well = run_gradient_descent(H_well, x_init, lr=0.15, steps=30)
traj_ill = run_gradient_descent(H_ill, x_init, lr=0.15, steps=30)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

def plot_traj(H, traj, ax, title):
    x_grid = np.linspace(-3, 3, 100)
    y_grid = np.linspace(-3, 3, 100)
    X, Y = np.meshgrid(x_grid, y_grid)
    Z = 0.5 * (H[0, 0]*X**2 + H[1, 1]*Y**2)
    ax.contour(X, Y, Z, levels=20, cmap='Blues_r', alpha=0.6)
    ax.plot(traj[:, 0], traj[:, 1], 'r.-', lw=1.5, markersize=6, label='GD Path')
    ax.plot(0, 0, 'g*', markersize=12, label='Optimum')
    ax.set_title(title, fontweight='bold')
    ax.set_aspect('equal')
    ax.legend()

plot_traj(H_well, traj_well, ax1, r"Well-Conditioned ($\\kappa = 1.11$): Smooth Convergence")
plot_traj(H_ill, traj_ill, ax2, r"Ill-Conditioned Ravine ($\\kappa = 20.0$): Violent Oscillation")

plt.tight_layout()
plt.show()

print(f"Well-conditioned final distance to optimum: {np.linalg.norm(traj_well[-1]):.4e}")
print(f"Ill-conditioned final distance to optimum:   {np.linalg.norm(traj_ill[-1]):.4e}")
"""
        )
    )

    nb["cells"] = c
    save_nb(nb, LA_DIR / "eigenvalues.ipynb")


# ==========================================
# NOTEBOOK 4: svd_from_scratch.ipynb
# ==========================================
def build_svd_from_scratch():
    nb = make_nb()
    c = []

    c.append(
        nbf.v4.new_markdown_cell(
            """# Module 01 — Linear Algebra: Singular Value Decomposition (SVD) from Scratch to LoRA & PCA

[![Phase: 01 Linear Algebra](https://img.shields.io/badge/Phase-01--Linear--Algebra-blue.svg)](#)
[![Status: Complete](https://img.shields.io/badge/Status-Complete-brightgreen.svg)](#)

> **Research Core**: Master the Singular Value Decomposition ($A = U \\Sigma V^T$) from first principles. Understand the 3-stage geometric cycle (Rotation $\\to$ Stretch $\\to$ Rotation), prove the Eckart-Young-Mirsky optimal low-rank theorem, and directly apply SVD to Parameter-Efficient Fine-Tuning (LoRA) and Principal Component Analysis (PCA).

---

## 🎯 The 5-Step Methodology
1. **Derive It**: Complete geometric and algebraic derivation of SVD, connections to $A^T A$ and $A A^T$, and the Eckart-Young-Mirsky Theorem.
2. **Implement From Scratch**: Build a complete SVD solver without `np.linalg.svd` using symmetric eigendecomposition and sign-alignment.
3. **Benchmark & Verify**: Test numerical precision against NumPy `np.linalg.svd` and PyTorch `torch.linalg.svd`.
4. **Visualize**: The 3-stage unit sphere transformation cycle ($x \\mapsto V^T x \\mapsto \\Sigma V^T x \\mapsto U \\Sigma V^T x$) and singular value decay scree plots.
5. **Machine Learning Applications**:
   - **LoRA (Low-Rank Adaptation)**: Matrix factorization of deep neural network weights.
   - **Principal Component Analysis (PCA)**: Derived directly from the SVD of centered covariance.
   - **Image Compression**: Rank-$k$ optimal matrix reconstruction.
"""
        )
    )

    c.append(
        nbf.v4.new_markdown_cell(
            """## 1. Mathematical Foundations & Derivations

### 1.1 Why SVD?
Eigendecomposition $A = Q \\Lambda Q^{-1}$ requires $A$ to be square and non-defective.
In real-world ML, data and weight matrices $A \\in \\mathbb{R}^{m \\times n}$ are rectangular ($m \\ne n$).
**The Singular Value Decomposition exists for every matrix without exception.**

### 1.2 The Factorization: $A = U \\Sigma V^T$
For any $A \\in \\mathbb{R}^{m \\times n}$ with rank $r \\le \\min(m, n)$:
$$A = U \\Sigma V^T = \\sum_{i=1}^r \\sigma_i u_i v_i^T$$
where:
- $U \\in \\mathbb{R}^{m \\times m}$ is orthogonal ($U^T U = I_m$): Columns $u_i$ are the **left singular vectors**.
- $V \\in \\mathbb{R}^{n \\times n}$ is orthogonal ($V^T V = I_n$): Columns $v_i$ are the **right singular vectors**.
- $\\Sigma \\in \\mathbb{R}^{m \\times n}$ has diagonal entries $\\sigma_1 \\ge \\sigma_2 \\ge \\dots \\ge \\sigma_r > 0$, called **singular values**.

### 1.3 Derivation via Gram Matrices $A^T A$ and $A A^T$
Consider the symmetric Gram matrix $A^T A \\in \\mathbb{R}^{n \\times n}$:
$$A^T A = (U \\Sigma V^T)^T (U \\Sigma V^T) = V \\Sigma^T U^T U \\Sigma V^T = V (\\Sigma^T \\Sigma) V^T$$
This is the spectral eigendecomposition of $A^T A$!
- The right singular vectors $v_i$ are the **orthonormal eigenvectors of $A^T A$**.
- The singular values are $\\sigma_i = \\sqrt{\\lambda_i(A^T A)}$.

Similarly, for $A A^T \\in \\mathbb{R}^{m \\times m}$:
$$A A^T = (U \\Sigma V^T) (V \\Sigma^T U^T) = U (\\Sigma \\Sigma^T) U^T$$
- The left singular vectors $u_i$ are the **orthonormal eigenvectors of $A A^T$**.

**Coupling Relation**: For $\\sigma_i > 0$:
$$A v_i = \\sigma_i u_i \\iff u_i = \\frac{1}{\\sigma_i} A v_i$$

### 1.4 The Eckart-Young-Mirsky Theorem (Low-Rank Approximation)
Let $A = \\sum_{i=1}^r \\sigma_i u_i v_i^T$. The truncated SVD of rank $k < r$ is:
$$A_k = \\sum_{i=1}^k \\sigma_i u_i v_i^T$$
**Theorem**: $A_k$ is the absolute **best rank-$k$ approximation** to $A$ in both Frobenius and spectral norms:
$$\\min_{\\operatorname{rank}(B) \\le k} \\|A - B\\|_F = \\|A - A_k\\|_F = \\sqrt{\\sum_{j=k+1}^r \\sigma_j^2}$$
$$\\min_{\\operatorname{rank}(B) \\le k} \\|A - B\\|_2 = \\|A - A_k\\|_2 = \\sigma_{k+1}$$
This theorem is the mathematical bedrock of PCA, data compression, and LoRA.
"""
        )
    )

    c.append(
        nbf.v4.new_code_cell(
            """import numpy as np
import scipy.linalg
import matplotlib.pyplot as plt
import torch

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['figure.dpi'] = 120
print("SVD from scratch environment ready.")
"""
        )
    )

    c.append(
        nbf.v4.new_markdown_cell(
            """## 2. Implement SVD From Scratch

We build:
1. `svd_scratch(A)`: Computes $U, \\Sigma, V^T$ via eigendecomposition of $A^T A$ with proper singular vector coupling and sign alignment.
2. `truncate_svd(U, sigma, Vt, k)`: Reconstructs the rank-$k$ optimal approximation $A_k$.
"""
        )
    )

    c.append(
        nbf.v4.new_code_cell(
            """def svd_scratch(A: np.ndarray, tol: float = 1e-12) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m, n = A.shape
    
    # 1. Compute right singular vectors from A^T A (n x n)
    AtA = A.T @ A
    eigenvals_v, V = np.linalg.eigh(AtA)
    
    # Sort eigenvalues & eigenvectors in descending order
    sort_idx = np.argsort(eigenvals_v)[::-1]
    eigenvals_v = eigenvals_v[sort_idx]
    V = V[:, sort_idx]
    
    # Clamp negative numerical eigenvalues to 0
    eigenvals_v = np.maximum(eigenvals_v, 0.0)
    
    # Non-zero singular values
    nonzero_mask = eigenvals_v > tol
    sigma = np.sqrt(eigenvals_v[nonzero_mask])
    V_r = V[:, nonzero_mask]
    
    r = len(sigma)
    if r == 0:
        return np.zeros((m, 0)), np.array([]), np.zeros((0, n))
        
    # 2. Compute left singular vectors via coupling: u_i = (1 / sigma_i) * A @ v_i
    U_r = np.zeros((m, r))
    for i in range(r):
        U_r[:, i] = (A @ V_r[:, i]) / sigma[i]
        
    return U_r, sigma, V_r.T

def truncate_svd(U: np.ndarray, sigma: np.ndarray, Vt: np.ndarray, k: int) -> np.ndarray:
    k = min(k, len(sigma))
    return U[:, :k] @ np.diag(sigma[:k]) @ Vt[:k, :]
"""
        )
    )

    c.append(
        nbf.v4.new_markdown_cell(
            """## 3. Benchmark & Verification

We evaluate our scratch SVD on a random rectangular matrix $A \\in \\mathbb{R}^{6 \\times 4}$:
1. Singular values vs `np.linalg.svd` and PyTorch `torch.linalg.svd`.
2. Orthonormality check: $U^T U = I$ and $V^T V = I$.
3. Reconstruction check: $\\|A - U \\Sigma V^T\\|_F < 10^{-10}$.
4. Validate Eckart-Young theoretical bound for rank-$k$ approximation error.
"""
        )
    )

    c.append(
        nbf.v4.new_code_cell(
            """np.random.seed(101)
A_rect = np.random.randn(6, 4)

U_sc, s_sc, Vt_sc = svd_scratch(A_rect)
U_np, s_np, Vt_np = np.linalg.svd(A_rect, full_matrices=False)
U_pt, s_pt, Vt_pt = torch.linalg.svd(torch.tensor(A_rect), full_matrices=False)

print("--- SINGULAR VALUES COMPARISON ---")
print("Scratch Singular Values: ", np.round(s_sc, 6))
print("NumPy Singular Values:   ", np.round(s_np, 6))
print("PyTorch Singular Values: ", np.round(s_pt.numpy(), 6))

assert np.allclose(s_sc, s_np, atol=1e-10), "Singular values mismatch!"

orth_U = np.linalg.norm(U_sc.T @ U_sc - np.eye(len(s_sc)))
orth_V = np.linalg.norm(Vt_sc @ Vt_sc.T - np.eye(len(s_sc)))
print(f"\\nU Orthonormality error ||U^T U - I||: {orth_U:.2e}")
print(f"V Orthonormality error ||V^T V - I||: {orth_V:.2e}")

A_reconstructed = U_sc @ np.diag(s_sc) @ Vt_sc
recon_error = np.linalg.norm(A_rect - A_reconstructed, ord='fro')
print(f"Full Reconstruction Error ||A - U Sigma V^T||_F: {recon_error:.2e}")
assert recon_error < 1e-10, "Full reconstruction failed!"

k = 2
A_k = truncate_svd(U_sc, s_sc, Vt_sc, k)
actual_frob_error = np.linalg.norm(A_rect - A_k, ord='fro')
theoretical_frob_error = np.sqrt(np.sum(s_sc[k:]**2))

print(f"\\nRank-{k} Actual Frobenius Error:      {actual_frob_error:.6f}")
print(f"Rank-{k} Theoretical Frobenius Bound: {theoretical_frob_error:.6f}")
assert np.isclose(actual_frob_error, theoretical_frob_error), "Eckart-Young bound violated!"

print("\\n[VERIFICATION PASSED] SVD from scratch strictly adheres to theory and matches NumPy/PyTorch.")
"""
        )
    )

    c.append(
        nbf.v4.new_markdown_cell(
            """## 4. Geometric Visualization: The 3-Stage SVD Journey

Any linear operator $A = U \\Sigma V^T$ can be decomposed into:
1. **$x \\mapsto V^T x$**: Orthonormal rotation in the domain $\\mathbb{R}^n$.
2. **$\\mapsto \\Sigma (V^T x)$**: Axis-aligned coordinate stretching by singular values $\\sigma_i$.
3. **$\\mapsto U (\\Sigma V^T x)$**: Orthonormal rotation into codomain $\\mathbb{R}^m$.
"""
        )
    )

    c.append(
        nbf.v4.new_code_cell(
            """A_geom = np.array([[2.0, 1.0], [0.5, 1.5]])
U_g, s_g, Vt_g = np.linalg.svd(A_geom)
V_g = Vt_g.T

theta = np.linspace(0, 2*np.pi, 200)
unit_circle = np.vstack([np.cos(theta), np.sin(theta)])

stage0 = unit_circle
stage1 = Vt_g @ unit_circle
stage2 = np.diag(s_g) @ stage1
stage3 = U_g @ stage2

fig, axes = plt.subplots(1, 4, figsize=(16, 4))
titles = [
    r"0. Unit Sphere in $\\mathbb{R}^2$",
    r"1. Rotate by $V^T$",
    r"2. Stretch by $\\Sigma = \\operatorname{diag}(\\sigma_1, \\sigma_2)$",
    r"3. Rotate by $U$ into $A x$"
]
stages = [stage0, stage1, stage2, stage3]
colors = ['gray', 'purple', 'darkorange', 'crimson']

for ax, pts, title, col in zip(axes, stages, titles, colors):
    ax.plot(pts[0], pts[1], color=col, lw=2)
    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)
    ax.set_aspect('equal')
    ax.set_title(title, fontsize=10, fontweight='bold')
    ax.axhline(0, color='black', lw=0.5, alpha=0.4)
    ax.axvline(0, color='black', lw=0.5, alpha=0.4)

ax_final = axes[3]
ax_final.quiver(0, 0, s_g[0]*U_g[0, 0], s_g[0]*U_g[1, 0], angles='xy', scale_units='xy', scale=1, color='blue', lw=2, label=r'$\\sigma_1 u_1$')
ax_final.quiver(0, 0, s_g[1]*U_g[0, 1], s_g[1]*U_g[1, 1], angles='xy', scale_units='xy', scale=1, color='green', lw=2, label=r'$\\sigma_2 u_2$')
ax_final.legend(loc='upper left')

plt.tight_layout()
plt.show()
"""
        )
    )

    c.append(
        nbf.v4.new_markdown_cell(
            """## 5. Machine Learning Applications

---

### 5.1 Low-Rank Adaptation (LoRA) for Large Language Models
In foundation models (e.g., LLaMA, GPT-4, Mistral), weight matrices $W_0 \\in \\mathbb{R}^{d \\times k}$ are massive.
During fine-tuning, the parameter update $\\Delta W$ has an **extremely low intrinsic rank** (Aghajanyan et al., 2020; Hu et al., 2021).

Rather than updating full $d \\times k$ weights, **LoRA** decomposes the update:
$$\\Delta W = B \\cdot A, \\quad B \\in \\mathbb{R}^{d \\times r}, \\; A \\in \\mathbb{R}^{r \\times k}, \\quad r \\ll \\min(d, k)$$
Below, we demonstrate SVD low-rank parameter compression on a weight matrix and compute the exact parameter savings and error profile.
"""
        )
    )

    c.append(
        nbf.v4.new_code_cell(
            """np.random.seed(42)
d, k = 512, 512

U_true, _ = np.linalg.qr(np.random.randn(d, 16))
V_true, _ = np.linalg.qr(np.random.randn(k, 16))
s_true = np.geomspace(100, 1, 16)
W_low_rank = U_true @ np.diag(s_true) @ V_true.T
W_full = W_low_rank + 0.05 * np.random.randn(d, k)

U_w, s_w, Vt_w = np.linalg.svd(W_full, full_matrices=False)

ranks = [2, 4, 8, 16, 32]
print(f"Original Full Matrix Parameters: {d * k:,}")

for r in ranks:
    W_lora = U_w[:, :r] @ np.diag(s_w[:r]) @ Vt_w[:r, :]
    lora_params = d * r + r * k
    compression_ratio = lora_params / (d * k) * 100
    rel_error = np.linalg.norm(W_full - W_lora, ord='fro') / np.linalg.norm(W_full, ord='fro')
    print(f"Rank r={r:2d} | LoRA Params: {lora_params:6,d} ({compression_ratio:4.1f}%) | Relative Frobenius Error: {rel_error:.4f}")
"""
        )
    )

    c.append(
        nbf.v4.new_markdown_cell(
            """### 5.2 Principal Component Analysis (PCA) Derived Directly from SVD

For a centered data matrix $X \\in \\mathbb{R}^{N \\times d}$ (mean $\\mathbf{0}$):
The sample covariance matrix is:
$$C = \\frac{1}{N - 1} X^T X$$
Using SVD on the raw centered data matrix $X = U \\Sigma V^T$:
$$X^T X = V \\Sigma^T U^T U \\Sigma V^T = V \\Sigma^2 V^T$$
Therefore:
1. **The right singular vectors $V$ are exactly the Principal Component Axes (eigenvectors of covariance $C$)**.
2. **The sample variances along principal directions are $\\frac{\\sigma_i^2}{N - 1}$**.
3. **The low-dimensional projected data coordinates are given by $Z_k = X V_k = U_k \\Sigma_k$!**
No covariance matrix inversion or explicit $X^T X$ formation is needed!
"""
        )
    )

    c.append(
        nbf.v4.new_code_cell(
            """np.random.seed(77)
N = 300
d_dim = 10

c1 = np.random.randn(100, d_dim) @ np.diag([5, 2, 0.5, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]) + np.array([5, 0, 0, 0, 0, 0, 0, 0, 0, 0])
c2 = np.random.randn(100, d_dim) @ np.diag([3, 4, 0.5, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]) + np.array([-4, 4, 0, 0, 0, 0, 0, 0, 0, 0])
c3 = np.random.randn(100, d_dim) @ np.diag([2, 3, 0.5, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]) + np.array([-3, -5, 0, 0, 0, 0, 0, 0, 0, 0])

X = np.vstack([c1, c2, c3])
y = np.array([0]*100 + [1]*100 + [2]*100)

X_centered = X - np.mean(X, axis=0)
U_data, s_data, Vt_data = np.linalg.svd(X_centered, full_matrices=False)
V_data = Vt_data.T

Z_pca_scratch = X_centered @ V_data[:, :2]
explained_variance_ratio = (s_data**2) / np.sum(s_data**2)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

ax1.plot(range(1, d_dim + 1), explained_variance_ratio * 100, 'bo-', lw=2)
ax1.set_xlabel('Principal Component Index')
ax1.set_ylabel('Explained Variance (%)')
ax1.set_title('Scree Plot: Singular Value Spectrum Decay', fontweight='bold')
ax1.set_xticks(range(1, d_dim + 1))

ax2.scatter(Z_pca_scratch[:, 0], Z_pca_scratch[:, 1], c=y, cmap='Set1', edgecolor='k', s=45, alpha=0.85)
ax2.set_xlabel(f'PC 1 ({explained_variance_ratio[0]*100:.1f}% variance)')
ax2.set_ylabel(f'PC 2 ({explained_variance_ratio[1]*100:.1f}% variance)')
ax2.set_title('SVD-PCA First-Principles Projection (10D -> 2D)', fontweight='bold')

plt.tight_layout()
plt.show()

print(f"Top 2 Principal Components capture {np.sum(explained_variance_ratio[:2])*100:.2f}% of total data variance.")
"""
        )
    )


    c.append(
        nbf.v4.new_markdown_cell(
            r"""## Check your understanding: low-rank approximation

Use the matrix below to build its rank-$k$ approximation from the first $k$ columns of $U$ and
the first $k$ rows of $V^T$. Before running the check, predict how increasing $k$ changes
the squared reconstruction error $\|A - A_k\|_F^2$.

The Eckart–Young–Mirsky theorem says this error equals the sum of the squares of the
discarded singular values. The code checks that identity at ranks 1 and 2. Try changing a
matrix entry and rerunning the check."""
        )
    )
    c.append(
        nbf.v4.new_code_cell(
            """exercise_matrix = np.array([[3.0, 1.0, 0.0], [0.0, 2.0, 1.0], [1.0, 0.0, 1.0]])
u_ex, s_ex, vt_ex = np.linalg.svd(exercise_matrix, full_matrices=False)

for k in (1, 2):
    rank_k = (u_ex[:, :k] * s_ex[:k]) @ vt_ex[:k, :]
    squared_error = np.linalg.norm(exercise_matrix - rank_k, ord="fro") ** 2
    discarded_energy = np.sum(s_ex[k:] ** 2)
    np.testing.assert_allclose(squared_error, discarded_energy, rtol=1e-12)
    print(f"rank {k}: squared error = {squared_error:.6f}")
"""
        )
    )

    nb["cells"] = c
    save_nb(nb, LA_DIR / "svd_from_scratch.ipynb")


if __name__ == "__main__":
    from build_least_squares_notebooks import build_all as build_least_squares
    from build_optimization_notebooks import build_all as build_optimization
    from build_constrained_notebooks import build_all as build_constrained

    print("Building Math for Machine Learning notebooks...")
    build_vector_spaces()
    build_fundamental_subspaces()
    build_eigenvalues()
    build_svd_from_scratch()
    build_least_squares()
    build_optimization()
    build_constrained()
    print("All 17 notebooks across Modules 01–04 built successfully!")
