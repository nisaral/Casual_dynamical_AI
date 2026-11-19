"""Shared construction and numerical building blocks for the math portfolio."""
from pathlib import Path
from textwrap import dedent

from IPython.core.inputtransformer2 import TransformerManager

from _nbutil import add_code, add_md, new_nb, save

ROOT = Path(__file__).resolve().parents[1] / "math-for-machine-learning"

SETUP = """
%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt
from scipy import linalg, optimize

rng = np.random.default_rng(2026)
np.set_printoptions(precision=5, suppress=True)
plt.rcParams.update({"figure.dpi": 110, "font.size": 10})
"""

ORTHONORMAL_COLUMNS = """
def orthonormal_columns(matrix, relative_tolerance=1e-12):
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("Expected a matrix.")
    threshold = relative_tolerance * max(np.linalg.norm(matrix), np.finfo(float).tiny)
    basis_columns = []
    for column in matrix.T:
        residual = column.copy()
        for reorthogonalization in range(2):
            for basis_column in basis_columns:
                residual -= (basis_column @ residual) * basis_column
        residual_norm = np.linalg.norm(residual)
        if residual_norm > threshold:
            basis_columns.append(residual / residual_norm)
    if not basis_columns:
        return np.zeros((matrix.shape[0], 0))
    return np.column_stack(basis_columns)
"""

LINEAR_SOLVE = """
def solve_linear_system(matrix, right_hand_side):
    coefficients = np.array(matrix, dtype=float, copy=True)
    targets = np.array(right_hand_side, dtype=float, copy=True)
    if coefficients.ndim != 2 or coefficients.shape[0] != coefficients.shape[1]:
        raise ValueError("The coefficient matrix must be square.")
    vector_target = targets.ndim == 1
    if vector_target:
        targets = targets[:, None]
    if targets.ndim != 2 or targets.shape[0] != coefficients.shape[0]:
        raise ValueError("Incompatible right-hand side.")
    size = coefficients.shape[0]
    threshold = 10 * np.finfo(float).eps * max(np.linalg.norm(coefficients, ord=np.inf), np.finfo(float).tiny)
    for pivot_column in range(size):
        pivot_row = pivot_column + int(np.argmax(np.abs(coefficients[pivot_column:, pivot_column])))
        if abs(coefficients[pivot_row, pivot_column]) <= threshold:
            raise np.linalg.LinAlgError("Numerically singular system.")
        coefficients[[pivot_column, pivot_row]] = coefficients[[pivot_row, pivot_column]]
        targets[[pivot_column, pivot_row]] = targets[[pivot_row, pivot_column]]
        for row_index in range(pivot_column + 1, size):
            multiplier = coefficients[row_index, pivot_column] / coefficients[pivot_column, pivot_column]
            coefficients[row_index, pivot_column:] -= multiplier * coefficients[pivot_column, pivot_column:]
            targets[row_index] -= multiplier * targets[pivot_column]
    solution = np.zeros_like(targets)
    for row_index in range(size - 1, -1, -1):
        remainder = coefficients[row_index, row_index + 1:] @ solution[row_index + 1:]
        solution[row_index] = (targets[row_index] - remainder) / coefficients[row_index, row_index]
    return solution[:, 0] if vector_target else solution
"""


def write_notebook(module, filename, title, *, theory, implementation, verification,
                   visualization, application_text, application, exercises):
    notebook = new_nb()
    add_md(notebook, dedent(f"""
    # {title}

    Part of the **Mathematics for Machine Learning: First-Principles Portfolio**.
    Each notebook is self-contained: restart its kernel and run every cell in order.

    **Five-step loop:** derive → implement → verify → visualize → apply.
    Library solvers appear only as references for the explicitly implemented algorithm.
    Numerical assertions are executable checks, not substitutes for the stated assumptions.
    """))
    add_md(notebook, "## 1. Derivation and assumptions\n\n" + dedent(theory).strip())
    add_code(notebook, dedent(SETUP).strip())
    add_md(notebook, "## 2. Implementation from first principles")
    add_code(notebook, dedent(implementation).strip())
    add_md(notebook, "## 3. Numerical verification\n\nCompare against independent library routines and check the defining identities.")
    add_code(notebook, dedent(verification).strip())
    add_md(notebook, "## 4. Geometry and diagnostics")
    add_code(notebook, dedent(visualization).strip())
    add_md(notebook, "## 5. Machine-learning / robotics application\n\n" + dedent(application_text).strip())
    add_code(notebook, dedent(application).strip())
    add_md(notebook, "## Exercises and references\n\n" + dedent(exercises).strip())
    transformer = TransformerManager()
    for cell_index, cell in enumerate(notebook.cells):
        if cell.cell_type == "code":
            compile(transformer.transform_cell(cell.source), f"{filename}:cell{cell_index}", "exec")
    output_directory = ROOT / module
    output_directory.mkdir(parents=True, exist_ok=True)
    save(notebook, output_directory / filename)
