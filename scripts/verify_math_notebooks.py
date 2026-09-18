"""
Script to execute and verify the 4 new Phase 1 notebooks:
- vector_spaces.ipynb
- fundamental_subspaces.ipynb
- eigenvalues.ipynb
- svd_from_scratch.ipynb
"""

from pathlib import Path
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
MATH_DIR = ROOT / "math-for-machine-learning" / "01_linear_algebra"

NOTEBOOKS = [
    MATH_DIR / "vector_spaces.ipynb",
    MATH_DIR / "fundamental_subspaces.ipynb",
    MATH_DIR / "eigenvalues.ipynb",
    MATH_DIR / "svd_from_scratch.ipynb",
]

all_passed = True
for nb_path in NOTEBOOKS:
    print(f"\n==========================================")
    print(f"Executing: {nb_path.name}")
    print(f"==========================================")
    nb = nbformat.read(nb_path, as_version=4)
    client = NotebookClient(
        nb,
        timeout=180,
        kernel_name="python3",
        resources={"metadata": {"path": str(nb_path.parent)}},
    )
    try:
        client.execute()
        nbformat.write(nb, nb_path)
        print(f"--> [PASSED] {nb_path.name}")
    except Exception as e:
        print(f"--> [FAILED] {nb_path.name}: {e}")
        all_passed = False

if all_passed:
    print("\nALL 4 NOTEBOOKS EXECUTED AND PASSED WITHOUT ERRORS!")
else:
    print("\nSOME NOTEBOOKS FAILED VERIFICATION.")
