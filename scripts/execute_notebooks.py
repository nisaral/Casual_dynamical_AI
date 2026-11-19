"""Discover and execute repository notebooks with a fresh kernel for each file."""
import argparse
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter

from jupyter_client import KernelManager
from IPython.core.inputtransformer2 import TransformerManager
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_DIRECTORIES = {"node_modules", "venv", "env", "build", "dist", "__pycache__"}


def discover_notebooks(math_only=False):
    directories = [ROOT / "math-for-machine-learning"] if math_only else [
        directory for directory in ROOT.iterdir()
        if directory.is_dir() and not directory.name.startswith(".")
        and directory.name not in EXCLUDED_DIRECTORIES
    ]
    paths = [] if math_only else list(ROOT.glob("*.ipynb"))
    for directory in directories:
        paths.extend(path for path in directory.rglob("*.ipynb")
                     if not any(part.startswith(".") or part in EXCLUDED_DIRECTORIES
                                for part in path.relative_to(directory).parts))
    return sorted(paths)


def run_one(path, timeout=300, write_outputs=True):
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    transformer = TransformerManager()
    for cell_index, cell in enumerate(notebook.cells):
        if cell.cell_type == "code":
            compile(transformer.transform_cell(cell.source), f"{path.name}:cell{cell_index}", "exec")
    kernel_manager = KernelManager(kernel_name="python3")
    kernel_manager.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
    client = NotebookClient(
        notebook, km=kernel_manager, timeout=timeout, allow_errors=False,
        resources={"metadata": {"path": str(path.parent)}},
    )
    kernel_environment = dict(os.environ)
    kernel_environment["MPLBACKEND"] = "module://matplotlib_inline.backend_inline"
    kernel_environment["PYTHONHASHSEED"] = "0"
    kernel_environment.setdefault("OMP_NUM_THREADS", "1")
    kernel_environment.setdefault("MKL_NUM_THREADS", "1")
    client.execute(env=kernel_environment, cleanup_kc=True)
    nbformat.validate(notebook)
    if write_outputs:
        nbformat.write(notebook, path)


def main(argv=None):
    for stream in [sys.stdout, sys.stderr]:
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebooks", nargs="*", help="Optional notebook paths relative to the repository.")
    parser.add_argument("--math-only", action="store_true", help="Execute only the math portfolio.")
    parser.add_argument("--timeout", type=int, default=300, help="Timeout in seconds per code cell.")
    parser.add_argument("--no-write", action="store_true", help="Do not replace notebook outputs; cells can still save figures.")
    parser.add_argument("--report", type=Path, help="Write a JSON execution summary inside the repository.")
    arguments = parser.parse_args(argv)
    if arguments.timeout <= 0:
        parser.error("--timeout must be positive.")
    if arguments.math_only and arguments.notebooks:
        parser.error("Use either explicit notebook paths or --math-only.")
    paths = [(ROOT / path).resolve() for path in arguments.notebooks] if arguments.notebooks else discover_notebooks(arguments.math_only)
    if not paths:
        parser.error("No notebooks found.")
    for path in paths:
        if not path.is_relative_to(ROOT) or not path.is_file() or path.suffix != ".ipynb":
            parser.error(f"Not a repository notebook: {path}")
    report_path = (ROOT / arguments.report).resolve() if arguments.report else None
    if report_path and not report_path.is_relative_to(ROOT):
        parser.error("The report must stay inside the repository.")
    results = []
    for path in paths:
        relative_path = path.relative_to(ROOT).as_posix()
        print(f"\n=== Executing {relative_path} ===", flush=True)
        started = perf_counter()
        result = {"notebook": relative_path, "status": "passed"}
        try:
            run_one(path, arguments.timeout, not arguments.no_write)
        except Exception as error:
            result.update(status="failed", error=str(error))
            error_lines = re.sub(r"\x1b\[[0-9;]*m", "", str(error)).strip().splitlines()
            summary = error_lines[-1] if error_lines else type(error).__name__
            print(f"FAILED: {type(error).__name__}: {summary}", flush=True)
        else:
            print(f"PASSED: {relative_path}", flush=True)
        result["elapsed_seconds"] = round(perf_counter() - started, 3)
        results.append(result)
    failures = sum(result["status"] == "failed" for result in results)
    if report_path:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps({"python_version": sys.version.split()[0],
                                          "passed": len(results) - failures, "failed": failures,
                                          "results": results}, indent=2) + "\n", encoding="utf-8")
    print(f"\n{len(results) - failures}/{len(results)} notebooks passed; {failures} failed.", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
