"""Execute every math portfolio notebook and return nonzero on any failure."""
import sys

from execute_notebooks import main


if __name__ == "__main__":
    raise SystemExit(main(["--math-only", *sys.argv[1:]]))
