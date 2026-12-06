"""Run the vendored-kimodo smoke suite with one command (pytest under the hood).

Usage:
    python python/tests/run_all.py            # whole suite
    python python/tests/run_all.py -k bvh     # any extra pytest args are forwarded

The kimodo package must be importable ('pip install -e python/' or PYTHONPATH=python);
assets resolve through kimodo.assets (default: <repo>/assets, or KIMODO_ASSETS_DIR).
"""
import sys
from pathlib import Path

import pytest


def main(argv):
    tests_dir = Path(__file__).resolve().parent
    repo_root = tests_dir.parents[1]
    args = [str(tests_dir), "-q", "-p", "no:cacheprovider", "--rootdir", str(repo_root), *argv]
    return pytest.main(args)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
