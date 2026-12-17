"""Packaging regression checks: license files declared and bundled (H-08)."""

from __future__ import annotations

import tomllib
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PACKAGE_ROOT.parent


def test_python_package_ships_license_and_notice():
    for name in ("LICENSE", "NOTICE"):
        packaged = PACKAGE_ROOT / name
        assert packaged.is_file(), f"python/{name} must exist for wheel licensing"
        assert packaged.read_bytes() == (REPOSITORY_ROOT / name).read_bytes(), (
            f"python/{name} must be a byte-identical copy of the repository root {name}"
        )


def test_pyproject_declares_license_files_and_distribution_name():
    configuration = tomllib.loads((PACKAGE_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert configuration["project"]["name"] == "kimodo-plus"
    assert configuration["tool"]["setuptools"]["license-files"] == ["LICENSE", "NOTICE"]
    build_requirements = configuration["build-system"]["requires"]
    assert any(requirement.replace(" ", "").startswith("setuptools>=77") for requirement in build_requirements)
