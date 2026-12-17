# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Setuptools build hook that bundles the repository assets into the wheel.

The vendored upstream package lives in 'python/kimodo' while the (Apache-2.0)
skeleton and demo assets live at the repository root in 'assets/'.  A wheel
built without this hook would import fine but could not resolve
'kimodo.assets' (skeleton definitions, G1 MuJoCo XML, demo fixtures), because
neither candidate directory exists after installation.  This hook copies the
repository asset tree to 'kimodo/assets' inside the built package, which is
exactly the canonical upstream layout that 'kimodo.assets' resolves first.

Consequence: wheels must be built from a repository checkout ('pip install
./python' or 'pip wheel ./python'), not from an unpacked source archive that
does not contain the top-level 'assets/' directory.
"""

from pathlib import Path
import shutil

from setuptools import setup
from setuptools.command.build_py import build_py


class BuildPythonWithAssets(build_py):
    """Copy the repository asset tree into the package before the wheel is built."""

    def run(self) -> None:
        package_root = Path(__file__).resolve().parent
        missing_license_files = [
            name for name in ("LICENSE", "NOTICE") if not (package_root / name).is_file()
        ]
        if missing_license_files:
            raise RuntimeError(
                "cannot build the kimodo-plus distribution: missing license files "
                + ", ".join(missing_license_files)
                + " next to setup.py (copy LICENSE and NOTICE from the repository root)"
            )
        super().run()
        repository_root = Path(__file__).resolve().parent.parent
        assets_directory = repository_root / "assets"
        if not assets_directory.is_dir():
            raise RuntimeError(
                "cannot bundle the Kimodo assets: "
                f"{assets_directory} does not exist. Build the wheel from a "
                "kimodo.cpp-plus repository checkout so the top-level assets/ "
                "directory is available."
            )
        target_package_directory = Path(self.build_lib) / "kimodo" / "assets"
        shutil.copytree(assets_directory, target_package_directory, dirs_exist_ok=True)


setup(cmdclass={"build_py": BuildPythonWithAssets})
