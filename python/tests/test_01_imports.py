"""Smoke test 01: every vendored module imports; asset-path resolution works."""
import importlib
import os
import subprocess
import sys

import pytest

VENDORED_MODULES = [
    "kimodo",
    "kimodo.assets",
    "kimodo.tools",
    "kimodo.geometry",
    "kimodo.sanitize",
    "kimodo.meta",
    "kimodo.constraints",
    "kimodo.postprocess",
    "kimodo.skeleton",
    "kimodo.skeleton.base",
    "kimodo.skeleton.definitions",
    "kimodo.skeleton.kinematics",
    "kimodo.skeleton.transforms",
    "kimodo.skeleton.registry",
    "kimodo.skeleton.bvh",
    "kimodo.motion_rep",
    "kimodo.motion_rep.conditioning",
    "kimodo.motion_rep.feature_utils",
    "kimodo.motion_rep.feet",
    "kimodo.motion_rep.smooth_root",
    "kimodo.motion_rep.stats",
    "kimodo.motion_rep.reps",
    "kimodo.motion_rep.reps.ardy_motionrep",
    "kimodo.motion_rep.reps.base",
    "kimodo.motion_rep.reps.kimodo_motionrep",
    "kimodo.motion_rep.reps.tmr_motionrep",
    "kimodo.exports",
    "kimodo.exports.bvh",
    "kimodo.exports.motion_convert_lib",
    "kimodo.exports.motion_formats",
    "kimodo.exports.motion_io",
    "kimodo.exports.mujoco",
    "kimodo.exports.smplx",
    "kimodo.scripts.motion_convert",
]


@pytest.mark.parametrize("module_name", VENDORED_MODULES)
def test_vendored_module_imports(module_name):
    importlib.import_module(module_name)


def test_assets_root_resolution():
    from kimodo import assets

    assert assets.ASSETS_ROOT.is_dir()
    assert (assets.SKELETONS_ROOT / "somaskel30" / "joints.p").is_file()
    for name in ("smplx22", "somaskel30", "g1skel34", "somaskel77"):
        assert (assets.SKELETONS_ROOT / name).is_dir(), name
    assert (assets.DEMO_EXAMPLES_ROOT / "kimodo-soma-rp").is_dir()


def test_assets_env_override(assets_root):
    """KIMODO_ASSETS_DIR must override the resolution (fresh interpreter)."""
    env = dict(os.environ)
    env["KIMODO_ASSETS_DIR"] = str(assets_root)
    code = (
        "from kimodo.assets import ASSETS_ROOT, SKELETONS_ROOT;"
        "assert SKELETONS_ROOT.is_dir();"
        "print(ASSETS_ROOT)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    assert out.stdout.strip() == str(assets_root)


def test_assets_env_override_alternate_dir(assets_root, tmp_path):
    """An override pointing elsewhere must win over the repository fallback."""
    alt = tmp_path / "alt-assets"
    alt.mkdir()
    (alt / "skeletons").symlink_to(assets_root / "skeletons")
    (alt / "demo").symlink_to(assets_root / "demo")
    env = dict(os.environ)
    env["KIMODO_ASSETS_DIR"] = str(alt)
    code = "from kimodo.assets import ASSETS_ROOT; print(ASSETS_ROOT)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    assert out.stdout.strip() == str(alt)


def test_no_heavy_model_deps_imported():
    """The vendored subset must not import the (skipped) model/LLM stack."""
    code = (
        "import sys, kimodo;"
        "bad = sorted(m for m in sys.modules if m.startswith('kimodo.model') or m.startswith('transformers'));"
        "print(bad)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
