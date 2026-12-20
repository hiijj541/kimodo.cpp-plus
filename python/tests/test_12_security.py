"""Security regressions for audit P1-6 (deserialization) and P1-16 (einops stub).

Covers:
- malicious object-array NPZ/NPY files are rejected without executing pickle payloads;
- torch.load uses weights_only=True and rejects malicious .p assets;
- tampered vendored skeleton assets are rejected via the pinned SHA-256 manifest;
- KIMODO_ASSETS_DIR override cannot silently substitute tampered assets;
- normal Kimodo/AMASS NPZ and skeleton asset loading keep working;
- einops.layers.torch Rearrange/Reduce work (eager + TorchScript) after importing
  kimodo_plus, without importing torch._dynamo when the stub is active.
"""

from __future__ import annotations

import ast
import os
import pickle
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from kimodo.assets import (
    ALLOW_UNVERIFIED_ASSETS_ENV_VAR,
    SKELETON_ASSET_SHA256,
    AssetIntegrityError,
    demo_asset_path,
    skeleton_asset_path,
    verify_skeleton_asset,
)
from kimodo.exports import (
    convert_motion_files,
    infer_npz_kind,
    load_amass_npz,
    load_kimodo_npz,
    load_kimodo_npz_as_torch,
    load_motion_file,
)
from kimodo.exports.motion_io import _read_amass_source_fps
from kimodo.safe_io import (
    ALLOW_UNSAFE_PICKLE_ENV_VAR,
    UnsafeDeserializationError,
    load_npy_array,
    load_torch_weights,
    open_safe_npz,
)
from kimodo.skeleton import build_skeleton

from kimodo_plus import EINOPS_TORCH_STUB_DISABLE_ENV_VAR
from kimodo_plus.skeleton import load_stats


class _TouchPayload:
    """Pickle payload that creates a marker file if unpickled (never by safe loaders)."""

    def __init__(self, marker: Path) -> None:
        self._command = f"touch {shlex.quote(str(marker))}"

    def __reduce__(self):
        return (os.system, (self._command,))


def _amass_numeric_members(num_frames: int = 2) -> dict[str, np.ndarray]:
    return {
        "trans": np.zeros((num_frames, 3), dtype=np.float32),
        "root_orient": np.zeros((num_frames, 3), dtype=np.float32),
        "pose_body": np.zeros((num_frames, 63), dtype=np.float32),
        "mocap_frame_rate": np.asarray(30.0, dtype=np.float32),
    }


def _kimodo_numeric_members(num_frames: int = 2, num_joints: int = 22) -> dict[str, np.ndarray]:
    return {
        "local_rot_mats": np.tile(
            np.eye(3, dtype=np.float32), (num_frames, num_joints, 1, 1)
        ),
        "root_positions": np.zeros((num_frames, 3), dtype=np.float32),
    }


def _write_malicious_npz(path: Path, members: dict[str, np.ndarray], marker: Path) -> None:
    payload = dict(members)
    payload["payload"] = np.array([_TouchPayload(marker)], dtype=object)
    np.savez(path, **payload)


def _dotted_name(node: ast.AST) -> str | None:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


# --------------------------------------------------------------- safe NPZ / NPY
def test_malicious_npz_rejected_without_executing_payload(tmp_path, monkeypatch):
    monkeypatch.delenv(ALLOW_UNSAFE_PICKLE_ENV_VAR, raising=False)
    marker = tmp_path / "npz_payload_executed"

    amass_path = tmp_path / "amass_evil.npz"
    _write_malicious_npz(amass_path, _amass_numeric_members(), marker)
    kimodo_path = tmp_path / "kimodo_evil.npz"
    _write_malicious_npz(kimodo_path, _kimodo_numeric_members(), marker)
    assert not marker.exists(), "test setup must not execute the pickle payload"

    calls = [
        lambda: infer_npz_kind(str(amass_path)),
        lambda: load_amass_npz(str(amass_path)),
        lambda: load_motion_file(str(amass_path)),
        lambda: _read_amass_source_fps(str(amass_path)),
        lambda: convert_motion_files(str(amass_path), str(tmp_path / "out_amass.npz")),
        lambda: load_kimodo_npz(str(kimodo_path)),
        lambda: load_kimodo_npz_as_torch(str(kimodo_path)),
        lambda: load_motion_file(str(kimodo_path)),
        lambda: convert_motion_files(str(kimodo_path), str(tmp_path / "out_kimodo.npz")),
    ]
    for call in calls:
        with pytest.raises(UnsafeDeserializationError, match="allow_pickle|Refusing to load"):
            call()
        assert not marker.exists(), "malicious pickle payload must never run"

    # A raw pickle file renamed to .npz must also be rejected without unpickling.
    raw_pickle_npz = tmp_path / "raw_pickle.npz"
    with open(raw_pickle_npz, "wb") as handle:
        pickle.dump(_TouchPayload(marker), handle)
    with pytest.raises(UnsafeDeserializationError, match="allow_pickle|Refusing to load"):
        load_kimodo_npz(str(raw_pickle_npz))
    assert not marker.exists()


def test_malicious_npy_and_stats_rejected_without_executing_payload(tmp_path, monkeypatch):
    monkeypatch.delenv(ALLOW_UNSAFE_PICKLE_ENV_VAR, raising=False)
    marker = tmp_path / "npy_payload_executed"
    evil_npy = tmp_path / "evil.npy"
    np.save(evil_npy, np.array([_TouchPayload(marker)], dtype=object), allow_pickle=True)
    assert not marker.exists()

    with pytest.raises(UnsafeDeserializationError, match="allow_pickle|Refusing to load"):
        load_npy_array(evil_npy)

    evil_stats_dir = tmp_path / "evil_stats"
    evil_stats_dir.mkdir()
    np.save(evil_stats_dir / "mean.npy", np.array([_TouchPayload(marker)], dtype=object), allow_pickle=True)
    np.save(evil_stats_dir / "std.npy", np.ones(1, dtype=np.float32))
    with pytest.raises(UnsafeDeserializationError, match="allow_pickle|Refusing to load"):
        load_stats(evil_stats_dir)

    stats_npz = tmp_path / "stats_evil.npz"
    np.savez(
        stats_npz,
        mean=np.array([_TouchPayload(marker)], dtype=object),
        std=np.zeros(1, dtype=np.float32),
    )
    with pytest.raises(UnsafeDeserializationError, match="allow_pickle|Refusing to load"):
        load_stats(stats_npz)
    assert not marker.exists()


def test_unsafe_pickle_opt_in_is_explicit_and_warns(tmp_path, monkeypatch):
    monkeypatch.delenv(ALLOW_UNSAFE_PICKLE_ENV_VAR, raising=False)
    path = tmp_path / "object_array.npz"
    np.savez(path, payload=np.array(["benign"], dtype=object))

    with pytest.raises(UnsafeDeserializationError):
        with open_safe_npz(path, description="test NPZ") as data:
            data["payload"]

    monkeypatch.setenv(ALLOW_UNSAFE_PICKLE_ENV_VAR, "1")
    with pytest.warns(UserWarning, match=ALLOW_UNSAFE_PICKLE_ENV_VAR):
        with open_safe_npz(path, description="test NPZ") as data:
            assert list(data["payload"]) == ["benign"]


def test_normal_kimodo_and_amass_npz_still_load(tmp_path, demo_root):
    amass_path = tmp_path / "valid_amass.npz"
    members = _amass_numeric_members(num_frames=40)
    rng = np.random.default_rng(0)
    members["trans"] = rng.normal(0.0, 0.1, size=(40, 3)).astype(np.float32)
    np.savez(amass_path, **members)
    motion, num_joints = load_motion_file(str(amass_path), source_fps=30.0)
    assert num_joints == 22
    assert motion["local_rot_mats"].shape == (40, 22, 3, 3)

    demo_path = demo_root / "kimodo-soma-rp" / "01_single_text_prompt" / "motion.npz"
    demo_motion, demo_joints = load_motion_file(str(demo_path))
    assert demo_joints == 30
    assert {"posed_joints", "global_rot_mats", "foot_contacts"} <= set(demo_motion)


# ----------------------------------------------------------- torch.load security
def test_torch_load_weights_only_rejects_malicious_pickle(tmp_path, monkeypatch):
    monkeypatch.delenv(ALLOW_UNSAFE_PICKLE_ENV_VAR, raising=False)
    marker = tmp_path / "torch_payload_executed"
    evil_p = tmp_path / "evil.p"
    with open(evil_p, "wb") as handle:
        pickle.dump(_TouchPayload(marker), handle)
    assert not marker.exists()

    with pytest.raises(UnsafeDeserializationError, match="weights_only|Refusing to load"):
        load_torch_weights(evil_p, description="test tensor")
    assert not marker.exists()

    good_p = tmp_path / "good.p"
    tensor = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    torch.save(tensor, good_p)
    assert torch.equal(load_torch_weights(good_p), tensor)


def test_base_skeleton_loader_rejects_malicious_pickle_even_with_unverified_opt_out(tmp_path, monkeypatch):
    marker = tmp_path / "base_payload_executed"
    fake_skeletons = tmp_path / "skeletons"
    skel_dir = fake_skeletons / "somaskel30"
    skel_dir.mkdir(parents=True)
    with open(skel_dir / "joints.p", "wb") as handle:
        pickle.dump(_TouchPayload(marker), handle)

    # Skip the hash check; the remaining torch.load(weights_only=True) must still block pickle.
    monkeypatch.setenv(ALLOW_UNVERIFIED_ASSETS_ENV_VAR, "1")
    with pytest.raises(UnsafeDeserializationError, match="weights_only|Refusing to load"):
        build_skeleton(30, assets_folder=fake_skeletons)
    assert not marker.exists()


# -------------------------------------------------------------- asset integrity
def test_skeleton_asset_manifest_matches_vendored_assets(skeleton_assets_root, monkeypatch):
    monkeypatch.delenv(ALLOW_UNVERIFIED_ASSETS_ENV_VAR, raising=False)
    assert len(SKELETON_ASSET_SHA256) == 14
    for key in SKELETON_ASSET_SHA256:
        path = skeleton_assets_root / key
        assert path.is_file(), key
        verify_skeleton_asset(path, expected_key=key)


def test_tampered_skeleton_tensor_rejected(tmp_path, skeleton_assets_root, monkeypatch):
    monkeypatch.delenv(ALLOW_UNVERIFIED_ASSETS_ENV_VAR, raising=False)
    copied = tmp_path / "skeletons"
    shutil.copytree(skeleton_assets_root / "somaskel30", copied / "somaskel30")

    # Untampered copied asset still verifies and loads.
    good = build_skeleton(30, assets_folder=copied)
    assert good.nbjoints == 30

    joints_path = copied / "somaskel30" / "joints.p"
    joints = torch.load(joints_path, weights_only=True)
    torch.save(joints + 1.0, joints_path)  # valid tensor bytes, tampered content
    with pytest.raises(AssetIntegrityError, match="integrity check failed"):
        build_skeleton(30, assets_folder=copied)

    # Explicit opt-out exists for trusted custom asset trees.
    monkeypatch.setenv(ALLOW_UNVERIFIED_ASSETS_ENV_VAR, "1")
    custom = build_skeleton(30, assets_folder=copied)
    assert custom.nbjoints == 30


def test_tampered_npy_asset_rejected(tmp_path, skeleton_assets_root, monkeypatch):
    monkeypatch.delenv(ALLOW_UNVERIFIED_ASSETS_ENV_VAR, raising=False)
    copied = tmp_path / "skeletons"
    shutil.copytree(skeleton_assets_root / "smplx22", copied / "smplx22")

    beta_path = copied / "smplx22" / "beta.npy"
    mean_hands_path = copied / "smplx22" / "mean_hands.npy"
    from kimodo.exports import AMASSConverter

    good = AMASSConverter(
        fps=30,
        skeleton=None,
        beta_path=str(beta_path),
        mean_hands_path=str(mean_hands_path),
    )
    assert good.output_dict_base["betas"].shape == (16,)

    beta = np.load(beta_path, allow_pickle=False)
    np.save(beta_path, beta + 1.0)
    with pytest.raises(AssetIntegrityError, match="integrity check failed"):
        AMASSConverter(
            fps=30,
            skeleton=None,
            beta_path=str(beta_path),
            mean_hands_path=str(mean_hands_path),
        )


def test_asset_paths_reject_traversal_and_absolute_parts(tmp_path):
    with pytest.raises(ValueError, match="must not contain"):
        skeleton_asset_path("..", "joints.p")
    with pytest.raises(ValueError, match="must not contain"):
        demo_asset_path("examples", "..", "..", "secret")
    with pytest.raises(ValueError, match="must be relative"):
        skeleton_asset_path("/etc/passwd")


def test_kimodo_assets_dir_override_rejects_tampered_pickle(tmp_path):
    marker = tmp_path / "env_payload_executed"
    fake_root = tmp_path / "evil_assets"
    skel_dir = fake_root / "skeletons" / "somaskel30"
    skel_dir.mkdir(parents=True)
    with open(skel_dir / "joints.p", "wb") as handle:
        pickle.dump(_TouchPayload(marker), handle)

    env = dict(os.environ)
    env["KIMODO_ASSETS_DIR"] = str(fake_root)
    env.pop(ALLOW_UNVERIFIED_ASSETS_ENV_VAR, None)
    completed = subprocess.run(
        [sys.executable, "-c", "from kimodo.skeleton import build_skeleton; build_skeleton(30)"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert completed.returncode != 0
    assert "integrity check failed" in completed.stderr
    assert not marker.exists()


def test_kimodo_assets_dir_symlink_override_still_loads(tmp_path, assets_root):
    alt = tmp_path / "alt-assets"
    alt.mkdir()
    (alt / "skeletons").symlink_to(assets_root / "skeletons")
    (alt / "demo").symlink_to(assets_root / "demo")
    env = dict(os.environ)
    env["KIMODO_ASSETS_DIR"] = str(alt)
    env.pop(ALLOW_UNVERIFIED_ASSETS_ENV_VAR, None)
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "from kimodo.skeleton import build_skeleton; print(build_skeleton(30).nbjoints)",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "30"


# --------------------------------------------------------------- static checks
def test_production_sources_use_safe_deserializers():
    python_dir = Path(__file__).resolve().parents[1]
    np_load_calls = 0
    torch_load_calls = 0
    for package in ("kimodo", "kimodo_plus"):
        for path in sorted((python_dir / package).rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                name = _dotted_name(node.func)
                if name in ("np.load", "numpy.load"):
                    np_load_calls += 1
                    kwargs = {kw.arg: kw.value for kw in node.keywords if kw.arg}
                    allow = kwargs.get("allow_pickle")
                    assert not (isinstance(allow, ast.Constant) and allow.value is True), (
                        f"{path}:{node.lineno}: np.load must not pass allow_pickle=True"
                    )
                elif name == "torch.load":
                    torch_load_calls += 1
                    kwargs = {kw.arg: kw.value for kw in node.keywords if kw.arg}
                    weights_only = kwargs.get("weights_only")
                    assert (
                        isinstance(weights_only, ast.Constant) and weights_only.value is True
                    ), f"{path}:{node.lineno}: torch.load must pass weights_only=True"
                elif name in ("pickle.load", "pickle.loads"):
                    raise AssertionError(f"{path}:{node.lineno}: pickle deserialization is forbidden")
    assert np_load_calls >= 1 and torch_load_calls >= 1


# ------------------------------------------------------------------ einops stub
_EINOPS_LAYER_CODE = """
import sys
import kimodo_plus
import torch
import einops
import einops.layers.torch as elt

version = tuple(int(part) for part in torch.__version__.split("+", 1)[0].split(".")[:2])
uses_stub = version[0] == 2 and version[1] < 8
if uses_stub and {check_dynamo!r}:
    assert "torch._dynamo" not in sys.modules, "kimodo_plus import loaded torch._dynamo"

x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 2, 2)
rearrange_layer = elt.Rearrange("b c h w -> b (h w) c")
reduce_layer = elt.Reduce("b c h w -> b c", "mean")
y_rearrange = rearrange_layer(x)
y_reduce = reduce_layer(x)
assert torch.equal(y_rearrange, einops.rearrange(x, "b c h w -> b (h w) c"))
assert torch.equal(y_reduce, einops.reduce(x, "b c h w -> b c", "mean"))
assert tuple(y_rearrange.shape) == (2, 4, 3)
assert tuple(y_reduce.shape) == (2, 3)

scripted_rearrange = torch.jit.script(rearrange_layer)
scripted_reduce = torch.jit.script(reduce_layer)
assert torch.equal(scripted_rearrange(x), y_rearrange)
assert torch.equal(scripted_reduce(x), y_reduce)

x2 = torch.arange(48, dtype=torch.float32).reshape(2, 3, 4, 2)
r2_layer = elt.Rearrange("b c (h h2) w -> b c h (h2 w)", h2=2)
red2_layer = elt.Reduce("b c h (h2 w) -> b c h2", "sum", h2=2)
y2 = r2_layer(x2)
assert torch.equal(y2, einops.rearrange(x2, "b c (h h2) w -> b c h (h2 w)", h2=2))
assert torch.equal(red2_layer(y2), einops.reduce(y2, "b c h (h2 w) -> b c h2", "sum", h2=2))

if uses_stub and {check_dynamo!r}:
    assert "torch._dynamo" not in sys.modules, "einops layers loaded torch._dynamo"
print("ok")
"""


def _run_einops_script(check_dynamo: bool, extra_env: dict[str, str] | None = None) -> None:
    code = _EINOPS_LAYER_CODE.format(check_dynamo=check_dynamo)
    env = dict(os.environ)
    env.pop(EINOPS_TORCH_STUB_DISABLE_ENV_VAR, None)
    if extra_env:
        env.update(extra_env)
    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "ok"


def test_einops_layers_work_with_stub_enabled():
    _run_einops_script(check_dynamo=True)


def test_einops_layers_work_with_stub_disabled():
    _run_einops_script(check_dynamo=False, extra_env={EINOPS_TORCH_STUB_DISABLE_ENV_VAR: "1"})


def test_einops_layers_work_in_process():
    import einops
    import einops.layers.torch as layers

    x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 2, 2)
    rearrange_layer = layers.Rearrange("b c h w -> b (h w) c")
    reduce_layer = layers.Reduce("b c h w -> b c", "mean")
    assert torch.equal(rearrange_layer(x), einops.rearrange(x, "b c h w -> b (h w) c"))
    assert torch.equal(reduce_layer(x), einops.reduce(x, "b c h w -> b c", "mean"))
