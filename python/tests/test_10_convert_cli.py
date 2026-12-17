"""T7 tests: `kimodo-plus-convert` parity with upstream motion_convert CLI + delegation.

The conversion logic must remain exactly the vendored upstream implementation; the
wrapper only reproduces the upstream argparse surface and delegates.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from conftest import requires_bvhio
from kimodo.assets import DEMO_EXAMPLES_ROOT
from kimodo.exports.motion_io import load_kimodo_npz, save_kimodo_npz
from kimodo.skeleton import build_skeleton
from kimodo_plus import convert as plus_convert
from kimodo.scripts import motion_convert as upstream_convert

REPO_ROOT = Path(__file__).resolve().parents[2]


def _kimodo_npz(tmp_path) -> Path:
    """Create a valid Kimodo NPZ from a real upstream demo motion."""
    with np.load(Path(DEMO_EXAMPLES_ROOT) / "kimodo-soma-rp" / "01_single_text_prompt" / "motion.npz") as data:
        posed_joints = torch.from_numpy(np.asarray(data["posed_joints"]))
        global_rot_mats = torch.from_numpy(np.asarray(data["global_rot_mats"]))
        foot_contacts = torch.from_numpy(np.asarray(data["foot_contacts"]))
    skeleton = build_skeleton(30)
    local_rot_mats = skeleton.global_rots_to_local_rots(global_rot_mats)
    root_positions = posed_joints[:, skeleton.root_idx, :].clone()
    _, smooth_root = None, None
    from kimodo.motion_rep.smooth_root import get_smooth_root_pos

    smooth_root_pos = get_smooth_root_pos(root_positions[None])[0]
    heading = np.zeros((posed_joints.shape[0], 2), dtype=np.float32)
    heading[:, 0] = 1.0
    path = tmp_path / "motion.npz"
    save_kimodo_npz(
        str(path),
        {
            "local_rot_mats": local_rot_mats,
            "global_rot_mats": global_rot_mats,
            "posed_joints": posed_joints,
            "root_positions": root_positions,
            "smooth_root_pos": smooth_root_pos,
            "foot_contacts": foot_contacts,
            "global_root_heading": torch.from_numpy(heading),
        },
    )
    return path


def test_argparser_matches_upstream():
    upstream = upstream_convert.build_argparser()
    wrapper = plus_convert.build_argparser()

    def surface(parser):
        return [
            {
                "option_strings": tuple(action.option_strings),
                "dest": action.dest,
                "required": action.required,
                "choices": tuple(action.choices) if action.choices else None,
                "nargs": action.nargs,
                "type": getattr(action, "type", None)
                if action.dest == "source_fps"
                else None,
            }
            for action in parser._actions
        ]

    upstream_surface = surface(upstream)
    wrapper_surface = surface(wrapper)
    # The wrapper adds only a hyphenated alias for --bvh_standard_tpose.
    assert len(wrapper_surface) == len(upstream_surface)
    for upstream_action, wrapper_action in zip(upstream_surface, wrapper_surface):
        assert wrapper_action["dest"] == upstream_action["dest"]
        assert wrapper_action["required"] == upstream_action["required"]
        assert wrapper_action["choices"] == upstream_action["choices"]
        assert wrapper_action["nargs"] == upstream_action["nargs"]
        if wrapper_action["dest"] != "bvh_standard_tpose":
            assert wrapper_action["option_strings"] == upstream_action["option_strings"]
    defaults_upstream = {action.dest: action.default for action in upstream._actions}
    defaults_wrapper = {action.dest: action.default for action in wrapper._actions}
    assert defaults_upstream == defaults_wrapper


def test_help_subprocess_contains_upstream_options():
    completed = subprocess.run(
        [sys.executable, "-m", "kimodo_plus.convert", "--help"],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        timeout=180,
    )
    assert completed.returncode == 0, completed.stderr
    for option in ("--from", "--to", "--source-fps", "--fps", "--no-z-up", "--mujoco-rest-zero", "--bvh_standard_tpose"):
        assert option in completed.stdout, option


def test_convert_delegates_to_vendored(monkeypatch):
    calls = {}

    def fake_convert(input_path, output_path, **kwargs):
        calls["args"] = (input_path, output_path)
        calls["kwargs"] = kwargs

    monkeypatch.setattr(plus_convert, "convert_motion_files", fake_convert)
    code = plus_convert.main(
        [
            "in.npz",
            "out.bvh",
            "--from",
            "kimodo",
            "--to",
            "soma-bvh",
            "--source-fps",
            "24",
            "--no-z-up",
            "--mujoco-rest-zero",
            "--bvh_standard_tpose",
        ]
    )
    assert code == 0
    assert calls["args"] == ("in.npz", "out.bvh")
    assert calls["kwargs"] == {
        "from_fmt": "kimodo",
        "to_fmt": "soma-bvh",
        "source_fps": 24.0,
        "z_up": False,
        "mujoco_rest_zero": True,
        "bvh_standard_tpose": True,
    }


def test_run_convert_backwards_compatible(monkeypatch):
    calls = {}
    monkeypatch.setattr(
        plus_convert,
        "convert_motion_files",
        lambda *args, **kwargs: calls.update({"args": args, "kwargs": kwargs}),
    )
    plus_convert.run_convert("a.npz", "b.npz", "kimodo", "amass", 30.0, True, False)
    assert calls["args"] == ("a.npz", "b.npz")
    assert calls["kwargs"]["from_fmt"] == "kimodo"
    assert calls["kwargs"]["to_fmt"] == "amass"
    assert calls["kwargs"]["bvh_standard_tpose"] is False


@requires_bvhio
def test_convert_end_to_end_npz_bvh_npz(tmp_path):
    source = _kimodo_npz(tmp_path)
    bvh_path = tmp_path / "motion.bvh"
    assert plus_convert.main([str(source), str(bvh_path)]) == 0
    assert bvh_path.is_file()
    reloaded_path = tmp_path / "reloaded.npz"
    assert plus_convert.main([str(bvh_path), str(reloaded_path)]) == 0
    original = load_kimodo_npz(str(source))
    reloaded = load_kimodo_npz(str(reloaded_path))
    assert reloaded["local_rot_mats"].shape[0] == original["local_rot_mats"].shape[0]
    assert reloaded["local_rot_mats"].shape[1] == 77  # upstream expands SOMA-30 to 77 for BVH
    # map the 77-joint local rotations back to the 30-joint session ordering by joint name
    skel30 = build_skeleton(30)
    skel77 = build_skeleton(77)
    skel_slice = skel30.get_skel_slice(skel77)  # 30 entries of 77-joint indices
    reloaded_30 = torch.from_numpy(np.asarray(reloaded["local_rot_mats"]))[:, skel_slice]
    local_diff = float((reloaded_30 - torch.from_numpy(np.asarray(original["local_rot_mats"]))).abs().max())
    root_diff = float(np.abs(reloaded["root_positions"] - original["root_positions"]).max())
    print(f"convert NPZ->BVH->NPZ local max|d|={local_diff:.3e} root max|d|={root_diff:.3e}")
    assert local_diff < 1e-3
    assert root_diff < 1e-4


def test_convert_error_returns_1(capsys):
    code = plus_convert.main(["missing_input.npz", "out.npz"])
    captured = capsys.readouterr()
    assert code == 1
    assert "Error:" in captured.err
