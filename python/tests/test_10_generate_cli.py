"""T7 CLI tests: `kimodo-plus-generate` parameter parity with upstream generate.py.

Argument surface/defaults are compared against the vendored/upstream
`kimodo/scripts/generate.py` parameter list from docs/FEATURE_PARITY.md section 3
(C1-C15), and the full features -> motion -> exports CLI path is exercised with a
precomputed feature fixture (no GGUF weights / C++ binary needed).
"""

import contextlib
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import requires_bvhio
from kimodo.assets import DEMO_EXAMPLES_ROOT
from kimodo.skeleton import build_skeleton
from kimodo_plus import backend as be
from kimodo_plus import generate as gen
from kimodo_plus import motion as mo
from kimodo_plus import skeleton as sk
from kimodo_plus.errors import ModelResolutionError

from test_10_backend import _fake_flag_binary, _fake_hybrid_binary

REPO_ROOT = Path(__file__).resolve().parents[2]
SOMA_DEMO = "kimodo-soma-rp/04_ee_constraint"
G1_DEMO = "kimodo-g1-rp/04_ee_constraint"


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------


def _demo_features(rel: str):
    with np.load(Path(DEMO_EXAMPLES_ROOT) / rel / "motion.npz") as data:
        posed_joints = torch.from_numpy(np.asarray(data["posed_joints"]))
        global_rot_mats = torch.from_numpy(np.asarray(data["global_rot_mats"]))
    skeleton = build_skeleton(int(posed_joints.shape[1]))
    local_rot_mats = skeleton.global_rots_to_local_rots(global_rot_mats)
    root_positions = posed_joints[:, skeleton.root_idx, :].clone()
    features = sk.encode_features(local_rot_mats, root_positions, skeleton, 30.0)
    meta = {
        "format": be.FEATURES_FORMAT,
        "frames": int(features.shape[0]),
        "motion_dim": int(features.shape[1]),
        "joints": skeleton.nbjoints,
        "skeleton": skeleton.name,
        "fps": 30.0,
        "is_normalized": False,
        "prompt": "demo",
        "seed": 48,
        "diffusion_steps": 100,
    }
    return features, meta, skeleton


@pytest.fixture(scope="module")
def soma_fixture(tmp_path_factory):
    directory = tmp_path_factory.mktemp("soma_fixture")
    features, meta, skeleton = _demo_features(SOMA_DEMO)
    be.save_features_fixture(directory, [(features, meta)])
    return directory, features, meta, skeleton


@pytest.fixture(scope="module")
def g1_fixture(tmp_path_factory):
    directory = tmp_path_factory.mktemp("g1_fixture")
    features, meta, skeleton = _demo_features(G1_DEMO)
    be.save_features_fixture(directory, [(features, meta)])
    return directory, features, meta, skeleton


def _run_main(argv, capsys=None):
    """Run `kimodo_plus.generate.main(argv)` in-process, returning (code, stdout, stderr)."""
    if capsys is not None:
        code = gen.main(argv)
        captured = capsys.readouterr()
        return code, captured.out, captured.err
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = gen.main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


# --------------------------------------------------------------------------------------
# upsteam parameter parity
# --------------------------------------------------------------------------------------


UPSTREAM_OPTIONS = {
    "--model",
    "--duration",
    "--num_samples",
    "--diffusion_steps",
    "--num_transition_frames",
    "--constraints",
    "--output",
    "--save_example_dir",
    "--bvh",
    "--bvh_standard_tpose",
    "--no-postprocess",
    "--seed",
    "--input_folder",
    "--cfg_type",
    "--cfg_weight",
}

PLUS_OPTIONS = {
    "--binary",
    "--command-template",
    "--backend",
    "--features",
    "--model-path",
    "--text-bundle",
    "--embedding",
    "--first_heading_angle",
    "--format",
    "--fps",
    "--device",
    "--root-margin",
    "--contact-threshold",
    "--cpp-output-dir",
    "--keep-cpp-output",
    "--timeout",
    "--no-sanitize",
    "--backend-arg",
    "--dry-run",
    "--verbose",
}


def test_parser_upstream_parameter_coverage():
    parser = gen.build_parser()
    options = {
        option
        for action in parser._actions
        for option in action.option_strings
    }
    missing = UPSTREAM_OPTIONS - options
    assert not missing, f"missing upstream generate.py options: {sorted(missing)}"
    assert PLUS_OPTIONS <= options, f"missing plus options: {sorted(PLUS_OPTIONS - options)}"

    # positional prompt: optional (nargs="?")
    prompt_actions = [action for action in parser._actions if action.dest == "prompt"]
    assert len(prompt_actions) == 1 and prompt_actions[0].nargs == "?"

    # upstream defaults (scripts/generate.py:20-128)
    args = gen.parse_args(["a person walks"])
    assert args.model == gen.DEFAULT_MODEL == "kimodo-soma-rp"
    assert args.duration == "5.0"
    assert args.num_samples == 1
    assert args.diffusion_steps == 100
    assert args.num_transition_frames == 5
    assert args.constraints is None
    assert args.output == "output"
    assert args.save_example_dir is False
    assert args.bvh is False
    assert args.bvh_standard_tpose is False
    assert args.no_postprocess is False
    assert args.seed is None
    assert args.input_folder is None
    # argparse.SUPPRESS: cfg options are absent unless explicitly passed (upstream behaviour)
    assert "cfg_type" not in vars(args)
    assert "cfg_weight" not in vars(args)

    cfg = gen.parse_args(["walk", "--cfg_type", "separated", "--cfg_weight", "2", "3"])
    assert cfg.cfg_type == "separated"
    assert cfg.cfg_weight == [2.0, 3.0]


def test_parser_plus_extension_defaults():
    args = gen.parse_args(["walk"])
    assert args.binary is None
    assert args.command_template is None
    assert args.backend == "auto"
    assert args.features is None
    assert args.model_path is None
    assert args.text_bundle is None
    assert args.embedding is None
    assert args.first_heading_angle == 0.0
    assert args.formats is None
    assert args.fps is None
    assert args.device is None
    assert args.root_margin == 0.04
    assert args.contact_threshold == 0.5
    assert args.dry_run is False
    assert args.verbose is False
    assert args.no_sanitize is False
    assert args.backend_args is None
    parsed = gen.parse_args(["walk", "--format", "bvh", "--format", "kimodo", "--backend", "mock"])
    assert parsed.formats == ["bvh", "kimodo"]
    assert parsed.backend == "mock"
    parsed = gen.parse_args(
        ["walk", "--backend-arg=--num-frames 8,10", "--backend-arg=--noise-file /path/to/noise.f32"]
    )
    assert parsed.backend_args == ["--num-frames 8,10", "--noise-file /path/to/noise.f32"]


def test_cli_help_subprocess():
    completed = subprocess.run(
        [sys.executable, "-m", "kimodo_plus.generate", "--help"],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        timeout=180,
    )
    assert completed.returncode == 0, completed.stderr
    for option in sorted(UPSTREAM_OPTIONS | PLUS_OPTIONS):
        assert option in completed.stdout, f"{option} missing from --help"
    assert "kimodo.cpp-plus bridge options" in completed.stdout


# --------------------------------------------------------------------------------------
# upstream helper parity
# --------------------------------------------------------------------------------------


def test_get_texts_and_num_frames_from_prompt():
    texts, frames = gen.get_texts_and_num_frames_from_prompt("a person walks", "5.0", 30.0)
    assert texts == ["a person walks."]
    assert frames == [150]
    texts, frames = gen.get_texts_and_num_frames_from_prompt("walk. jump.", "2 3", 30.0)
    assert texts == ["walk.", "jump."]
    assert frames == [60, 90]
    texts, frames = gen.get_texts_and_num_frames_from_prompt("walk. jump.", "2", 30.0)
    assert frames == [60, 60]
    with pytest.raises(AssertionError, match="number of durations"):
        gen.get_texts_and_num_frames_from_prompt("walk. jump.", "2 3 4", 30.0)


def test_resolve_cfg_kwargs_matrix():
    def resolve(argv, meta=None):
        return gen.resolve_cfg_kwargs(gen.parse_args(["walk"] + argv), meta)

    assert resolve([]) == {}
    assert resolve(["--cfg_type", "nocfg"]) == {"cfg_type": "nocfg"}
    with pytest.raises(ValueError, match="not used with --cfg_type nocfg"):
        resolve(["--cfg_type", "nocfg", "--cfg_weight", "2"])
    assert resolve(["--cfg_weight", "2"]) == {"cfg_type": "regular", "cfg_weight": 2.0}
    assert resolve(["--cfg_weight", "2", "3"]) == {
        "cfg_type": "separated",
        "cfg_weight": [2.0, 3.0],
    }
    assert resolve(["--cfg_type", "regular", "--cfg_weight", "2"]) == {
        "cfg_type": "regular",
        "cfg_weight": 2.0,
    }
    with pytest.raises(ValueError, match="exactly one"):
        resolve(["--cfg_type", "regular", "--cfg_weight", "2", "3"])
    with pytest.raises(ValueError, match="exactly two"):
        resolve(["--cfg_type", "separated", "--cfg_weight", "2"])
    with pytest.raises(ValueError, match="requires --cfg_weight"):
        resolve(["--cfg_type", "regular"])
    with pytest.raises(ValueError, match="requires --cfg_weight"):
        resolve(["--cfg_type", "separated"])
    with pytest.raises(ValueError, match="requires one float"):
        resolve(["--cfg_weight"])
    # meta.json fallbacks (upstream generate.py:223-234)
    assert resolve([], {"cfg": {"enabled": False}}) == {"cfg_type": "nocfg"}
    assert resolve([], {"cfg": {}}) == {"cfg_type": "separated", "cfg_weight": [2.0, 2.0]}
    assert resolve([], {"cfg": {"text_weight": 2.5, "constraint_weight": 3.5}}) == {
        "cfg_type": "separated",
        "cfg_weight": [2.5, 3.5],
    }
    # explicit CLI wins over meta
    assert resolve(["--cfg_type", "nocfg"], {"cfg": {"enabled": True}}) == {"cfg_type": "nocfg"}


def test_resolve_postprocess_rule():
    assert gen.resolve_postprocess("kimodo-soma-rp", False) is True
    assert gen.resolve_postprocess("kimodo-soma-rp", True) is False
    assert gen.resolve_postprocess("kimodo-g1-rp", False) is False
    assert gen.resolve_postprocess("kimodo-g1-rp", True) is False
    assert gen.resolve_postprocess("kimodo-smplx-rp", False) is True


def test_get_generation_inputs_cli_mode():
    args = gen.parse_args(["walk. jump.", "--duration", "2 3", "--num_samples", "2", "--diffusion_steps", "10", "--seed", "5"])
    inputs = gen.get_generation_inputs(args, 30.0)
    assert inputs["texts"] == ["walk.", "jump."]
    assert inputs["num_frames"] == [60, 90]
    assert inputs["num_samples"] == 2
    assert inputs["diffusion_steps"] == 10
    assert inputs["seed"] == 5
    assert inputs["constraints_path"] is None
    with pytest.raises(ValueError, match="provide 'prompt'"):
        gen.get_generation_inputs(gen.parse_args([]), 30.0)


def test_get_generation_inputs_input_folder(tmp_path):
    folder = tmp_path / "example"
    folder.mkdir()
    (folder / "meta.json").write_text(
        json.dumps(
            {
                "text": "A person walks.",
                "duration": 2.0,
                "num_samples": 3,
                "seed": 7,
                "diffusion_steps": 42,
                "cfg": {"enabled": True, "text_weight": 2.0, "constraint_weight": 2.0},
            }
        )
    )
    (folder / "constraints.json").write_text("[]")
    args = gen.parse_args(["--input_folder", str(folder)])
    inputs = gen.get_generation_inputs(args, 30.0)
    assert inputs["texts"] == ["A person walks."]
    assert inputs["num_frames"] == [60]
    assert inputs["num_samples"] == 3
    assert inputs["seed"] == 7
    assert inputs["diffusion_steps"] == 42
    assert inputs["constraints_path"] == str(folder / "constraints.json")
    assert inputs["meta"]["cfg"]["enabled"] is True


def test_build_example_meta():
    inputs = {"texts": ["walk."], "num_frames": [150], "num_samples": 1, "seed": 48, "diffusion_steps": 100}
    meta = gen._build_example_meta(inputs, {"cfg_type": "separated", "cfg_weight": [2.0, 3.0]}, 30.0)
    assert meta["text"] == "walk."
    assert abs(meta["duration"] - 5.0) < 1e-9
    assert meta["num_samples"] == 1 and meta["seed"] == 48 and meta["diffusion_steps"] == 100
    assert meta["cfg"] == {"enabled": True, "text_weight": 2.0, "constraint_weight": 3.0}

    multi = gen._build_example_meta(
        {"texts": ["walk.", "jump."], "num_frames": [60, 90], "num_samples": 1, "seed": None, "diffusion_steps": 100},
        {},
        30.0,
    )
    assert multi["texts"] == ["walk.", "jump."]
    assert multi["durations"] == [2.0, 3.0]
    assert "seed" not in multi
    assert "cfg" not in multi

    regular = gen._build_example_meta(inputs, {"cfg_type": "regular", "cfg_weight": 2.5}, 30.0)
    assert regular["cfg"] == {"enabled": True, "text_weight": 2.5, "constraint_weight": 2.5}
    nocfg = gen._build_example_meta(inputs, {"cfg_type": "nocfg"}, 30.0)
    assert nocfg["cfg"] == {"enabled": False}


def test_resolve_model_choice():
    backend = be.MockBackend()
    choice = gen.resolve_model_choice(gen.parse_args(["walk"]), backend)
    assert choice.resolved_model.startswith("kimodo-soma-rp")
    assert choice.skeleton_key == "soma30"
    choice = gen.resolve_model_choice(gen.parse_args(["walk", "--model", "kimodo-g1-rp"]), backend)
    assert choice.skeleton_key == "g1skel34" and choice.is_g1
    choice = gen.resolve_model_choice(
        gen.parse_args(["walk", "--model-path", "/models/Kimodo-SOMA-RP-v1.1-f32.gguf"]), backend
    )
    assert choice.skeleton_key == "soma30" and choice.source == "path"
    with pytest.raises(ModelResolutionError):
        gen.resolve_model_choice(
            gen.parse_args(["walk", "--model", "kinodo-typo", "--model-path", "/models/motion.gguf"]), backend
        )
    with pytest.raises(ModelResolutionError):
        gen.resolve_model_choice(gen.parse_args(["walk", "--model", "not-a-kimodo-model"]), be.MockBackend())


# --------------------------------------------------------------------------------------
# end-to-end CLI (features backend, no weights needed)
# --------------------------------------------------------------------------------------


def test_cli_features_end_to_end(soma_fixture, tmp_path, capsys):
    fixture, features, meta, skeleton = soma_fixture
    output = tmp_path / "out" / "motion"
    constraints = str(Path(DEMO_EXAMPLES_ROOT) / SOMA_DEMO / "constraints.json")
    code, stdout, stderr = _run_main(
        [
            "A person picks up an object.",
            "--features",
            str(fixture),
            "--constraints",
            constraints,
            "--output",
            str(output),
            "--save_example_dir",
            "--no-postprocess",
        ],
        capsys,
    )
    assert code == 0, stderr
    assert "Post-processing: disabled" in stdout
    assert "Saving the npz output to" in stdout
    assert (tmp_path / "out" / "motion.npz").is_file()
    assert not (tmp_path / "out" / "motion.bvh").exists()
    example = tmp_path / "out" / "motion_example"
    assert (example / "motion.npz").is_file()
    assert (example / "constraints.json").is_file()
    assert json.loads((example / "meta.json").read_text())["duration"] == 150 / 30.0
    with np.load(tmp_path / "out" / "motion.npz") as data:
        assert set(data.files) == set(mo.OUTPUT_KEYS)
        assert data["posed_joints"].shape == (features.shape[0], 77, 3)


@requires_bvhio
def test_cli_features_end_to_end_with_bvh(soma_fixture, tmp_path, capsys):
    fixture, features, meta, skeleton = soma_fixture
    output = tmp_path / "out_bvh" / "motion"
    constraints = str(Path(DEMO_EXAMPLES_ROOT) / SOMA_DEMO / "constraints.json")
    code, stdout, stderr = _run_main(
        [
            "A person picks up an object.",
            "--features",
            str(fixture),
            "--constraints",
            constraints,
            "--output",
            str(output),
            "--bvh",
            "--save_example_dir",
            "--no-postprocess",
        ],
        capsys,
    )
    assert code == 0, stderr
    assert (tmp_path / "out_bvh" / "motion.npz").is_file()
    assert (tmp_path / "out_bvh" / "motion.bvh").is_file()
    assert "Saving the BVH output to" in stdout


def test_cli_features_multi_sample(soma_fixture, tmp_path, capsys):
    fixture, features, meta, _ = soma_fixture
    multi = tmp_path / "fixture_two"
    be.save_features_fixture(multi, [(features, meta), (features, meta)])
    output = tmp_path / "many" / "motion.npz"
    code, stdout, stderr = _run_main(
        ["walk", "--features", str(multi), "--num_samples", "2", "--output", str(output), "--no-postprocess"],
        capsys,
    )
    assert code == 0, stderr
    assert (tmp_path / "many" / "motion" / "motion_00.npz").is_file()
    assert (tmp_path / "many" / "motion" / "motion_01.npz").is_file()


def test_cli_g1_default_postprocess_disabled(g1_fixture, tmp_path, capsys):
    fixture, features, meta, _ = g1_fixture
    output = tmp_path / "g1"
    code, stdout, stderr = _run_main(
        ["A person walks.", "--model", "kimodo-g1-rp", "--features", str(fixture), "--output", str(output)],
        capsys,
    )
    assert code == 0, stderr
    assert "Post-processing: disabled" in stdout
    assert (tmp_path / "g1.npz").is_file()
    assert (tmp_path / "g1.csv").is_file()
    qpos = np.loadtxt(tmp_path / "g1.csv", delimiter=",")
    assert qpos.shape == (features.shape[0], 36)


def test_cli_multi_prompt(soma_fixture, tmp_path, capsys):
    fixture, features, meta, _ = soma_fixture
    output = tmp_path / "multi"
    code, stdout, stderr = _run_main(
        [
            "walk. jump.",
            "--duration",
            "2 3",
            "--features",
            str(fixture),
            "--output",
            str(output),
            "--no-postprocess",
        ],
        capsys,
    )
    assert code == 0, stderr
    assert "walk." in stdout and "jump." in stdout
    assert (tmp_path / "multi.npz").is_file()


def test_cli_input_folder(soma_fixture, tmp_path, capsys):
    fixture, features, meta, _ = soma_fixture
    folder = tmp_path / "example"
    folder.mkdir()
    (folder / "meta.json").write_text(
        json.dumps({"text": "A person walks.", "duration": 2.0, "num_samples": 1, "seed": 3, "diffusion_steps": 20})
    )
    (folder / "constraints.json").write_text(
        (Path(DEMO_EXAMPLES_ROOT) / SOMA_DEMO / "constraints.json").read_text()
    )
    code, stdout, stderr = _run_main(
        ["--input_folder", str(folder), "--features", str(fixture), "--output", str(tmp_path / "from_meta"), "--no-postprocess"],
        capsys,
    )
    assert code == 0, stderr
    assert "Using 4 set of constraints" in stdout
    assert (tmp_path / "from_meta.npz").is_file()


def test_cli_error_corrupt_features(soma_fixture, tmp_path, capsys):
    fixture, features, meta, _ = soma_fixture
    corrupt = tmp_path / "corrupt"
    corrupt.mkdir()
    np.zeros(17, dtype=np.float32).tofile(corrupt / "features.f32")
    (corrupt / "meta.json").write_text(
        json.dumps(
            {
                "frames": features.shape[0],
                "motion_dim": features.shape[1],
                "joints": 30,
                "skeleton": "somaskel30",
                "is_normalized": False,
            }
        )
    )
    code, stdout, stderr = _run_main(["walk", "--features", str(corrupt)], capsys)
    assert code == 1
    assert "Error:" in stderr
    assert "frames" in stderr or "float32" in stderr


def test_cli_error_missing_binary(capsys):
    code, stdout, stderr = _run_main(
        ["walk", "--backend", "cpp", "--binary", "/definitely/not/a/binary"],
        capsys,
    )
    assert code == 1
    assert "not found" in stderr


def test_cli_dry_run_fake_cpp(tmp_path, capsys):
    fake = _fake_flag_binary(tmp_path)
    constraints = Path(DEMO_EXAMPLES_ROOT) / SOMA_DEMO / "constraints.json"
    code, stdout, stderr = _run_main(
        [
            "A person walks.",
            "--model",
            "kimodo-soma-rp",
            "--backend",
            "cpp",
            "--binary",
            str(fake),
            "--model-path",
            "/models/later.gguf",
            "--text-bundle",
            "/models/text.gguf",
            "--constraints",
            str(constraints),
            "--cfg_type",
            "separated",
            "--cfg_weight",
            "2",
            "2",
            "--dry-run",
        ],
        capsys,
    )
    assert code == 0, stderr
    assert "Dry run; backend command:" in stdout
    command_line = [line for line in stdout.splitlines() if "--features-out" in line]
    assert command_line, stdout
    assert "--constraints" in command_line[-1]
    assert "--text-cfg" in command_line[-1]


def test_cli_multi_prompt_real_cli_surface(tmp_path, capsys):
    """Multi-prompt maps to the T8b surface: repeated --text + --num-frames per segment."""
    fake = _fake_hybrid_binary(tmp_path)
    code, stdout, stderr = _run_main(
        [
            "a person walks. a person jumps.",
            "--duration",
            "0.4 0.4",
            "--backend",
            "cpp",
            "--binary",
            str(fake),
            "--model-path",
            "/models/motion.gguf",
            "--text-bundle",
            "/models/text.gguf",
            "--num_transition_frames",
            "3",
            "--output",
            str(tmp_path / "multi"),
            "--no-postprocess",
            "--dry-run",
        ],
        capsys,
    )
    assert code == 0, stderr
    command_line = [line for line in stdout.splitlines() if "--features-out" in line][-1]
    assert command_line.count("--text") == 2
    assert "--multi-prompt" in command_line
    assert "--num-frames 12,12" in command_line
    assert "--num-transition-frames 3" in command_line
    # prompts are sanitized (upstream Kimodo.__call__ behaviour) before reaching the sampler
    assert "A person walks." in command_line and "A person jumps." in command_line


def test_cli_multi_prompt_features_backend(soma_fixture, tmp_path, capsys):
    """Multi-prompt request path with the features backend (decode/save still works)."""
    fixture, features, meta, _ = soma_fixture
    code, stdout, stderr = _run_main(
        [
            "walk. jump.",
            "--duration",
            "2 3",
            "--features",
            str(fixture),
            "--num_transition_frames",
            "3",
            "--no-postprocess",
            "--output",
            str(tmp_path / "mp"),
        ],
        capsys,
    )
    assert code == 0, stderr
    assert "'walk.' with 60 frames" in stdout
    assert "'jump.' with 90 frames" in stdout
    assert (tmp_path / "mp.npz").is_file()


def test_cli_backend_arg_forwarded(tmp_path, capsys):
    fake = _fake_flag_binary(tmp_path)
    code, stdout, stderr = _run_main(
        [
            "A person walks.",
            "--backend",
            "cpp",
            "--binary",
            str(fake),
            "--model-path",
            "/models/later.gguf",
            "--text-bundle",
            "/models/text.gguf",
            "--backend-arg=--num-frames 8,10",
            "--dry-run",
        ],
        capsys,
    )
    assert code == 0, stderr
    command_line = [line for line in stdout.splitlines() if "--features-out" in line]
    assert command_line and "--num-frames 8,10" in command_line[-1]


def test_cli_embedding_without_prompt_dry_run(tmp_path, capsys):
    fake = _fake_flag_binary(tmp_path)
    embedding = tmp_path / "embedding.f32"
    np.zeros(4096, dtype=np.float32).tofile(embedding)
    code, stdout, stderr = _run_main(
        [
            "--backend",
            "cpp",
            "--binary",
            str(fake),
            "--model-path",
            "/models/later.gguf",
            "--text-bundle",
            "/models/text.gguf",
            "--embedding",
            str(embedding),
            "--duration",
            "1.0",
            "--dry-run",
        ],
        capsys,
    )
    assert code == 0, stderr
    command_line = [line for line in stdout.splitlines() if "--features-out" in line]
    assert command_line and "--embedding" in command_line[-1]


def test_cli_missing_prompt_returns_error(capsys):
    code, stdout, stderr = _run_main([], capsys)
    assert code == 1
    assert "Error:" in stderr

# --------------------------------------------------------------------------------------
# regression tests for audit findings P-01 / P-07 / P-08 / P-19
# --------------------------------------------------------------------------------------


def test_cli_dry_run_with_features_keeps_fixture_directory(soma_fixture, tmp_path, capsys):
    """A dry run must not delete the caller's --features fixture (P-01)."""
    fixture = tmp_path / "fixture"
    shutil.copytree(soma_fixture[0], fixture)
    user_note = fixture / "user_note.txt"
    user_note.write_text("keep this file", encoding="utf-8")
    code, stdout, stderr = _run_main(
        ["walk", "--features", str(fixture), "--dry-run"], capsys
    )
    assert code == 0, stderr
    assert "Dry run; backend command:" in stdout
    # Before the fix the dry-run branch removed the fixture directory
    # (MockBackend.plan exposes the user directory as features_dir).
    assert (fixture / "features.f32").is_file()
    assert user_note.is_file()


def test_cli_multi_prompt_forwards_num_samples(tmp_path, capsys):
    """Multi-prompt must keep --num_samples; upstream treats it as the batch size (P-07)."""
    fake = _fake_hybrid_binary(tmp_path)
    code, stdout, stderr = _run_main(
        [
            "a person walks. a person jumps.",
            "--duration",
            "0.4 0.4",
            "--num_samples",
            "2",
            "--backend",
            "cpp",
            "--binary",
            str(fake),
            "--model-path",
            "/models/motion.gguf",
            "--text-bundle",
            "/models/text.gguf",
            "--dry-run",
        ],
        capsys,
    )
    assert code == 0, stderr
    command_line = [line for line in stdout.splitlines() if "--features-out" in line][-1]
    assert "--num-samples 2" in command_line
    assert "ignoring --num_samples" not in stdout


def test_cli_multi_prompt_num_samples_end_to_end(soma_fixture, tmp_path, capsys):
    """Two multi-prompt samples must decode and save as an upstream-style folder."""
    _directory, features, meta, _skeleton = soma_fixture
    fixture = tmp_path / "fixture"
    be.save_features_fixture(fixture, [(features, meta), (features, meta)])
    output = tmp_path / "multi_samples"
    code, stdout, stderr = _run_main(
        [
            "a person walks. a person jumps.",
            "--duration",
            "0.4 0.4",
            "--num_samples",
            "2",
            "--features",
            str(fixture),
            "--output",
            str(output),
            "--no-postprocess",
        ],
        capsys,
    )
    assert code == 0, stderr
    # Upstream multi-sample naming: the output stem becomes the folder and the
    # files are <folder name>_00.npz, <folder name>_01.npz.
    assert (output / "multi_samples_00.npz").is_file()
    assert (output / "multi_samples_01.npz").is_file()


@pytest.mark.parametrize(
    ("file_name", "expected_skeleton"),
    [
        ("kimodo-g1-rp-v1-f32.gguf", "g1skel34"),
        ("kimodo-smplx-rp-v1-f32.gguf", "smplx22"),
    ],
)
def test_cli_model_path_only_uses_path_skeleton(
    tmp_path, capsys, file_name, expected_skeleton
):
    """--model-path alone must work for G1/SMPL-X, not validate the SOMA default (P-08)."""
    fake = _fake_flag_binary(tmp_path)
    code, stdout, stderr = _run_main(
        [
            "walk",
            "--backend",
            "cpp",
            "--binary",
            str(fake),
            "--model-path",
            f"/models/{file_name}",
            "--text-bundle",
            "/models/text.gguf",
            "--no-postprocess",
            "--dry-run",
        ],
        capsys,
    )
    assert code == 0, stderr
    command_line = [line for line in stdout.splitlines() if "--features-out" in line]
    assert command_line
    # resolve_model_choice resolves this metadata before the backend runs; the
    # path-derived skeleton is what the request and session use.
    choice = gen.resolve_model_choice(
        gen.parse_args(
            [
                "walk",
                "--model-path",
                f"/models/{file_name}",
                "--text-bundle",
                "/models/text.gguf",
            ]
        ),
        be.MockBackend(),
    )
    assert choice.skeleton_key == expected_skeleton


def test_cli_explicit_model_mismatch_still_rejected(tmp_path, capsys):
    """An explicitly named model must still be checked against --model-path (P-08)."""
    fake = _fake_flag_binary(tmp_path)
    # main() converts BridgeError into a printed error and exit code 1, so the
    # regression is asserted on the returned code and message.
    code, stdout, stderr = _run_main(
        [
            "walk",
            "--backend",
            "cpp",
            "--binary",
            str(fake),
            "--model",
            "kimodo-g1-rp",
            "--model-path",
            "/models/kimodo-smplx-rp-v1-f32.gguf",
            "--text-bundle",
            "/models/text.gguf",
            "--dry-run",
        ],
        capsys,
    )
    assert code == 1
    assert "implies skeleton" in stdout + stderr


def test_cli_cfg_weight_fallback_uses_one_token(tmp_path, capsys):
    """A CLI with only --cfg-weight must receive one comma-separated token (P-19)."""
    fake = tmp_path / "cfg-weight-only"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "if '--help' in sys.argv or '-h' in sys.argv:\n"
        "    print(\"usage: fake --gguf M --text T --frames N --steps N --seed N \"\n"
        "          \"--cfg-type T --cfg-weight W --constraints C \"\n"
        "          \"--first-heading-angle R --num-samples N --num-transition-frames N \"\n"
        "          \"--features-out DIR --meta-out FILE --output DIR\")\n"
        "    raise SystemExit(0)\n"
        "raise SystemExit('unexpected execution')\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    code, stdout, stderr = _run_main(
        [
            "walk",
            "--backend",
            "cpp",
            "--binary",
            str(fake),
            "--model-path",
            "/models/motion.gguf",
            "--text-bundle",
            "/models/text.gguf",
            "--cfg_type",
            "separated",
            "--cfg_weight",
            "2",
            "3",
            "--dry-run",
        ],
        capsys,
    )
    assert code == 0, stderr
    command_line = [line for line in stdout.splitlines() if "--features-out" in line][-1]
    assert "--cfg-weight 2,3" in command_line
    assert "--cfg-weight 2 3" not in command_line


# --------------------------------------------------------------------------------------
# audit regression tests: L-060, L-065, L-069, L-070, L-071, L-074, M-16, M-17, M-19
# --------------------------------------------------------------------------------------


def test_cli_dry_run_works_without_postprocess_extension(tmp_path, capsys, monkeypatch):
    fake = _fake_flag_binary(tmp_path)
    monkeypatch.setattr(gen.motion, "postprocess_available", lambda: False)
    code, stdout, stderr = _run_main(
        [
            "walk",
            "--backend",
            "cpp",
            "--binary",
            str(fake),
            "--model-path",
            "/models/motion.gguf",
            "--text-bundle",
            "/models/text.gguf",
            "--dry-run",
        ],
        capsys,
    )
    assert code == 0, stderr
    assert "Dry run; backend command:" in stdout
    code, stdout, stderr = _run_main(
        [
            "walk",
            "--backend",
            "cpp",
            "--binary",
            str(fake),
            "--model-path",
            "/models/motion.gguf",
            "--text-bundle",
            "/models/text.gguf",
        ],
        capsys,
    )
    assert code == 1
    assert "motion_correction" in stderr


def test_cli_keep_cpp_output_prints_directory(tmp_path, capsys):
    fake = _fake_flag_binary(tmp_path)
    scratch = tmp_path / "cpp_scratch"
    motion_path = tmp_path / "motion.gguf"
    text_bundle = tmp_path / "text.gguf"
    motion_path.write_bytes(b"GGUF")
    text_bundle.write_bytes(b"GGUF")
    code, stdout, stderr = _run_main(
        [
            "walk",
            "--backend",
            "cpp",
            "--binary",
            str(fake),
            "--model-path",
            str(motion_path),
            "--text-bundle",
            str(text_bundle),
            "--cpp-output-dir",
            str(scratch),
            "--keep-cpp-output",
            "--no-postprocess",
            "--output",
            str(tmp_path / "result"),
        ],
        capsys,
    )
    assert code == 0, stderr
    assert f"Kept C++ backend output in {scratch}" in stdout
    assert (scratch / "features.f32").is_file()


def test_cli_uses_meta_fps_unless_fps_flag_given(soma_fixture, tmp_path, capsys, monkeypatch):
    fixture, features, meta, _skeleton = soma_fixture
    captured = []
    real_process = gen.motion.process_samples

    def spy(*args, **kwargs):
        captured.append(kwargs.get("fps"))
        return real_process(*args, **kwargs)

    monkeypatch.setattr(gen.motion, "process_samples", spy)
    code, stdout, stderr = _run_main(
        [
            "walk",
            "--features",
            str(fixture),
            "--no-postprocess",
            "--output",
            str(tmp_path / "default_fps"),
        ],
        capsys,
    )
    assert code == 0, stderr
    assert captured[-1] is None
    code, stdout, stderr = _run_main(
        [
            "walk",
            "--features",
            str(fixture),
            "--fps",
            "25",
            "--no-postprocess",
            "--output",
            str(tmp_path / "explicit_fps"),
        ],
        capsys,
    )
    assert code == 0, stderr
    assert captured[-1] == 25.0


def test_cli_cpp_and_features_are_mutually_exclusive(soma_fixture, capsys):
    fixture, features, meta, _skeleton = soma_fixture
    code, stdout, stderr = _run_main(
        ["walk", "--backend", "cpp", "--features", str(fixture)], capsys
    )
    assert code == 1
    assert "cannot be combined" in stderr


def test_cli_template_missing_binary_exposed_in_dry_run(tmp_path, capsys):
    code, stdout, stderr = _run_main(
        [
            "walk",
            "--backend",
            "cpp",
            "--command-template",
            "--write-features {features_out} --my-frames {frames}",
            "--dry-run",
        ],
        capsys,
    )
    assert code == 1
    assert "without an executable name" in stderr


def test_resolve_model_choice_skeleton_flags_for_path_and_features(g1_fixture):
    directory, features, meta, skeleton = g1_fixture
    empty_backend = be.MockBackend()
    g1_choice = gen.resolve_model_choice(
        gen.parse_args(["walk", "--model-path", "/models/Kimodo-G1-RP-v1-f32.gguf"]),
        empty_backend,
    )
    assert g1_choice.skeleton_key == "g1skel34"
    assert g1_choice.is_g1 is True and g1_choice.is_smplx is False
    smplx_choice = gen.resolve_model_choice(
        gen.parse_args(["walk", "--model-path", "/models/Kimodo-SMPLX-RP-v1-f32.gguf"]),
        empty_backend,
    )
    assert smplx_choice.skeleton_key == "smplx22"
    assert smplx_choice.is_smplx is True and smplx_choice.is_g1 is False
    feature_backend = be.MockBackend.from_directory(directory)
    feature_choice = gen.resolve_model_choice(gen.parse_args(["walk"]), feature_backend)
    assert feature_choice.source == "features"
    assert feature_choice.is_g1 is True and feature_choice.is_smplx is False


def test_resolve_model_choice_accepts_equivalent_relative_paths(tmp_path, monkeypatch):
    model_file = tmp_path / "Kimodo-SOMA-RP-v1-f32.gguf"
    model_file.write_bytes(b"GGUF")
    monkeypatch.chdir(tmp_path)
    choice = gen.resolve_model_choice(
        gen.parse_args(
            ["walk", "--model", "./Kimodo-SOMA-RP-v1-f32.gguf", "--model-path", model_file.name]
        ),
        be.MockBackend(),
    )
    assert choice.source == "path" and choice.skeleton_key == "soma30"


def test_cli_backend_arg_frames_replaces_generated_frames_flag(tmp_path, capsys):
    fake = _fake_hybrid_binary(tmp_path)
    code, stdout, stderr = _run_main(
        [
            "A person walks.",
            "--backend",
            "cpp",
            "--binary",
            str(fake),
            "--model-path",
            "/models/motion.gguf",
            "--text-bundle",
            "/models/text.gguf",
            "--backend-arg=--num-frames 8,10",
            "--dry-run",
        ],
        capsys,
    )
    assert code == 0, stderr
    command_line = [line for line in stdout.splitlines() if "--features-out" in line][-1]
    tokens = __import__("shlex").split(command_line)
    assert "--frames" not in tokens
    assert tokens.count("--num-frames") == 1
    assert tokens[tokens.index("--num-frames") + 1] == "8,10"
