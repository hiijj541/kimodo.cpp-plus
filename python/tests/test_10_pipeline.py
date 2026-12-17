"""T7 pipeline tests: features -> vendored inverse -> postprocess -> SOMA-77 -> exports.

Features are produced from the real upstream demo motions with the vendored
`KimodoMotionRep` encoder (encode -> inverse round-trip checked), so the tests
exercise the exact upstream-equivalent math without GGUF weights or the C++ binary.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import requires_bvhio
from kimodo.assets import DEMO_EXAMPLES_ROOT
from kimodo.constraints import load_constraints_lst
from kimodo.exports.motion_io import load_amass_npz, load_g1_csv, load_kimodo_npz
from kimodo.exports.bvh import bvh_to_kimodo_motion
from kimodo.geometry import axis_angle_to_matrix
from kimodo.skeleton import build_skeleton
from kimodo_plus import backend as be
from kimodo_plus import motion as mo
from kimodo_plus import skeleton as sk
from kimodo_plus.errors import BridgeError, FeatureFormatError

SOMA_DEMO = "kimodo-soma-rp/04_ee_constraint"
SOMA_CONSTRAINTS = SOMA_DEMO + "/constraints.json"
SOMA_FULLBODY = "kimodo-soma-rp/03_full_body_keyframes"
SOMA_FULLBODY_CONSTRAINTS = SOMA_FULLBODY + "/constraints.json"
SOMA_ROOT2D = "kimodo-soma-rp/05_root_path"
SOMA_ROOT2D_CONSTRAINTS = SOMA_ROOT2D + "/constraints.json"
G1_DEMO = "kimodo-g1-rp/04_ee_constraint"
G1_CONSTRAINTS = G1_DEMO + "/constraints.json"


def _demo_path(rel: str) -> Path:
    return Path(DEMO_EXAMPLES_ROOT) / rel


def _encode_motion(local_rot_mats, root_positions, skeleton, *, to_normalize=False, stats=None):
    features = sk.encode_features(
        local_rot_mats,
        root_positions,
        skeleton,
        30.0,
        to_normalize=to_normalize,
        stats=stats,
    )
    meta = {
        "format": be.FEATURES_FORMAT,
        "frames": int(features.shape[0]),
        "motion_dim": int(features.shape[1]),
        "joints": int(skeleton.nbjoints),
        "skeleton": skeleton.name,
        "fps": 30.0,
        "is_normalized": bool(to_normalize),
    }
    if to_normalize and stats is not None:
        meta["stats"] = {
            "global_root": {"mean": stats.mean[:5].tolist(), "std": stats.std[:5].tolist()},
            "body": {"mean": stats.mean[5:].tolist(), "std": stats.std[5:].tolist()},
        }
    return features, meta


def _load_demo_motion(rel: str):
    data = np.load(_demo_path(rel))
    posed_joints = torch.from_numpy(np.asarray(data["posed_joints"]))
    global_rot_mats = torch.from_numpy(np.asarray(data["global_rot_mats"]))
    skeleton = build_skeleton(int(posed_joints.shape[1]))
    local_rot_mats = skeleton.global_rots_to_local_rots(global_rot_mats)
    root_positions = posed_joints[:, skeleton.root_idx, :].clone()
    return {
        "skeleton": skeleton,
        "local_rot_mats": local_rot_mats,
        "root_positions": root_positions,
        "posed_joints": posed_joints,
        "global_rot_mats": global_rot_mats,
        "foot_contacts": torch.from_numpy(np.asarray(data["foot_contacts"])),
    }


@pytest.fixture(scope="session")
def soma_motion():
    return _load_demo_motion(SOMA_DEMO + "/motion.npz")


@pytest.fixture(scope="session")
def g1_motion():
    return _load_demo_motion(G1_DEMO + "/motion.npz")


@pytest.fixture(scope="session")
def soma_features(soma_motion):
    features, meta = _encode_motion(
        soma_motion["local_rot_mats"], soma_motion["root_positions"], soma_motion["skeleton"]
    )
    return features, meta


@pytest.fixture(scope="session")
def g1_features(g1_motion):
    features, meta = _encode_motion(
        g1_motion["local_rot_mats"], g1_motion["root_positions"], g1_motion["skeleton"]
    )
    return features, meta


@pytest.fixture(scope="session")
def synthetic_stats(soma_motion):
    skeleton = soma_motion["skeleton"]
    dim = sk.motion_dim(skeleton)
    rng = np.random.default_rng(1234)
    spec = {
        "global_root": {
            "mean": (0.05 * rng.standard_normal(5)).astype(np.float32).tolist(),
            "std": (1.0 + 0.1 * rng.random(5)).astype(np.float32).tolist(),
        },
        "body": {
            "mean": (0.05 * rng.standard_normal(dim - 5)).astype(np.float32).tolist(),
            "std": (1.0 + 0.1 * rng.random(dim - 5)).astype(np.float32).tolist(),
        },
    }
    return spec


# --------------------------------------------------------------------------------------
# features validation / inverse round-trip
# --------------------------------------------------------------------------------------


def test_validate_features_errors(soma_features):
    features, meta = soma_features
    assert mo.validate_features(features, skeleton="soma30").shape == features.shape
    with pytest.raises(FeatureFormatError, match="2-D"):
        mo.validate_features(features[None])
    with pytest.raises(FeatureFormatError, match="motion dimension"):
        mo.validate_features(features[:, :-1], skeleton="soma30")
    with pytest.raises(FeatureFormatError, match="meta says frames"):
        mo.validate_features(features, frames=features.shape[0] + 1)
    bad = features.copy()
    bad[0, 0] = np.nan
    with pytest.raises(FeatureFormatError, match="non-finite"):
        mo.validate_features(bad, skeleton="soma30")
    assert mo.validate_features(bad, skeleton="soma30", allow_nonfinite=True).shape == features.shape


def test_encode_inverse_roundtrip_soma(soma_motion, soma_features):
    features, meta = soma_features
    skeleton = soma_motion["skeleton"]
    output = mo.decode_features(features, skeleton, 30.0)
    assert set(output) == set(mo.OUTPUT_KEYS)
    assert tuple(output["local_rot_mats"].shape) == (features.shape[0], 30, 3, 3)
    assert tuple(output["foot_contacts"].shape) == (features.shape[0], 4)
    assert output["foot_contacts"].dtype == torch.bool
    max_diff = float((output["posed_joints"] - soma_motion["posed_joints"]).abs().max())
    print(f"encode->inverse posed_joints max|d| = {max_diff:.3e}")
    assert max_diff < 1e-5
    # global rotations are recovered exactly (cont6d -> matrix, float32 round-trip)
    assert float((output["global_rot_mats"] - soma_motion["global_rot_mats"]).abs().max()) < 1e-5


def test_inverse_normalized_roundtrip(soma_motion, synthetic_stats):
    features, meta = _encode_motion(
        soma_motion["local_rot_mats"],
        soma_motion["root_positions"],
        soma_motion["skeleton"],
        to_normalize=True,
        stats=sk.stats_from_spec(synthetic_stats),
    )
    assert meta["is_normalized"] is True
    output = mo.decode_features(
        features,
        soma_motion["skeleton"],
        30.0,
        is_normalized=True,
        stats=synthetic_stats,
    )
    max_diff = float((output["posed_joints"] - soma_motion["posed_joints"]).abs().max())
    print(f"normalized encode->inverse posed_joints max|d| = {max_diff:.3e}")
    assert max_diff < 1e-5


def test_stats_loading_forms(tmp_path, soma_motion, synthetic_stats):
    skeleton = soma_motion["skeleton"]
    dim = sk.motion_dim(skeleton)
    stats = sk.stats_from_spec(synthetic_stats)
    assert int(stats.mean.shape[0]) == dim

    json_path = tmp_path / "stats.json"
    json_path.write_text(json.dumps(synthetic_stats))
    loaded = sk.load_stats(json_path, skeleton=skeleton)
    assert float((loaded.mean - stats.mean).abs().max()) == 0.0

    npz_path = tmp_path / "stats.npz"
    np.savez(npz_path, mean=stats.mean.numpy(), std=stats.std.numpy())
    assert int(sk.load_stats(npz_path, skeleton=skeleton).mean.shape[0]) == dim

    split = tmp_path / "split"
    for name, values in (
        ("global_root", (stats.mean[:5], stats.std[:5])),
        ("local_root", (torch.zeros(4), torch.ones(4))),
        ("body", (stats.mean[5:], stats.std[5:])),
    ):
        (split / name).mkdir(parents=True)
        np.save(split / name / "mean.npy", values[0].numpy())
        np.save(split / name / "std.npy", values[1].numpy())
    split_stats = sk.load_stats(split, skeleton=skeleton)
    assert float((split_stats.mean - stats.mean).abs().max()) == 0.0

    flat = tmp_path / "flat"
    flat.mkdir()
    flat_mean = torch.cat([stats.mean[:5], torch.zeros(4), stats.mean[5:]])
    flat_std = torch.cat([stats.std[:5], torch.ones(4), stats.std[5:]])
    np.save(flat / "mean.npy", flat_mean.numpy())
    np.save(flat / "std.npy", flat_std.numpy())
    flat_stats = sk.load_stats(flat, skeleton=skeleton)
    assert float((flat_stats.mean - stats.mean).abs().max()) == 0.0

    rep = sk.get_motion_rep(skeleton, 30.0, stats=synthetic_stats)
    assert int(rep.stats.mean.shape[0]) == dim
    with pytest.raises(FeatureFormatError):
        sk.load_stats(tmp_path / "missing.json")


def test_build_skeleton_for_forms():
    assert sk.build_skeleton_for("soma30").nbjoints == 30
    assert sk.build_skeleton_for("somaskel30").nbjoints == 30
    assert sk.build_skeleton_for("g1").nbjoints == 34
    assert sk.build_skeleton_for(22).nbjoints == 22
    assert sk.build_skeleton_for({"skeleton": "somaskel77"}).nbjoints == 77
    assert sk.build_skeleton_for({"joints": 30}).nbjoints == 30
    with pytest.raises(ValueError, match="Unknown skeleton"):
        sk.build_skeleton_for("not-a-skeleton")
    with pytest.raises(ValueError, match="Unsupported joint count"):
        sk.build_skeleton_for(999)
    with pytest.raises(FeatureFormatError, match="inconsistent"):
        sk.skeleton_from_meta({"skeleton": "somaskel30", "joints": 77})


# --------------------------------------------------------------------------------------
# postprocess + SOMA 77 expansion
# --------------------------------------------------------------------------------------


@pytest.mark.skipif(not mo.postprocess_available(), reason="motion_correction extension not installed")
def test_process_sample_soma_ee_postprocess(soma_features, soma_motion):
    features, meta = soma_features
    constraints_path = _demo_path(SOMA_CONSTRAINTS)
    result = mo.process_sample(features, meta, constraints_path=constraints_path, postprocess=True)
    assert result.postprocessed is True
    assert result.session_skeleton.nbjoints == 30
    assert result.skeleton.nbjoints == 77
    assert result.num_frames == features.shape[0]
    assert set(result.output) == set(mo.OUTPUT_KEYS)
    assert tuple(result.output["local_rot_mats"].shape) == (features.shape[0], 77, 3, 3)
    assert tuple(result.output["posed_joints"].shape) == (features.shape[0], 77, 3)
    assert tuple(result.output["foot_contacts"].shape) == (features.shape[0], 6)
    assert tuple(result.output["root_positions"].shape) == (features.shape[0], 3)
    for key, value in result.output.items():
        assert torch.isfinite(value).all(), key
    # expanded local rotations are valid rotation matrices
    local = result.output["local_rot_mats"]
    eye = torch.eye(3).expand_as(local)
    assert torch.allclose(local.transpose(-1, -2) @ local, eye, atol=1e-4)
    # FK of the expanded motion reproduces posed_joints
    skeleton77 = result.skeleton
    _, posed, _ = skeleton77.fk(result.output["local_rot_mats"], result.output["root_positions"])
    assert float((posed - result.output["posed_joints"]).abs().max()) < 1e-4
    # 4 -> 6 foot contact expansion matches upstream output_to_SOMASkeleton77
    raw = mo.decode_features(features, result.session_skeleton, 30.0)
    expected = result.session_skeleton.output_to_SOMASkeleton77(
        {key: raw[key] for key in mo.OUTPUT_KEYS}
    )["foot_contacts"]
    assert torch.equal(expected, result.output["foot_contacts"])
    # constraints are honored at the session skeleton level (joint indices are session
    # skeleton indices, so compare before the 30->77 expansion), and the expanded output
    # is exactly output_to_SOMASkeleton77 of the corrected session output.
    raw = mo.decode_features(features, result.session_skeleton, 30.0)
    constraints = load_constraints_lst(str(constraints_path), result.session_skeleton)
    corrected = mo.postprocess_output(raw, result.session_skeleton, constraints)
    for constraint in constraints:
        if not hasattr(constraint, "pos_indices"):
            continue
        frames = constraint.frame_indices
        target = constraint.global_joints_positions[:, constraint.pos_indices]
        after = corrected["posed_joints"][frames][:, constraint.pos_indices]
        error = float((after - target).norm(dim=-1).mean())
        assert error < 0.1, (constraint.name, error)
    expected = result.session_skeleton.output_to_SOMASkeleton77(
        {key: corrected[key] for key in mo.OUTPUT_KEYS}
    )
    for key in mo.OUTPUT_KEYS:
        if key == "foot_contacts":
            assert torch.equal(result.output[key], expected[key])
        else:
            assert float((result.output[key] - expected[key]).abs().max()) == 0.0


def test_process_sample_without_postprocess_contract(soma_features):
    features, meta = soma_features
    result = mo.process_sample(features, meta, postprocess=False)
    assert result.postprocessed is False
    assert result.skeleton.nbjoints == 77
    raw = mo.decode_features(features, result.session_skeleton, 30.0)
    expected = result.session_skeleton.output_to_SOMASkeleton77({key: raw[key] for key in mo.OUTPUT_KEYS})
    for key in mo.OUTPUT_KEYS:
        if key == "foot_contacts":
            assert torch.equal(result.output[key], expected[key])
        else:
            assert float((result.output[key] - expected[key]).abs().max()) == 0.0


@pytest.mark.skipif(not mo.postprocess_available(), reason="motion_correction extension not installed")
def test_process_sample_fullbody_postprocess(soma_features):
    features, meta = soma_features
    result = mo.process_sample(
        features, meta, constraints_path=_demo_path(SOMA_FULLBODY_CONSTRAINTS), postprocess=True
    )
    assert result.skeleton.nbjoints == 77
    assert torch.isfinite(result.output["posed_joints"]).all()


@pytest.mark.skipif(not mo.postprocess_available(), reason="motion_correction extension not installed")
def test_process_sample_g1_postprocess(g1_features):
    features, meta = g1_features
    result = mo.process_sample(
        features, meta, constraints_path=_demo_path(G1_CONSTRAINTS), postprocess=True
    )
    assert result.session_skeleton.nbjoints == 34
    assert result.skeleton.nbjoints == 34
    assert tuple(result.output["foot_contacts"].shape) == (features.shape[0], 4)
    for value in result.output.values():
        assert torch.isfinite(value).all()


@pytest.mark.skipif(not mo.postprocess_available(), reason="motion_correction extension not installed")
def test_process_sample_single_frame_postprocess_rejected(soma_features):
    features, meta = soma_features
    single_meta = dict(meta)
    single_meta["frames"] = 1
    with pytest.raises(BridgeError, match="at least 2 frames"):
        mo.process_sample(features[:1], single_meta, postprocess=True)
    # A 1-frame sample still degrades explicit to the non-postprocessed path.
    result = mo.process_sample(features[:1], single_meta, postprocess=False)
    assert result.postprocessed is False
    assert result.num_frames == 1


@pytest.mark.skipif(not mo.postprocess_available(), reason="motion_correction extension not installed")
def test_postprocess_output_zero_frames_rejected():
    skeleton = build_skeleton(30)
    output = {
        "local_rot_mats": torch.eye(3).expand(0, 30, 3, 3).clone(),
        "root_positions": torch.zeros(0, 3),
        "foot_contacts": torch.zeros(0, 4),
    }
    with pytest.raises(BridgeError, match="at least 2 frames"):
        mo.postprocess_output(output, skeleton)


def test_postprocess_missing_extension_error(soma_features, monkeypatch):
    import kimodo_plus.motion as motion_module

    features, meta = soma_features
    monkeypatch.setattr(motion_module, "postprocess_available", lambda: False)
    with pytest.raises(BridgeError, match="motion_correction"):
        mo.process_sample(features, meta, postprocess=True)


def test_postprocess_default_rule():
    assert mo.postprocess_default("kimodo-soma-rp") is True
    assert mo.postprocess_default("kimodo-smplx-rp") is True
    assert mo.postprocess_default("kimodo-soma-rp-v1.2") is True
    assert mo.postprocess_default("kimodo-g1-rp") is False
    assert mo.postprocess_default("kimodo-g1-seed-v1") is False
    assert mo.postprocess_default("kimodo-soma-rp", no_postprocess=True) is False
    assert mo.postprocess_default(None, no_postprocess=False) is True
    assert mo.postprocess_default(None, no_postprocess=True) is False


def test_load_constraints_errors(tmp_path):
    skeleton = build_skeleton(30)
    assert mo.load_constraints(None, skeleton) == []
    with pytest.raises(FileNotFoundError):
        mo.load_constraints(tmp_path / "missing.json", skeleton)
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"type": "bogus"}]))
    with pytest.raises(BridgeError, match="failed to load constraints"):
        mo.load_constraints(bad, skeleton)


# --------------------------------------------------------------------------------------
# exports
# --------------------------------------------------------------------------------------


def _soma_output(features, meta, *, postprocess=False, constraints_path=None):
    return mo.process_sample(
        features, meta, constraints_path=constraints_path, postprocess=postprocess
    )


def test_save_kimodo_npz_reload_equality(tmp_path, soma_features):
    features, meta = soma_features
    output = _soma_output(features, meta)
    path = mo.save_kimodo_npz(tmp_path / "motion.npz", output)
    assert path.is_file()
    reloaded = load_kimodo_npz(str(path))
    assert set(reloaded) == set(mo.OUTPUT_KEYS)
    for key in mo.OUTPUT_KEYS:
        np.testing.assert_array_equal(reloaded[key], output.output[key].numpy())


@requires_bvhio
@pytest.mark.skipif(not mo.postprocess_available(), reason="motion_correction extension not installed")
def test_save_bvh_parse_back(tmp_path, soma_features):
    features, meta = soma_features
    output = _soma_output(features, meta, postprocess=True, constraints_path=_demo_path(SOMA_CONSTRAINTS))
    path = mo.save_bvh(tmp_path / "motion.bvh", output)
    assert path.is_file() and path.stat().st_size > 0
    parsed, bvh_fps = bvh_to_kimodo_motion(str(path))
    assert abs(bvh_fps - 30.0) < 1e-6
    assert tuple(parsed["local_rot_mats"].shape) == (output.num_frames, 77, 3, 3)
    local_diff = float((parsed["local_rot_mats"] - output.output["local_rot_mats"]).abs().max())
    root_diff = float((parsed["root_positions"] - output.output["root_positions"]).abs().max())
    print(f"BVH round-trip local max|d|={local_diff:.3e} root max|d|={root_diff:.3e}")
    assert local_diff < 1e-4
    assert root_diff < 1e-5
    # standard-T-pose variant writes a parseable file too
    path2 = mo.save_bvh(tmp_path / "motion_tpose.bvh", output, standard_tpose=True)
    parsed2, _ = bvh_to_kimodo_motion(str(path2))
    assert tuple(parsed2["local_rot_mats"].shape)[:2] == (output.num_frames, 77)


def test_save_g1_csv_roundtrip(tmp_path, g1_features):
    features, meta = g1_features
    output = _soma_output(features, meta)
    path = mo.save_g1_csv(tmp_path / "motion.csv", output)
    assert path.is_file()
    qpos = np.loadtxt(path, delimiter=",")
    assert qpos.shape == (output.num_frames, 36)
    reloaded = load_g1_csv(str(path))
    assert tuple(reloaded["local_rot_mats"].shape) == (output.num_frames, 34, 3, 3)
    root_diff = float((reloaded["root_positions"] - output.output["root_positions"]).abs().max())
    assert root_diff < 1e-4


def test_save_amass_npz_roundtrip(tmp_path):
    skeleton = build_skeleton(22)
    num_frames = 24
    rng = np.random.default_rng(7)
    axis_angles = torch.from_numpy((0.2 * rng.standard_normal((num_frames, 22, 3))).astype(np.float32))
    local_rot_mats = axis_angle_to_matrix(axis_angles)
    root_positions = torch.from_numpy(
        np.stack(
            [
                0.01 * np.arange(num_frames),
                np.full(num_frames, 0.9),
                0.02 * np.arange(num_frames),
            ],
            axis=-1,
        ).astype(np.float32)
    )
    features, meta = _encode_motion(local_rot_mats, root_positions, skeleton)
    output = mo.process_sample(features, meta, postprocess=False)
    assert output.skeleton.nbjoints == 22
    path = mo.save_amass_npz(tmp_path / "motion_amass.npz", output)
    assert path.is_file()
    with np.load(path) as data:
        assert {"trans", "root_orient", "pose_body", "mocap_frame_rate"} <= set(data.files)
    reloaded = load_amass_npz(str(path))
    assert tuple(reloaded["local_rot_mats"].shape) == (num_frames, 22, 3, 3)
    local_diff = float((reloaded["local_rot_mats"] - local_rot_mats).abs().max())
    root_diff = float((reloaded["root_positions"] - root_positions).abs().max())
    print(f"AMASS round-trip local max|d|={local_diff:.3e} root max|d|={root_diff:.3e}")
    assert local_diff < 1e-4
    assert root_diff < 1e-4


def test_resolve_formats_rules():
    soma77 = build_skeleton(77)
    g1 = build_skeleton(34)
    smplx = build_skeleton(22)
    assert mo.resolve_formats("kimodo-soma-rp", soma77) == ["kimodo"]
    assert mo.resolve_formats("kimodo-soma-rp", soma77, bvh=True) == ["kimodo", "bvh"]
    assert mo.resolve_formats("kimodo-smplx-rp", smplx) == ["kimodo", "amass"]
    assert mo.resolve_formats("kimodo-g1-rp", g1) == ["kimodo", "g1-csv"]
    assert mo.resolve_formats(None, g1) == ["kimodo", "g1-csv"]
    assert mo.resolve_formats(None, smplx) == ["kimodo", "amass"]
    assert mo.resolve_formats("kimodo-soma-rp", soma77, requested=["bvh", "kimodo-npz"]) == ["bvh", "kimodo"]
    with pytest.raises(ValueError, match="AMASS"):
        mo.resolve_formats("kimodo-soma-rp", soma77, requested=["amass"])
    with pytest.raises(ValueError, match="G1"):
        mo.resolve_formats("kimodo-soma-rp", soma77, requested=["csv"])
    with pytest.raises(ValueError, match="Unknown output format"):
        mo.resolve_formats("kimodo-soma-rp", soma77, requested=["bogus"])


def test_save_outputs_single_and_multi(tmp_path, soma_features):
    features, meta = soma_features
    output = _soma_output(features, meta)
    single = mo.save_outputs([output], str(tmp_path / "one"), model_name="kimodo-soma-rp")
    assert single.formats == ["kimodo"]
    assert (tmp_path / "one.npz").is_file()

    multi = mo.save_outputs(
        [output, output],
        str(tmp_path / "many" / "motion.npz"),
        model_name="kimodo-soma-rp",
        save_example_dir=True,
        example_meta={"text": "walk.", "duration": output.num_frames / 30.0},
    )
    folder = tmp_path / "many" / "motion"
    assert (folder / "motion_00.npz").is_file()
    assert (folder / "motion_01.npz").is_file()
    assert len(multi.kimodo_npz) == 2
    example_root = tmp_path / "many" / "motion_examples"
    assert (example_root / "motion_example_00" / "motion.npz").is_file()
    assert (example_root / "motion_example_01" / "meta.json").is_file()
    meta_reloaded = json.loads((example_root / "motion_example_00" / "meta.json").read_text())
    assert meta_reloaded["text"] == "walk."


@requires_bvhio
def test_save_outputs_single_and_multi_with_bvh(tmp_path, soma_features):
    features, meta = soma_features
    output = _soma_output(features, meta)
    single = mo.save_outputs(
        [output], str(tmp_path / "one_bvh"), model_name="kimodo-soma-rp", bvh=True
    )
    assert single.formats == ["kimodo", "bvh"]
    assert (tmp_path / "one_bvh.npz").is_file()
    assert (tmp_path / "one_bvh.bvh").is_file()
    multi = mo.save_outputs(
        [output, output],
        str(tmp_path / "many_bvh" / "motion.npz"),
        model_name="kimodo-soma-rp",
        bvh=True,
    )
    folder = tmp_path / "many_bvh" / "motion"
    assert (folder / "motion_00.bvh").is_file()
    assert (folder / "motion_01.bvh").is_file()


def test_save_outputs_example_dir_with_constraints(tmp_path, soma_features):
    features, meta = soma_features
    output = _soma_output(features, meta)
    constraints_path = _demo_path(SOMA_CONSTRAINTS)
    result = mo.save_outputs(
        [output],
        str(tmp_path / "demo"),
        model_name="kimodo-soma-rp",
        save_example_dir=True,
        constraints_path=constraints_path,
        example_meta={"text": "walk.", "duration": 5.0, "num_samples": 1, "seed": 48, "diffusion_steps": 100},
    )
    example = tmp_path / "demo_example"
    assert result.example_dirs == [example]
    assert (example / "motion.npz").is_file()
    assert (example / "constraints.json").is_file()
    assert (example / "meta.json").is_file()
    with pytest.raises(FileExistsError):
        mo.save_outputs(
            [output],
            str(tmp_path / "demo"),
            model_name="kimodo-soma-rp",
            save_example_dir=True,
            example_meta={},
        )


# --------------------------------------------------------------------------------------
# MockBackend end-to-end (the "no weights" pipeline)
# --------------------------------------------------------------------------------------


@pytest.mark.skipif(not mo.postprocess_available(), reason="motion_correction extension not installed")
def test_mock_backend_pipeline_soma(tmp_path, soma_features):
    features, meta = soma_features
    fixture_dir = tmp_path / "fixture"
    be.save_features_fixture(fixture_dir, [(features, meta)])
    backend = be.MockBackend.from_directory(fixture_dir)
    request = be.GenerationRequest(
        segments=(("A person picks up an object.", meta["frames"]),),
        model="kimodo-soma-rp",
        expected_skeleton="soma30",
        constraints_path=str(_demo_path(SOMA_CONSTRAINTS)),
    )
    result = backend.generate(request)
    outputs = mo.process_samples(
        result.samples,
        session_skeleton="soma30",
        constraints_path=request.constraints_path,
        postprocess=True,
    )
    assert len(outputs) == 1
    saved = mo.save_outputs(
        outputs,
        str(tmp_path / "out" / "motion"),
        model_name="kimodo-soma-rp",
        save_example_dir=True,
        constraints_path=request.constraints_path,
        example_meta={"text": "A person picks up an object.", "duration": meta["frames"] / 30.0},
    )
    assert (tmp_path / "out" / "motion.npz").is_file()
    assert not (tmp_path / "out" / "motion.bvh").exists()
    assert len(saved.example_dirs) == 1
    reloaded = load_kimodo_npz(str(tmp_path / "out" / "motion.npz"))
    assert tuple(reloaded["posed_joints"].shape) == (meta["frames"], 77, 3)


@requires_bvhio
@pytest.mark.skipif(not mo.postprocess_available(), reason="motion_correction extension not installed")
def test_mock_backend_pipeline_soma_with_bvh(tmp_path, soma_features):
    features, meta = soma_features
    fixture_dir = tmp_path / "fixture"
    be.save_features_fixture(fixture_dir, [(features, meta)])
    backend = be.MockBackend.from_directory(fixture_dir)
    request = be.GenerationRequest(
        segments=(("A person picks up an object.", meta["frames"]),),
        model="kimodo-soma-rp",
        expected_skeleton="soma30",
        constraints_path=str(_demo_path(SOMA_CONSTRAINTS)),
    )
    result = backend.generate(request)
    outputs = mo.process_samples(
        result.samples,
        session_skeleton="soma30",
        constraints_path=request.constraints_path,
        postprocess=True,
    )
    saved = mo.save_outputs(
        outputs,
        str(tmp_path / "out_bvh" / "motion"),
        model_name="kimodo-soma-rp",
        bvh=True,
        example_meta={"text": "A person picks up an object.", "duration": meta["frames"] / 30.0},
    )
    assert (tmp_path / "out_bvh" / "motion.npz").is_file()
    assert (tmp_path / "out_bvh" / "motion.bvh").is_file()
    assert saved.bvh and saved.bvh[0].is_file()


def test_mock_backend_pipeline_g1(tmp_path, g1_features):
    features, meta = g1_features
    fixture_dir = tmp_path / "fixture"
    be.save_features_fixture(fixture_dir, [(features, meta)])
    backend = be.MockBackend.from_directory(fixture_dir)
    result = backend.generate(
        be.GenerationRequest(
            segments=(("A person walks.", meta["frames"]),),
            model="kimodo-g1-rp",
            expected_skeleton="g1skel34",
        )
    )
    outputs = mo.process_samples(
        result.samples,
        session_skeleton="g1skel34",
        postprocess=False,
    )
    saved = mo.save_outputs(outputs, str(tmp_path / "g1"), model_name="kimodo-g1-rp")
    assert saved.formats == ["kimodo", "g1-csv"]
    assert (tmp_path / "g1.npz").is_file() and (tmp_path / "g1.csv").is_file()
    qpos = np.loadtxt(tmp_path / "g1.csv", delimiter=",")
    assert qpos.shape == (meta["frames"], 36)


def test_soma77_session_skeleton(soma_motion):
    """SOMA-77 can also be used directly as the session skeleton (no expansion needed)."""
    sk30 = soma_motion["skeleton"]
    local77 = sk30.to_SOMASkeleton77(soma_motion["local_rot_mats"])
    root = soma_motion["root_positions"]
    skeleton77 = build_skeleton(77)
    features, meta = _encode_motion(local77, root, skeleton77)
    assert meta["motion_dim"] == 9 + 12 * 77 == 933
    result = mo.process_sample(features, meta, postprocess=False)
    assert result.session_skeleton.nbjoints == 77
    assert result.skeleton.nbjoints == 77
    assert tuple(result.output["local_rot_mats"].shape) == (local77.shape[0], 77, 3, 3)
    # the motion representation always stores 4 contact channels; the 4 -> 6 expansion is
    # part of the SOMA30 -> SOMA77 *output* contract (a SOMA77 session skeleton is already 77)
    assert tuple(result.output["foot_contacts"].shape) == (local77.shape[0], 4)
    _, posed77, _ = skeleton77.fk(local77, root)
    assert float((result.output["posed_joints"] - posed77).abs().max()) < 1e-5


def test_process_samples_shared_constraints(soma_features):
    features, meta = soma_features
    outputs = mo.process_samples(
        [(features, meta), (features, meta)],
        session_skeleton="soma30",
        postprocess=False,
    )
    assert len(outputs) == 2
    assert all(output.skeleton.nbjoints == 77 for output in outputs)


# --------------------------------------------------------------------------------------
# audit regression tests: L-077..L-085, L-087
# --------------------------------------------------------------------------------------


def test_process_sample_empty_frames_rejected(soma_motion):
    skeleton = soma_motion["skeleton"]
    with pytest.raises(FeatureFormatError, match="at least one frame"):
        mo.validate_features(np.zeros((0, 369), dtype=np.float32), skeleton=skeleton)
    meta = {
        "frames": 0,
        "motion_dim": 369,
        "joints": 30,
        "skeleton": "somaskel30",
        "is_normalized": False,
    }
    with pytest.raises(FeatureFormatError, match="at least one frame"):
        mo.process_sample(np.zeros((0, 369), dtype=np.float32), meta, postprocess=False)


def test_decode_features_normalized_without_stats_raises_feature_error(soma_features):
    features, meta = soma_features
    skeleton = build_skeleton(30)
    with pytest.raises(FeatureFormatError, match="normalization statistics"):
        mo.decode_features(features, skeleton, 30.0, is_normalized=True)


def test_decode_features_and_process_sample_preserve_keep_extra(soma_features):
    features, meta = soma_features
    skeleton = build_skeleton(30)
    plain = mo.decode_features(features, skeleton, 30.0)
    assert set(plain) == set(mo.OUTPUT_KEYS)
    extra = mo.decode_features(features, skeleton, 30.0, keep_extra=True)
    assert "all_positions" in extra
    assert {"positions", "rotations"} <= set(extra["all_positions"])
    plain_output = mo.process_sample(features, meta, postprocess=False)
    assert set(plain_output.output) == set(mo.OUTPUT_KEYS)
    extra_output = mo.process_sample(features, meta, postprocess=False, keep_extra=True)
    assert "all_positions" in extra_output.output


def test_save_kimodo_npz_adds_npz_suffix(tmp_path, soma_features):
    features, meta = soma_features
    output = _soma_output(features, meta)
    path = mo.save_kimodo_npz(tmp_path / "stem", output)
    assert path == tmp_path / "stem.npz"
    assert path.is_file()
    assert not (tmp_path / "stem").exists()
    reloaded = load_kimodo_npz(str(path))
    assert set(reloaded) == set(mo.OUTPUT_KEYS)


def test_process_sample_does_not_alias_input_feature_buffer(soma_features):
    features, meta = soma_features
    input_array = np.array(features, dtype=np.float32, copy=True)
    output = mo.process_sample(input_array, meta, postprocess=False)
    assert not np.shares_memory(output.features, input_array)
    local_snapshot = output.output["local_rot_mats"].clone()
    global_snapshot = output.output["global_rot_mats"].clone()
    posed_snapshot = output.output["posed_joints"].clone()
    stored_snapshot = output.features.copy()
    input_array += 123.0
    assert torch.equal(output.output["local_rot_mats"], local_snapshot)
    assert torch.equal(output.output["global_rot_mats"], global_snapshot)
    assert torch.equal(output.output["posed_joints"], posed_snapshot)
    np.testing.assert_array_equal(output.features, stored_snapshot)

    decode_input = np.array(features, dtype=np.float32, copy=True)
    decoded = mo.decode_features(decode_input, build_skeleton(30), 30.0)
    decoded_snapshot = decoded["local_rot_mats"].clone()
    decode_input[:] = -9.0
    assert torch.equal(decoded["local_rot_mats"], decoded_snapshot)


def test_resolve_formats_explicit_request_keeps_bvh_flag():
    soma77 = build_skeleton(77)
    smplx = build_skeleton(22)
    assert mo.resolve_formats("kimodo-soma-rp", soma77, requested=["kimodo"], bvh=True) == [
        "kimodo",
        "bvh",
    ]
    assert mo.resolve_formats(
        "kimodo-soma-rp", soma77, requested=["kimodo-npz", "bvh"], bvh=True
    ) == ["kimodo", "bvh"]
    assert mo.resolve_formats("kimodo-smplx-rp", smplx, requested=["kimodo"], bvh=True) == [
        "kimodo"
    ]


@requires_bvhio
def test_save_outputs_explicit_format_with_bvh_flag_writes_bvh(tmp_path, soma_features):
    features, meta = soma_features
    output = _soma_output(features, meta)
    saved = mo.save_outputs(
        [output],
        str(tmp_path / "explicit"),
        model_name="kimodo-soma-rp",
        formats=["kimodo"],
        bvh=True,
    )
    assert saved.formats == ["kimodo", "bvh"]
    assert (tmp_path / "explicit.npz").is_file()
    assert (tmp_path / "explicit.bvh").is_file()


def test_save_outputs_rejects_heterogeneous_sample_outputs(tmp_path, soma_features):
    from dataclasses import replace

    features, meta = soma_features
    output = _soma_output(features, meta)
    mismatched = dict(output.output)
    mismatched["posed_joints"] = output.output["posed_joints"].double()
    other = replace(output, output=mismatched)
    with pytest.raises(ValueError, match="posed_joints"):
        mo.save_outputs([output, other], str(tmp_path / "hetero"), model_name="kimodo-soma-rp")
    missing = dict(output.output)
    del missing["foot_contacts"]
    other_missing = replace(output, output=missing)
    with pytest.raises(ValueError, match="output keys"):
        mo.save_outputs([output, other_missing], str(tmp_path / "hetero2"), model_name="kimodo-soma-rp")
    other_fps = replace(output, fps=60.0)
    with pytest.raises(ValueError, match="fps"):
        mo.save_outputs([output, other_fps], str(tmp_path / "hetero3"), model_name="kimodo-soma-rp")


def test_process_samples_validates_following_sample_skeleton_and_fps(soma_features):
    features, meta = soma_features
    mismatched_skeleton = dict(meta)
    mismatched_skeleton["skeleton"] = "smplx22"
    mismatched_skeleton["joints"] = 22
    with pytest.raises(FeatureFormatError, match=r"sample\[1\].*skeleton"):
        mo.process_samples(
            [(features, meta), (features, mismatched_skeleton)],
            session_skeleton="soma30",
            postprocess=False,
        )
    mismatched_fps = dict(meta)
    mismatched_fps["fps"] = 60.0
    with pytest.raises(FeatureFormatError, match=r"sample\[1\].*fps"):
        mo.process_samples(
            [(features, meta), (features, mismatched_fps)],
            session_skeleton="soma30",
            postprocess=False,
        )
    mismatched_skeleton_first = dict(meta)
    mismatched_skeleton_first["skeleton"] = "g1skel34"
    mismatched_skeleton_first["joints"] = 34
    with pytest.raises(FeatureFormatError, match=r"sample\[0\].*skeleton"):
        mo.process_samples(
            [(features, mismatched_skeleton_first)],
            session_skeleton="soma30",
            postprocess=False,
        )


def test_load_stats_json_validates_dimension(tmp_path, soma_motion):
    skeleton = soma_motion["skeleton"]
    path = tmp_path / "wrong_stats.json"
    path.write_text(json.dumps({"mean": [0.0] * 5, "std": [1.0] * 5}), encoding="utf-8")
    with pytest.raises(FeatureFormatError, match="dimension"):
        sk.load_stats(path, skeleton=skeleton)


@pytest.mark.skipif(not mo.postprocess_available(), reason="motion_correction extension not installed")
def test_multi_prompt_postprocess_emits_limitation_warning(soma_features):
    features, meta = soma_features
    multi_meta = dict(meta)
    multi_meta.update(
        {
            "multi_prompt": True,
            "prompts": ["walk.", "jump."],
            "segment_frames": [60, 90],
            "num_transition_frames": 5,
        }
    )
    with pytest.warns(UserWarning, match="multi-prompt post-processing"):
        result = mo.process_sample(features, multi_meta, postprocess=True)
    assert result.postprocessed is True
