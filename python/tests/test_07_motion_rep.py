"""Smoke test 07: motion-representation encode/inverse round trips + normalization.

Covers KimodoMotionRep (main upstream rep), ArdyMotionRep, TMRMotionRep, and the
global-root <-> local-root conversion helpers.
"""
import numpy as np
import pytest
import torch

from conftest import make_synthetic_stats, max_abs_diff
from kimodo.motion_rep import ArdyMotionRep, KimodoMotionRep, TMRMotionRep
from kimodo.motion_rep.reps.base import MotionRepBase


def _feature_blocks(rep, features):
    return {name: features[..., sl] for name, sl in rep.slice_dict.items()}


def _check_roundtrip(rep, motion, atol=2e-4):
    """Encode a motion dict -> features -> inverse; compare against ground truth."""
    skeleton = motion["skeleton"]
    local = motion["local_rot_mats"]
    root = motion["root_positions"]

    features = rep(local, root, to_normalize=False)
    assert tuple(features.shape) == (local.shape[0], rep.motion_rep_dim)
    assert torch.isfinite(features).all()

    out = rep.inverse(features, is_normalized=False)
    assert isinstance(out, dict)
    for key in ("local_rot_mats", "global_rot_mats", "posed_joints", "root_positions", "foot_contacts"):
        assert key in out, key

    posed = out["posed_joints"]
    reference_posed = motion["posed_joints"]
    delta_posed = max_abs_diff(posed, reference_posed)
    delta_local = max_abs_diff(out["local_rot_mats"], local)
    delta_global = max_abs_diff(out["global_rot_mats"], motion["global_rot_mats"])
    delta_root = max_abs_diff(out["root_positions"], root)

    assert posed.shape == reference_posed.shape
    assert delta_posed < atol, delta_posed
    assert delta_local < atol, delta_local
    assert delta_global < atol, delta_global
    assert delta_root < atol, delta_root
    assert out["foot_contacts"].dtype == torch.bool
    return {
        "features": features,
        "out": out,
        "posed_delta": delta_posed,
        "local_delta": delta_local,
        "global_delta": delta_global,
    }


# --------------------------------------------------------------- KimodoMotionRep
def test_kimodo_rep_layout(sk30):
    rep = KimodoMotionRep(sk30, fps=30)
    assert rep.motion_rep_dim == 9 + 12 * 30
    assert rep.global_root_dim == 5
    assert rep.body_dim == rep.motion_rep_dim - 5
    assert rep.slice_dict["smooth_root_pos"] == slice(0, 3)
    assert rep.slice_dict["global_root_heading"] == slice(3, 5)
    assert rep.slice_dict["foot_contacts"] == slice(9 + 12 * 30 - 4, 9 + 12 * 30)
    assert rep.fps == 30


def test_kimodo_rep_roundtrip_soma(sk30, soma_demo):
    rep = KimodoMotionRep(sk30, fps=30)
    report = _check_roundtrip(rep, soma_demo)
    assert report["posed_delta"] < 2e-4
    # smooth root feature is the ADMM-smoothed root trajectory
    assert tuple(report["out"]["smooth_root_pos"].shape) == (soma_demo["root_positions"].shape[0], 3)


def test_kimodo_rep_roundtrip_g1(sk34, g1_demo):
    rep = KimodoMotionRep(sk34, fps=30)
    report = _check_roundtrip(rep, g1_demo)
    assert report["posed_delta"] < 2e-4


def test_kimodo_rep_roundtrip_somaskel77(sk77, demo_root):
    from conftest import load_demo_motion

    # somaskel77 demo motions are produced by expanding a somaskel30 clip; use one
    # and expand the derived local rotations to 77.
    motion30 = load_demo_motion("kimodo-soma-rp/01_single_text_prompt/motion.npz")
    sk30 = motion30["skeleton"]
    local77 = sk30.to_SOMASkeleton77(motion30["local_rot_mats"])
    global_rots77, posed77, _ = sk77.fk(local77, motion30["root_positions"])
    motion77 = dict(motion30)
    motion77.update(
        skeleton=sk77,
        local_rot_mats=local77,
        global_rot_mats=global_rots77,
        posed_joints=posed77,
    )
    rep = KimodoMotionRep(sk77, fps=30)
    report = _check_roundtrip(rep, motion77)
    assert report["posed_delta"] < 2e-4


def test_kimodo_rep_batched_matches_unbatched(sk30, soma_demo):
    rep = KimodoMotionRep(sk30, fps=30)
    local, root = soma_demo["local_rot_mats"], soma_demo["root_positions"]
    features = rep(local, root, to_normalize=False)
    features_batched = rep(
        local[None], root[None], to_normalize=False, lengths=torch.tensor([local.shape[0]])
    )
    assert tuple(features_batched.shape) == (1, local.shape[0], rep.motion_rep_dim)
    assert torch.allclose(features_batched[0], features, atol=1e-6)
    out = rep.inverse(features_batched, is_normalized=False)
    assert tuple(out["posed_joints"].shape) == (1, local.shape[0], sk30.nbjoints, 3)
    assert torch.allclose(out["posed_joints"][0], rep.inverse(features, is_normalized=False)["posed_joints"], atol=1e-6)


def test_kimodo_rep_normalization_roundtrip(tmp_path, sk30, soma_demo):
    stats_dir = make_synthetic_stats(tmp_path / "stats", sk30)
    rep = KimodoMotionRep(sk30, fps=30, stats_path=str(stats_dir))
    assert rep.stats.mean.shape[0] == rep.motion_rep_dim
    assert rep.global_root_stats.mean.shape[0] == 5
    assert rep.local_root_stats.mean.shape[0] == 4
    assert rep.body_stats.mean.shape[0] == rep.motion_rep_dim - 5

    local, root = soma_demo["local_rot_mats"], soma_demo["root_positions"]
    raw = rep(local, root, to_normalize=False)
    norm = rep(local, root, to_normalize=True)
    assert torch.allclose(norm, rep.normalize(raw), atol=1e-6)
    assert torch.allclose(rep.unnormalize(norm), raw, atol=1e-5)

    out_norm = rep.inverse(norm, is_normalized=True)
    out_raw = rep.inverse(raw, is_normalized=False)
    for key in ("posed_joints", "local_rot_mats", "root_positions"):
        assert torch.allclose(out_norm[key], out_raw[key], atol=1e-5), key


def test_kimodo_rep_global_local_root(sk30, soma_demo):
    rep = KimodoMotionRep(sk30, fps=30)
    features = rep(soma_demo["local_rot_mats"], soma_demo["root_positions"], to_normalize=False)
    root_features = features[:, :5]
    local_root = rep.global_root_to_local_root(root_features, normalized=False, lengths=None)
    assert tuple(local_root.shape) == (features.shape[0], 4)
    back = rep.local_root_to_global_root(local_root, normalized=False)
    assert tuple(back.shape) == tuple(root_features.shape)

    root_pos = root_features[:, :3]
    heading = root_features[:, 3:]
    angle = torch.atan2(heading[:, 1], heading[:, 0])
    back_pos = back[:, :3]
    back_angle = torch.atan2(back[:, 4], back[:, 3])
    # local root stores velocities: integration starts at zero heading / origin at frame 0
    assert torch.allclose(back_pos[:, 1], root_pos[:, 1], atol=1e-5)
    assert torch.allclose(back_pos[:, [0, 2]], root_pos[:, [0, 2]] - root_pos[0, [0, 2]], atol=5e-4)
    heading_error = back_angle - (angle - angle[0])
    assert torch.allclose(heading_error, torch.zeros_like(heading_error), atol=2e-2), float(heading_error.abs().max())
    # the residual is a constant integration offset (float32 angle wrap at +-pi can flip it)
    assert float((heading_error - heading_error.mean()).abs().max()) < 3e-3


def test_kimodo_rep_rotate_translate_canonicalize(sk30, soma_demo):
    rep = KimodoMotionRep(sk30, fps=30)
    features = rep(soma_demo["local_rot_mats"], soma_demo["root_positions"], to_normalize=False)

    angle = torch.tensor(0.3)
    rotated = rep.rotate(features, angle)
    assert torch.allclose(rep.rotate(rotated, -angle), features, atol=1e-5)
    assert tuple(rotated.shape) == tuple(features.shape)

    # unbatched feature tensors are (T, D)
    translated = rep.translate_2d(features, torch.tensor([0.5, -0.25]))
    assert torch.allclose(translated[:, 0], features[:, 0] + 0.5, atol=1e-6)
    assert torch.allclose(translated[:, 2], features[:, 2] - 0.25, atol=1e-6)

    zeroed = rep.translate_2d_to_zero(features)
    assert torch.allclose(zeroed[0, [0, 2]], torch.zeros(2), atol=1e-5)

    canonical = rep.canonicalize(features)
    assert abs(float(rep.get_first_heading_angle(canonical, normalized=False))) < 1e-5
    assert torch.allclose(canonical[0, [0, 2]], torch.zeros(2), atol=1e-5)
    # canonicalize is an invertible rig transform: rotating+translating the canonical
    # features back by the frame-0 heading / root position restores the input motion.
    heading0 = float(rep.get_first_heading_angle(features, normalized=False))
    root0 = features[0, [0, 2]].clone()
    restored = rep.rotate(rep.translate_2d(canonical, root0), torch.tensor(heading0))
    assert torch.allclose(restored, features, atol=2e-3)


def test_rep_conditioning_normalized(sk30, soma_demo, tmp_path):
    from conftest import load_demo_motion
    from kimodo.constraints import load_constraints_lst

    stats_dir = make_synthetic_stats(tmp_path / "stats", sk30)
    rep = KimodoMotionRep(sk30, fps=30, stats_path=str(stats_dir))
    constraints = load_constraints_lst(
        str(soma_demo["path"]).replace("motion.npz", "constraints.json"), sk30
    )
    observed, mask = rep.create_conditions_from_constraints(
        constraints, soma_demo["posed_joints"].shape[0], to_normalize=False, device="cpu"
    )
    observed_norm, mask_norm = rep.create_conditions_from_constraints(
        constraints, soma_demo["posed_joints"].shape[0], to_normalize=True, device="cpu"
    )
    assert torch.equal(mask, mask_norm)
    assert torch.allclose(observed_norm, rep.normalize(observed), atol=1e-5)


# ------------------------------------------------------------- other upstream reps
def test_ardy_rep_roundtrip(sk30, soma_demo):
    rep = ArdyMotionRep(sk30, fps=30)
    report = _check_roundtrip(rep, soma_demo, atol=5e-4)
    assert report["posed_delta"] < 5e-4


def test_tmr_rep_roundtrip(sk30, soma_demo):
    rep = TMRMotionRep(sk30, fps=30)
    features = rep(soma_demo["local_rot_mats"], soma_demo["root_positions"], to_normalize=False)
    out = rep.inverse(features, is_normalized=False)
    assert tuple(out["posed_joints"].shape) == tuple(soma_demo["posed_joints"].shape)
    assert out["local_rot_mats"] is None and out["global_rot_mats"] is None
    # TMR's feature space is rotation-invariant and lossy (retrieval rep, not a decoder):
    # only root trajectories are expected to round-trip; the pose is in canonical heading.
    assert torch.allclose(out["root_positions"], soma_demo["root_positions"], atol=1e-5)
    assert torch.isfinite(out["posed_joints"]).all()
    assert torch.isfinite(out["foot_contacts"]).all()


def test_rep_base_requires_layout():
    from types import SimpleNamespace

    class _Empty(MotionRepBase):
        pass

    with pytest.raises(TypeError):
        _Empty(skeleton=SimpleNamespace(nbjoints=3), fps=30)
