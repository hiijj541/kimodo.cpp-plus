"""Print numeric evidence for docs/SMOKE_TEST.md (not a pytest test file).

Usage:
    cd repo && python python/tests/evidence.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

from conftest import load_demo_motion, make_synthetic_stats, max_abs_diff
from kimodo.exports import (
    AMASSConverter,
    MujocoQposConverter,
    bvh_to_kimodo_motion,
    complete_motion_dict,
    load_g1_csv,
    load_motion_file,
    save_kimodo_npz,
    save_motion_bvh,
)
from kimodo.geometry import axis_angle_to_matrix
from kimodo.assets import DEMO_EXAMPLES_ROOT
from kimodo.constraints import load_constraints_lst, save_constraints_lst
from kimodo.motion_rep import KimodoMotionRep
from kimodo.optional_deps import motion_correction_available
from kimodo.postprocess import post_process_motion
from kimodo.skeleton import build_skeleton


def line(*args):
    print(*args)


def main(tmpdir):
    line("=" * 78)
    line("Vendored kimodo smoke-test evidence")
    line("=" * 78)

    motion = load_demo_motion("kimodo-soma-rp/04_ee_constraint/motion.npz")
    skeleton = motion["skeleton"]
    local, root = motion["local_rot_mats"], motion["root_positions"]

    line("")
    line("[1] Skeleton <-> local rotations (demo data)")
    line("    FK(local, root) vs demo posed_joints  max|d| =", max_abs_diff(skeleton.fk(local, root)[1], motion["posed_joints"]))
    derived_local = skeleton.global_rots_to_local_rots(motion["global_rot_mats"])
    line("    global_rots_to_local_rots(local) max|d| =", max_abs_diff(derived_local, local))
    line("    FK(derived local) vs demo posed_joints max|d| =", max_abs_diff(skeleton.fk(derived_local, root)[1], motion["posed_joints"]))

    line("")
    line("[2] KimodoMotionRep encode -> inverse round trip")
    rep = KimodoMotionRep(skeleton, fps=30)
    features = rep(local, root, to_normalize=False)
    out = rep.inverse(features, is_normalized=False)
    line("    features", tuple(features.shape))
    line("    posed_joints max|d|      =", max_abs_diff(out["posed_joints"], motion["posed_joints"]))
    line("    local_rot_mats max|d|    =", max_abs_diff(out["local_rot_mats"], local))
    line("    global_rot_mats max|d|   =", max_abs_diff(out["global_rot_mats"], motion["global_rot_mats"]))
    stats_dir = make_synthetic_stats(Path(tmpdir) / "stats", skeleton)
    rep_norm = KimodoMotionRep(skeleton, fps=30, stats_path=str(stats_dir))
    norm = rep_norm(local, root, to_normalize=True)
    line("    normalize/unnormalize    =", float((rep_norm.unnormalize(norm) - features).abs().max()))
    line("    inverse(normalized) vs raw =", max_abs_diff(
        rep_norm.inverse(norm, is_normalized=True)["posed_joints"], out["posed_joints"]
    ))

    line("")
    line("[3] SOMA 30 -> 77 expansion")
    out77 = skeleton.output_to_SOMASkeleton77(out)
    line("    local_rot_mats", tuple(out77["local_rot_mats"].shape), " posed_joints", tuple(out77["posed_joints"].shape),
         " foot_contacts", tuple(out77["foot_contacts"].shape))

    line("")
    line("[4] Constraints save/load round trip (SOMA EE demo constraints)")
    constraints = load_constraints_lst(str(Path(motion["path"]).with_name("constraints.json")), skeleton)
    path = Path(tmpdir) / "constraints.json"
    save_constraints_lst(str(path), constraints)
    reloaded = load_constraints_lst(str(path), skeleton)
    deltas = [
        max_abs_diff(a.global_joints_positions, b.global_joints_positions)
        for a, b in zip(constraints, reloaded)
    ]
    line("    n_constraints", len(constraints), " max position round-trip |d| =", max(deltas))
    observed, mask = rep.create_conditions_from_constraints(constraints, local.shape[0], to_normalize=False, device="cpu")
    line("    observed", tuple(observed.shape), " mask cells", int(mask.sum()),
         " constrained frames", sorted(set(torch.where(mask.any(-1))[0].tolist())))

    line("")
    line("[5] Exports")
    kp = Path(tmpdir) / "kimodo.npz"
    npz_payload = complete_motion_dict(local, root, skeleton, 30.0)
    _, _, posed_joints_norootpos = skeleton.fk(local, root)
    npz_payload["posed_joints_norootpos"] = posed_joints_norootpos
    assert len(npz_payload) == 8, sorted(npz_payload)
    save_kimodo_npz(str(kp), npz_payload)
    loaded, num_joints = load_motion_file(str(kp))
    assert "posed_joints_norootpos" in loaded and len(loaded) == 8, sorted(loaded)
    line("    Kimodo NPZ reload: J =", num_joints, " keys =", len(loaded), " local max|d| =", max_abs_diff(loaded["local_rot_mats"], local))
    try:
        bp = Path(tmpdir) / "motion.bvh"
        save_motion_bvh(str(bp), local, root, skeleton=skeleton, fps=30.0, standard_tpose=True)
        bvh_motion, bvh_fps = bvh_to_kimodo_motion(str(bp), skeleton=build_skeleton(77), standard_tpose=True)
        line("    SOMA BVH: fps =", bvh_fps, " joints =", bvh_motion["local_rot_mats"].shape[1],
             " local max|d| =", max_abs_diff(bvh_motion["local_rot_mats"], skeleton.to_SOMASkeleton77(local)),
             " root max|d| =", max_abs_diff(bvh_motion["root_positions"], root))
    except Exception as exc:  # noqa: BLE001
        line("    SOMA BVH: skipped (", type(exc).__name__, exc, ")")

    sk22 = build_skeleton(22)
    g = torch.Generator().manual_seed(1)
    local22 = axis_angle_to_matrix(torch.randn(40, 22, 3, generator=g) * 0.4)
    root22 = torch.cumsum(torch.randn(40, 3, generator=g) * 0.02, dim=0)
    ap = Path(tmpdir) / "amass.npz"
    AMASSConverter(fps=30, skeleton=sk22).convert_save_npz({"local_rot_mats": local22, "root_positions": root22}, str(ap))
    amass_motion, _ = load_motion_file(str(ap))
    line("    AMASS NPZ: local max|d| =", max_abs_diff(amass_motion["local_rot_mats"], local22),
         " root max|d| =", max_abs_diff(amass_motion["root_positions"], root22))

    g1_motion = load_demo_motion("kimodo-g1-rp/04_ee_constraint/motion.npz")
    sk34 = g1_motion["skeleton"]
    converter = MujocoQposConverter(sk34)
    qpos = converter.dict_to_qpos(
        {"local_rot_mats": g1_motion["local_rot_mats"], "root_positions": g1_motion["root_positions"]}, numpy=True
    )
    csv_path = Path(tmpdir) / "g1.csv"
    converter.save_csv(qpos, str(csv_path))
    csv_motion = {k: v.float() for k, v in load_g1_csv(str(csv_path)).items() if isinstance(v, torch.Tensor)}
    qpos2 = converter.dict_to_qpos(
        {"local_rot_mats": csv_motion["local_rot_mats"], "root_positions": csv_motion["root_positions"]}, numpy=True
    )
    line("    G1 CSV/qpos: shape", qpos.shape, " re-encode max|d| =", float(np.abs(qpos - qpos2).max()),
         " root max|d| =", float(np.abs(qpos[:, :3] - qpos2[:, :3]).max()))

    line("")
    line("[6] Post-processing (MotionCorrection extension)")
    line("    motion_correction available:", motion_correction_available())
    if motion_correction_available():
        demo_root = Path(DEMO_EXAMPLES_ROOT)
        for rel in ("kimodo-soma-rp/04_ee_constraint", "kimodo-g1-rp/04_ee_constraint"):
            m = load_demo_motion(rel + "/motion.npz")
            sk = m["skeleton"]
            clst = load_constraints_lst(str(demo_root / rel / "constraints.json"), sk)
            before = complete_motion_dict(m["local_rot_mats"], m["root_positions"], sk, 30.0)
            result = post_process_motion(
                m["local_rot_mats"][None], m["root_positions"][None], m["foot_contacts"].float()[None], sk, clst
            )
            errors = []
            for c in clst:
                if not hasattr(c, "pos_indices"):
                    continue
                frames = c.frame_indices
                target = c.global_joints_positions[:, c.pos_indices]
                b = float((before["posed_joints"][frames][:, c.pos_indices] - target).norm(dim=-1).mean())
                a = float((result["posed_joints"][0][frames][:, c.pos_indices] - target).norm(dim=-1).mean())
                errors.append((c.name, b, a))
            line("   ", rel, " -> local max|d| =", max_abs_diff(result["local_rot_mats"][0], m["local_rot_mats"]))
            for name, b, a in errors:
                line("       ", name, "mean joint-position error before/after:", round(b, 5), "->", round(a, 5))
    else:
        line("    degradation path: post_process_motion raises RuntimeError (upstream behaviour)")
    line("")
    line("done.")


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        main(tmpdir)
