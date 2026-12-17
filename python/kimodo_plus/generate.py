# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`kimodo-plus-generate`: text-to-motion CLI mirroring upstream `kimodo/scripts/generate.py`.

The upstream CLI loads the PyTorch model and samples the diffusion process in
Python.  In kimodo.cpp-plus the sampler is the C++ implementation, so this CLI:

1. resolves the model/parameters exactly like upstream (same argument names,
   defaults, `--input_folder` meta handling, CFG resolution, prompt splitting,
   post-processing default rule and output naming);
2. asks the C++ backend for the unnormalized motion-representation features
   (`features.f32` + `meta.json`, see `kimodo_plus.backend`);
3. runs the vendored upstream inverse -> post-process -> SOMA-30->77 -> exports
   pipeline (`kimodo_plus.motion`).

Run `kimodo-plus-generate --help` for the parameter list.  Upstream parameters are
listed first; the "kimodo.cpp-plus bridge options" group adds backend/model-artifact
selection and a precomputed-features mode (`--features DIR`) that makes the full
pipeline runnable without GGUF weights.
"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

from kimodo.meta import load_prompts_from_meta
from kimodo.sanitize import sanitize_texts
from kimodo.tools import load_json, seed_everything

from . import backend as backend_mod
from . import models
from . import motion
from . import skeleton as skel
from .errors import (
    ArtifactDiscoveryError,
    BridgeError,
    FeatureFormatError,
    ModelResolutionError,
)

CFG_TYPES: tuple[str, ...] = ("nocfg", "regular", "separated")
DEFAULT_MODEL = models.DEFAULT_MODEL
DEFAULT_FPS: float = models.SUPPORTED_FPS
DEFAULT_ROOT_MARGIN = 0.04
DEFAULT_CONTACT_THRESHOLD = 0.5


# --------------------------------------------------------------------------------------
# CLI parser (upstream parameters + documented plus extensions)
# --------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Build the argparse parser (upstream generate.py surface + bridge options)."""
    parser = argparse.ArgumentParser(
        description="Cmd line API for generating motions with kimodo (kimodo.cpp-plus C++ backend)",
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        type=str,
        default=None,
        help="Text prompt describing the motion to generate, or several prompts separated by periods.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help="Name of the model (e.g. Kimodo-SOMA-RP-v1, etc).",
    )
    parser.add_argument(
        "--duration",
        type=str,
        default="5.0",
        help="Duration in seconds (default: 5.0). Separate by spaces in a string for different durations per prompts",
    )
    parser.add_argument(
        "--num_samples",
        "--num-samples",
        dest="num_samples",
        type=int,
        default=1,
        help="Number of samples to generate (default: 1)",
    )
    parser.add_argument(
        "--diffusion_steps",
        "--diffusion-steps",
        dest="diffusion_steps",
        type=int,
        default=100,
        help="Number of diffusion steps (default: 100)",
    )
    parser.add_argument(
        "--num_transition_frames",
        "--num-transition-frames",
        dest="num_transition_frames",
        type=int,
        default=5,
        help="Number of frames to help transitioning (default: 5)",
    )
    parser.add_argument(
        "--constraints",
        type=str,
        default=None,
        help="Saved constraint list",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="output",
        help=(
            "Output stem name: with one sample writes a single file per format (e.g. test.npz, test.csv); "
            "with multiple samples creates a folder and writes test_00.npz, test_01.npz, ... inside it. "
            "Used for NPZ, AMASS NPZ, CSV, and BVH."
        ),
    )
    parser.add_argument(
        "--save_example_dir",
        "--save-example-dir",
        dest="save_example_dir",
        action="store_true",
        help=(
            "Save demo-compatible example directories (each contains motion.npz, constraints.json, meta.json). "
            "With one sample, writes <output>_example/. With multiple samples, writes "
            "<output>_examples/<output>_example_00/, <output>_example_01/, ..."
        ),
    )
    parser.add_argument(
        "--bvh",
        action="store_true",
        help="Also export BVH (SOMA models only); uses the same stem as --output.",
    )
    parser.add_argument(
        "--bvh_standard_tpose",
        "--bvh-standard-tpose",
        dest="bvh_standard_tpose",
        action="store_true",
        help="If exporting BVH, export with the rest pose being the standard T-pose rather than the rest pose consistent with the BONES-SEED dataset.",
    )
    parser.add_argument(
        "--no-postprocess",
        dest="no_postprocess",
        action="store_true",
        help="Don't apply motion post-processing to reduce foot skating (ignored for G1)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed for reproducible results",
    )
    parser.add_argument(
        "--input_folder",
        "--input-folder",
        dest="input_folder",
        type=str,
        default=None,
        help="Folder containing meta.json and optional constraints.json. If set, generation settings are loaded from meta.json.",
    )
    parser.add_argument(
        "--cfg_type",
        "--cfg-type",
        dest="cfg_type",
        type=str,
        default=argparse.SUPPRESS,
        choices=CFG_TYPES,
        help=(
            "Classifier-free guidance mode: nocfg (no CFG), regular (single scale on cond vs uncond), "
            "or separated (custom: separate text and constraint scales). "
            "Use with --cfg_weight as required by the mode."
        ),
    )
    parser.add_argument(
        "--cfg_weight",
        "--cfg-weight",
        dest="cfg_weight",
        type=float,
        nargs="*",
        default=argparse.SUPPRESS,
        help=(
            "CFG scale(s): one float for regular, or two floats [text_weight, constraint_weight] for separated. "
            "Omit with --cfg_type nocfg. If omitted, two floats alone imply separated; one float alone implies regular."
        ),
    )

    plus = parser.add_argument_group(
        "kimodo.cpp-plus bridge options",
        "Options specific to the C++ backend / vendored Python pipeline (not part of the upstream CLI).",
    )
    plus.add_argument(
        "--binary",
        type=str,
        default=None,
        help="Path to the C++ generation executable (default: $KIMODO_PLUS_CPP, PATH or build dirs).",
    )
    plus.add_argument(
        "--command-template",
        type=str,
        default=None,
        help=(
            "Custom command template (shell-like string) with {placeholders}; see "
            "python/README_BRIDGE.md. Overrides automatic CLI-shape detection."
        ),
    )
    plus.add_argument(
        "--backend",
        type=str,
        default="auto",
        choices=("auto", "cpp", "mock", "features"),
        help="Generation backend (default: auto -> cpp unless --features is given).",
    )
    plus.add_argument(
        "--features",
        type=str,
        default=None,
        help=(
            "Replay precomputed unnormalized features from this directory/file instead of running "
            "the C++ backend (features.f32 + meta.json, or features_XX.f32/meta_XX.json)."
        ),
    )
    plus.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Explicit motion-model GGUF path (otherwise discovered locally for --model).",
    )
    plus.add_argument(
        "--text-bundle",
        type=str,
        default=None,
        help="Explicit text-encoder GGUF bundle path (otherwise discovered locally).",
    )
    plus.add_argument(
        "--embedding",
        type=str,
        default=None,
        help="Precomputed LLM2Vec text embedding file (.f32) instead of a text prompt.",
    )
    plus.add_argument(
        "--first_heading_angle",
        "--first-heading-angle",
        dest="first_heading_angle",
        type=float,
        default=0.0,
        help="Initial root heading angle in radians (upstream model parameter, default 0).",
    )
    plus.add_argument(
        "--format",
        dest="formats",
        action="append",
        default=None,
        metavar="FMT",
        help=(
            "Output format(s) to write; repeatable. Choices: kimodo, amass, bvh, g1-csv "
            "(aliases: kimodo-npz, amass-npz, soma-bvh, mujoco-qpos). Default: upstream automatic "
            "set (kimodo NPZ always; AMASS NPZ for kimodo-smplx-rp; G1 CSV for kimodo-g1-rp; "
            "BVH with --bvh for SOMA)."
        ),
    )
    plus.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Feature/output frame rate override (default: meta.json fps, else 30).",
    )
    plus.add_argument(
        "--device",
        type=str,
        default=None,
        help="Accepted for CLI symmetry; ignored (the Python bridge always runs on CPU).",
    )
    plus.add_argument(
        "--root-margin",
        dest="root_margin",
        type=float,
        default=DEFAULT_ROOT_MARGIN,
        help="Post-processing root correction margin (upstream default 0.04).",
    )
    plus.add_argument(
        "--contact-threshold",
        dest="contact_threshold",
        type=float,
        default=DEFAULT_CONTACT_THRESHOLD,
        help="Post-processing foot-contact threshold (upstream default 0.5).",
    )
    plus.add_argument(
        "--cpp-output-dir",
        dest="cpp_output_dir",
        type=str,
        default=None,
        help="Directory for the C++ backend's scratch output (features/meta); default: temp dir.",
    )
    plus.add_argument(
        "--keep-cpp-output",
        dest="keep_cpp_output",
        action="store_true",
        help="Keep the C++ backend scratch output directory (default: temporary dirs are removed).",
    )
    plus.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="C++ backend timeout in seconds (default: none/1h).",
    )
    plus.add_argument(
        "--no-sanitize",
        dest="no_sanitize",
        action="store_true",
        help="Do not sanitize prompts before sending them to the sampler (upstream model sanitizes internally).",
    )
    plus.add_argument(
        "--backend-arg",
        dest="backend_args",
        action="append",
        default=None,
        metavar="ARG",
        help=(
            "Extra argument(s) forwarded verbatim to the C++ backend command (repeatable; a value may "
            "contain spaces). Use the equals form for flags starting with '--', e.g. "
            "--backend-arg='--num-frames 8,10'. For backend flags the bridge does not drive itself "
            "(--noise-file, --headings-file, --num-frames lists, ...)."
        ),
    )
    plus.add_argument(
        "--dry-run",
        dest="dry_run",
        action="store_true",
        help="Print the resolved backend command and exit without generating.",
    )
    plus.add_argument(
        "-v",
        "--verbose",
        dest="verbose",
        action="store_true",
        help="Verbose output (backend capabilities, command line, per-sample shapes).",
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments (see :func:`build_parser`)."""
    return build_parser().parse_args(argv)


# --------------------------------------------------------------------------------------
# Upstream generate.py helpers (kept verbatim where possible for parity/audit)
# --------------------------------------------------------------------------------------


def get_texts_and_num_frames_from_prompt(prompt: str, duration: str, fps: float):
    """Upstream helper: split prompts/durations into texts and frame counts."""
    # Get the texts
    texts = [text.strip() for text in prompt.split(".")]
    texts = [text + "." for text in texts if text]

    nb_prompts = len(texts)

    # Get the durations
    if " " not in duration:
        duration_sec = float(duration)
        # same for all the prompts
        num_frames = [int(duration_sec * fps)] * nb_prompts
    else:
        durations = duration.split(" ")
        assert len(durations) == len(texts), "The number of durations should match the number of prompts"
        num_frames = [int(float(duration.strip()) * fps) for duration in durations]
        assert len(num_frames) == nb_prompts, "The number of durations should be 1 or match the number of texts"

    return texts, num_frames


def resolve_cfg_kwargs(args: argparse.Namespace, meta: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Upstream helper (generate.py:177-236): resolve cfg_type / cfg_weight.

    Precedence: explicit CLI (`--cfg_type` / `--cfg_weight`) overrides meta.json
    `cfg`; if neither applies, returns {} so the backend uses its own defaults.
    """
    ns = vars(args)
    has_type = "cfg_type" in ns
    has_wflag = "cfg_weight" in ns
    cli_type = ns.get("cfg_type")
    cli_w = ns.get("cfg_weight")

    if has_wflag:
        if cli_w is None or len(cli_w) == 0:
            raise ValueError("--cfg_weight requires one float (regular) or two floats (separated).")

    if has_type and cli_type == "nocfg":
        if has_wflag:
            raise ValueError("--cfg_weight is not used with --cfg_type nocfg.")
        return {"cfg_type": "nocfg"}

    if has_type or has_wflag:
        if has_type:
            eff_type = cli_type
            if has_wflag:
                if eff_type == "regular" and len(cli_w) != 1:
                    raise ValueError("--cfg_type regular requires exactly one --cfg_weight value.")
                if eff_type == "separated" and len(cli_w) != 2:
                    raise ValueError("--cfg_type separated requires exactly two --cfg_weight values.")
            else:
                if eff_type == "regular":
                    raise ValueError("--cfg_type regular requires --cfg_weight with one float.")
                if eff_type == "separated":
                    raise ValueError("--cfg_type separated requires --cfg_weight with two floats.")
        else:
            if len(cli_w) == 1:
                eff_type = "regular"
            elif len(cli_w) == 2:
                eff_type = "separated"
            else:
                raise ValueError("--cfg_weight expects 1 float (regular) or 2 floats (separated).")

        if eff_type == "regular":
            return {"cfg_type": "regular", "cfg_weight": float(cli_w[0])}
        return {"cfg_type": "separated", "cfg_weight": [float(cli_w[0]), float(cli_w[1])]}

    if meta and isinstance(meta.get("cfg"), dict):
        cfg = meta["cfg"]
        enabled = cfg.get("enabled", True)
        if not enabled:
            return {"cfg_type": "nocfg"}
        return {
            "cfg_type": "separated",
            "cfg_weight": [
                float(cfg.get("text_weight", 2.0)),
                float(cfg.get("constraint_weight", 2.0)),
            ],
        }

    return {}


def get_generation_inputs(args: argparse.Namespace, fps: float) -> Dict[str, Any]:
    """Upstream helper (generate.py:239-273): CLI or --input_folder generation inputs."""
    if args.input_folder is None:
        if not args.prompt:
            raise ValueError("Either provide 'prompt' or '--input_folder'.")
        texts, num_frames = get_texts_and_num_frames_from_prompt(args.prompt, args.duration, fps)
        return {
            "texts": texts,
            "num_frames": num_frames,
            "num_samples": args.num_samples,
            "diffusion_steps": args.diffusion_steps,
            "seed": args.seed,
            "constraints_path": args.constraints,
            "meta": None,
        }

    meta_path = os.path.join(args.input_folder, "meta.json")
    meta = load_json(meta_path)
    texts, durations_sec = load_prompts_from_meta(meta_path)
    num_frames = [int(float(duration) * fps) for duration in durations_sec]

    constraints_path = args.constraints
    default_constraints_path = os.path.join(args.input_folder, "constraints.json")
    if constraints_path is None and os.path.exists(default_constraints_path):
        constraints_path = default_constraints_path

    return {
        "texts": texts,
        "num_frames": num_frames,
        "num_samples": meta.get("num_samples", args.num_samples),
        "diffusion_steps": meta.get("diffusion_steps", args.diffusion_steps),
        "seed": meta.get("seed", args.seed),
        "constraints_path": constraints_path,
        "meta": meta,
    }


def resolve_postprocess(resolved_model: str | None, no_postprocess: bool = False) -> bool:
    """Upstream generate.py:326 rule: post-processing ON except for G1 models."""
    return motion.postprocess_default(resolved_model, no_postprocess=no_postprocess)


# --------------------------------------------------------------------------------------
# Model / backend / request resolution
# --------------------------------------------------------------------------------------


@dataclass
class ModelChoice:
    """Resolved model metadata for one CLI run."""

    resolved_model: str
    display_name: str
    skeleton_key: str
    fps: float = DEFAULT_FPS
    spec: models.ModelSpec | None = None
    source: str = "registry"  # registry | path | features
    model_path: str | None = None
    is_g1: bool = False
    is_smplx: bool = False


def _pseudo_model_name(skeleton_key: str) -> str:
    return models.model_name_for_skeleton(skeleton_key)


def _is_same_file_path(first: str | os.PathLike[str], second: str | os.PathLike[str]) -> bool:
    first_path = Path(first).expanduser()
    second_path = Path(second).expanduser()
    try:
        if first_path.exists() and second_path.exists():
            return os.path.samefile(first_path, second_path)
    except OSError:
        pass
    try:
        return first_path.resolve(strict=False) == second_path.resolve(strict=False)
    except OSError:
        return first_path.absolute() == second_path.absolute()


def _skeleton_choice_flags(skeleton_key: str) -> dict[str, bool]:
    canonical = skel.canonical_skeleton_key(skeleton_key)
    return {"is_g1": canonical == "g1skel34", "is_smplx": canonical == "smplx22"}


def _fixture_skeleton(backend: Any) -> str | None:
    if isinstance(backend, backend_mod.MockBackend) and backend.samples:
        try:
            return skel.skeleton_key_from_meta(backend.samples[0].meta)
        except FeatureFormatError:
            return None
    return None


def resolve_model_choice(args: argparse.Namespace, backend: Any) -> ModelChoice:
    """Resolve `--model` / `--model-path` / `--features` to model metadata."""
    model_arg = args.model
    model_path_arg = args.model_path
    fixture_key = _fixture_skeleton(backend)
    default_model_unmodified = model_arg == DEFAULT_MODEL

    if model_arg and str(model_arg).lower().endswith(".gguf"):
        if model_path_arg is not None and not _is_same_file_path(model_path_arg, model_arg):
            raise BridgeError(
                f"--model {model_arg!r} looks like a GGUF path but --model-path {model_path_arg!r} "
                "was also given and differs; pass only one of them"
            )
        skeleton_key = models.infer_skeleton_key_from_path(model_arg)
        resolved = _pseudo_model_name(skeleton_key)
        return ModelChoice(
            resolved_model=resolved,
            display_name=Path(model_arg).stem,
            skeleton_key=skeleton_key,
            source="path",
            model_path=model_arg,
            **_skeleton_choice_flags(skeleton_key),
        )

    if model_path_arg is not None:
        try:
            skeleton_key: str | None = models.infer_skeleton_key_from_path(model_path_arg)
        except ModelResolutionError:
            skeleton_key = None
        try:
            spec: models.ModelSpec | None = models.resolve_model(model_arg)
        except ModelResolutionError:
            spec = None
        # argparse defaults --model to SOMA.  When the caller did not choose a
        # model explicitly, that default must not reject a G1/SMPL-X path whose
        # skeleton is derived from the file name.  Keep the default only as the
        # last-resort inference when the file name carries no skeleton hint.
        if default_model_unmodified and skeleton_key is not None:
            spec = None
        if skeleton_key is None:
            if spec is None:
                raise ModelResolutionError(
                    f"cannot infer the skeleton from --model-path {Path(model_path_arg).name!r} "
                    "(file name must contain soma/smplx/g1); pass an explicit --model, e.g. "
                    "--model kimodo-soma-rp"
                )
            skeleton_key = spec.skeleton_key
        elif spec is not None and spec.skeleton_key != skeleton_key:
            raise BridgeError(
                f"--model {model_arg!r} implies skeleton {spec.skeleton_key} but --model-path "
                f"{model_path_arg!r} implies {skeleton_key}; pass a matching --model or omit it"
            )
        resolved = spec.short_key if spec is not None else _pseudo_model_name(skeleton_key)
        return ModelChoice(
            resolved_model=resolved,
            display_name=spec.display_name if spec is not None else Path(model_path_arg).stem,
            skeleton_key=skeleton_key,
            spec=spec,
            source="path",
            model_path=model_path_arg,
            **_skeleton_choice_flags(skeleton_key),
        )

    if fixture_key is not None:
        if default_model_unmodified:
            resolved = _pseudo_model_name(fixture_key)
            return ModelChoice(
                resolved_model=resolved,
                display_name=f"precomputed features ({resolved})",
                skeleton_key=fixture_key,
                fps=skel.fps_from_meta(backend.samples[0].meta),
                source="features",
                **_skeleton_choice_flags(fixture_key),
            )
        spec = models.resolve_model(model_arg)
        if spec.skeleton_key != fixture_key:
            raise BridgeError(
                f"--model {model_arg!r} implies skeleton {spec.skeleton_key} but the features fixture "
                f"is {fixture_key}; pass a matching --model or omit it"
            )
        return ModelChoice(
            resolved_model=spec.short_key,
            display_name=spec.display_name,
            skeleton_key=spec.skeleton_key,
            fps=skel.fps_from_meta(backend.samples[0].meta),
            spec=spec,
            source="features",
            **_skeleton_choice_flags(fixture_key),
        )

    spec = models.resolve_model(model_arg)
    return ModelChoice(
        resolved_model=spec.short_key,
        display_name=spec.display_name,
        skeleton_key=spec.skeleton_key,
        spec=spec,
        source="registry",
        **_skeleton_choice_flags(spec.skeleton_key),
    )


def _resolve_backend(args: argparse.Namespace, skeleton_key: str | None = None):
    backend_kwargs: Dict[str, Any] = {
        "binary": args.binary,
        "command_template": args.command_template,
        "features": args.features,
        "expected_skeleton": skeleton_key,
        "verbose": args.verbose,
    }
    if args.timeout is not None:
        backend_kwargs["timeout"] = args.timeout
    return backend_mod.create_backend(args.backend, **backend_kwargs)


def _resolve_artifacts(
    args: argparse.Namespace,
    choice: ModelChoice,
    *,
    dry_run: bool,
) -> tuple[str | None, str | None]:
    """Resolve (motion GGUF, text bundle) for the C++ backend."""
    search_dirs = None
    explicit_model_path = args.model_path or choice.model_path
    if explicit_model_path:
        # Explicit path: still validate existence unless dry-run.
        if not dry_run and not Path(explicit_model_path).expanduser().is_file():
            raise ArtifactDiscoveryError(f"--model-path does not exist: {explicit_model_path}")
        motion_path = explicit_model_path
    else:
        motion_path = None

    text_path = args.text_bundle
    if text_path is not None and not dry_run and not Path(text_path).expanduser().is_file():
        raise ArtifactDiscoveryError(f"--text-bundle does not exist: {text_path}")

    if dry_run:
        if motion_path is None:
            found = models.discover_motion_gguf(choice.resolved_model, search_dirs=search_dirs)
            motion_path = str(found) if found is not None else "<motion.gguf>"
        if text_path is None:
            found_text = models.discover_text_bundle(search_dirs=search_dirs)
            text_path = str(found_text) if found_text is not None else "<text-bundle.gguf>"
        return motion_path, text_path

    resolved_motion, resolved_text = models.resolve_artifacts(
        choice.resolved_model,
        model_path=explicit_model_path,
        text_bundle=args.text_bundle,
        search_dirs=search_dirs,
        require_motion=True,
    )
    return (
        str(resolved_motion) if resolved_motion is not None else None,
        str(resolved_text) if resolved_text is not None else None,
    )


def build_generation_request(
    args: argparse.Namespace,
    choice: ModelChoice,
    inputs: Mapping[str, Any],
    cfg_kwargs: Mapping[str, Any],
    *,
    fps: float,
    model_path: str | None = None,
    text_bundle: str | None = None,
    session_skeleton: Any = None,
) -> backend_mod.GenerationRequest:
    """Assemble a `GenerationRequest` from the CLI options (prompts sanitized like upstream)."""
    texts = list(inputs["texts"])
    num_frames = [int(value) for value in inputs["num_frames"]]
    if not texts:
        if args.embedding is None:
            raise ValueError("Either provide 'prompt' or '--input_folder'.")
        texts = [""]
        num_frames = num_frames or [int(float(args.duration) * fps)]

    uses_embedding = args.embedding is not None
    if not uses_embedding and not args.no_sanitize:
        # Upstream Kimodo.__call__ sanitizes prompts (kimodo_model.py:492) before encoding.
        texts = sanitize_texts(texts)

    # Keep the requested sample count in multi-prompt runs: upstream passes
    # num_samples to _multiprompt, where it is the independent batch size (one
    # stitched sequence per sample).  Only the single-prompt branch overwrites it
    # with len(prompts); the old "upstream overrides it" note referenced that
    # branch and silently disabled --num_samples for every multi-prompt call.
    num_samples = int(inputs["num_samples"] or 1)

    segments = tuple((text, frames) for text, frames in zip(texts, num_frames))
    request = backend_mod.GenerationRequest(
        segments=segments,
        steps=int(inputs["diffusion_steps"]),
        seed=inputs["seed"],
        model=choice.resolved_model,
        model_path=model_path,
        text_bundle=text_bundle,
        embedding=args.embedding,
        constraints_path=inputs["constraints_path"],
        cfg_type=cfg_kwargs.get("cfg_type"),
        cfg_weights=tuple(cfg_kwargs["cfg_weight"]) if isinstance(cfg_kwargs.get("cfg_weight"), list) else (
            (float(cfg_kwargs["cfg_weight"]),) if cfg_kwargs.get("cfg_weight") is not None else None
        ),
        first_heading_angle=float(args.first_heading_angle),
        num_samples=num_samples,
        num_transition_frames=int(args.num_transition_frames),
        output_dir=args.cpp_output_dir,
        expected_skeleton=choice.skeleton_key,
        expected_joints=skel.skeleton_nbjoints(choice.skeleton_key),
        fps=fps,
        timeout=args.timeout,
        keep_output=bool(args.keep_cpp_output),
        extra_args=tuple(token for arg in (args.backend_args or ()) for token in shlex.split(arg)),
    )
    return request


def _build_example_meta(
    inputs: Mapping[str, Any],
    cfg_kwargs: Mapping[str, Any],
    fps: float,
) -> Dict[str, Any]:
    """Upstream `--save_example_dir` meta.json payload (generate.py:455-480)."""
    texts = list(inputs["texts"])
    num_frames = [int(value) for value in inputs["num_frames"]]
    durations_sec = [num_frame / fps for num_frame in num_frames]
    if len(texts) == 1:
        meta_info: dict = {"text": texts[0], "duration": durations_sec[0]}
    else:
        meta_info = {"texts": texts, "durations": durations_sec}
    meta_info["num_samples"] = inputs["num_samples"]
    if inputs["seed"] is not None:
        meta_info["seed"] = inputs["seed"]
    meta_info["diffusion_steps"] = inputs["diffusion_steps"]
    if cfg_kwargs:
        cfg_type = cfg_kwargs.get("cfg_type", "nocfg")
        cfg_weight = cfg_kwargs.get("cfg_weight")
        if cfg_type == "nocfg":
            meta_info["cfg"] = {"enabled": False}
        elif cfg_type == "separated" and isinstance(cfg_weight, list) and len(cfg_weight) == 2:
            meta_info["cfg"] = {
                "enabled": True,
                "text_weight": cfg_weight[0],
                "constraint_weight": cfg_weight[1],
            }
        elif cfg_type == "regular" and cfg_weight is not None:
            meta_info["cfg"] = {
                "enabled": True,
                "text_weight": float(cfg_weight),
                "constraint_weight": float(cfg_weight),
            }
    return meta_info


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------


def _print_saved(result: motion.SaveResult) -> None:
    for path in result.kimodo_npz:
        print(f"Saving the npz output to {path}")
    for path in result.amass_npz:
        print(f"Saving the amass output to {path}")
    for path in result.g1_csv:
        print(f"Saving the csv output to {path}")
    for path in result.bvh:
        print(f"Saving the BVH output to {path}")
    for directory in result.example_dirs:
        print(f"Saved demo example to {directory}")


def _run(args: argparse.Namespace) -> int:
    verbose = bool(args.verbose)
    print("Using device: cpu (kimodo.cpp-plus Python bridge; C++ backend performs sampling)")
    if args.device not in (None, "cpu"):
        print(f"Note: --device {args.device!r} is ignored (the bridge always runs on CPU).")

    # 1. backend (also loads --features fixtures, which may dictate the skeleton) -------
    backend = _resolve_backend(args)
    if isinstance(backend, backend_mod.CppBackend):
        # Fail fast (and with a discovery error rather than a model-artifact error) when
        # the C++ executable is missing; capabilities are cached for the later steps.
        backend.capabilities()
    choice = resolve_model_choice(args, backend)
    explicit_fps = float(args.fps) if args.fps is not None else None
    # Planning fps converts --duration seconds to frames; processing fps stays
    # per-sample meta.json unless --fps explicitly overrides it (L-069).
    fps = explicit_fps if explicit_fps is not None else float(choice.fps or DEFAULT_FPS)
    dry_run = bool(args.dry_run)
    session_skeleton = skel.build_skeleton_for(choice.skeleton_key)

    # 2. generation inputs (upstream semantics) ----------------------------------------
    if args.embedding is not None and args.input_folder is None and not args.prompt:
        # Plus extension: an embedding can replace the text prompt entirely.
        if " " in str(args.duration):
            raise ValueError("--embedding without a prompt needs a single --duration value")
        inputs = {
            "texts": [""],
            "num_frames": [int(float(args.duration) * fps)],
            "num_samples": args.num_samples,
            "diffusion_steps": args.diffusion_steps,
            "seed": args.seed,
            "constraints_path": args.constraints,
            "meta": None,
        }
    else:
        inputs = get_generation_inputs(args, fps)
    texts = list(inputs["texts"])
    if args.embedding is not None and not texts:
        texts = [""]
        inputs = dict(inputs)
        inputs["texts"] = texts
        inputs["num_frames"] = [int(float(args.duration) * fps)]

    # 3. model / prompts summary -------------------------------------------------------
    if isinstance(backend, backend_mod.MockBackend):
        print(f"Loaded precomputed features from {backend.fixture_dir or '<memory>'} ({choice.resolved_model})")
    else:
        print(f"Loaded model: {choice.display_name} ({choice.resolved_model})")
    print("Will generate motions with the following prompts")
    for text, num_frame in zip(texts, inputs["num_frames"]):
        print(f"    '{text}' with {num_frame} frames")

    # 4. constraints (validated against the session skeleton, like the model path) ------
    constraints_path = inputs["constraints_path"]
    constraint_lst: list[Any] = []
    if constraints_path:
        constraint_lst = motion.load_constraints(constraints_path, session_skeleton)
        print(f"Using {len(constraint_lst)} set of constraints")
        for constraint in constraint_lst:
            print(f"    {constraint}")

    # 5. seed / CFG / post-processing ---------------------------------------------------
    if inputs["seed"] is not None:
        seed_everything(int(inputs["seed"]))
    cfg_kwargs = resolve_cfg_kwargs(args, inputs.get("meta"))
    if cfg_kwargs:
        ct = cfg_kwargs.get("cfg_type")
        cw = cfg_kwargs.get("cfg_weight")
        if cw is not None:
            print(f"Using CFG: cfg_type={ct!r}, cfg_weight={cw!r}")
        else:
            print(f"Using CFG: cfg_type={ct!r}")
    use_postprocess = resolve_postprocess(choice.resolved_model, args.no_postprocess)
    if use_postprocess and not dry_run and not motion.postprocess_available():
        raise BridgeError(
            "motion post-processing is enabled by default for this model but the optional "
            "'motion_correction' extension is not importable. Install it with "
            "'pip install -e python/MotionCorrection', or pass --no-postprocess."
        )
    print(f"Post-processing: {'enabled' if use_postprocess else 'disabled'}")
    if verbose:
        print(f"Feature frame rate: {fps:g} fps; skeleton: {choice.skeleton_key} ({session_skeleton.nbjoints} joints)")

    # 6. resolve model artifacts / build the request ------------------------------------
    model_path: str | None = None
    text_bundle: str | None = None
    if not isinstance(backend, backend_mod.MockBackend):
        model_path, text_bundle = _resolve_artifacts(args, choice, dry_run=dry_run)
        if verbose or dry_run:
            print(f"Motion model: {model_path}")
            print(f"Text bundle:  {text_bundle}")
    request = build_generation_request(
        args,
        choice,
        inputs,
        cfg_kwargs,
        fps=fps,
        model_path=model_path,
        text_bundle=text_bundle,
        session_skeleton=session_skeleton,
    )
    request.validate()

    if dry_run:
        plan = backend.plan(request)
        print("Dry run; backend command:")
        print(plan.shell())
        for note in plan.notes:
            print(f"Note: {note}")
        # A dry run must not modify the file system.  Remove only scratch
        # directories this process created; a user-supplied --features fixture
        # (MockBackend) or an explicit output directory is never ours to delete.
        if (
            plan.has_created_features_directory
            and plan.features_dir is not None
            and not request.keep_output
        ):
            shutil.rmtree(plan.features_dir, ignore_errors=True)
        return 0

    # 7. generate features --------------------------------------------------------------
    if verbose:
        try:
            caps = backend.capabilities()
            print(f"Backend: {caps.describe()}")
        except BridgeError:
            pass
    print(f"Generating with {len(request.segments)} prompt segment(s), {request.num_samples} sample(s), "
          f"{int(request.steps)} diffusion steps...")
    result = backend.generate(request)
    if (
        args.keep_cpp_output
        and isinstance(backend, backend_mod.CppBackend)
        and result.features_dir is not None
    ):
        print(f"Kept C++ backend output in {result.features_dir}")
    if verbose or result.stdout.strip():
        if verbose and result.stdout.strip():
            print(result.stdout.strip()[-4000:])
    if result.elapsed_seconds:
        print(f"C++ backend finished in {result.elapsed_seconds:.2f}s")
    if result.effective_seed is not None and request.seed is None:
        print(f"Backend seed: {result.effective_seed}")
    if not result.samples:
        raise BridgeError("the C++ backend produced no motion samples")

    # 8. features -> motion (vendored upstream pipeline) --------------------------------
    outputs = motion.process_samples(
        result.samples,
        session_skeleton=session_skeleton,
        constraint_lst=constraint_lst,
        postprocess=use_postprocess,
        contact_threshold=float(args.contact_threshold),
        root_margin=float(args.root_margin),
        fps=explicit_fps,
    )
    if verbose:
        for index, item in enumerate(outputs):
            print(
                f"  sample {index:02d}: features {tuple(item.features.shape)} -> "
                f"motion {item.num_frames} frames x {item.num_joints} joints "
                f"(postprocessed={item.postprocessed})"
            )

    # 9. save outputs (upstream naming/format rules) -----------------------------------
    bvh_flag = bool(args.bvh)
    if bvh_flag and not motion.is_soma_skeleton(outputs[0].skeleton):
        print("BVH export is only supported for SOMA skeletons. Skipping --bvh.")
        bvh_flag = False
    example_meta = _build_example_meta(inputs, cfg_kwargs, fps)
    save_result = motion.save_outputs(
        outputs,
        args.output,
        model_name=choice.resolved_model,
        formats=args.formats,
        bvh=bvh_flag,
        bvh_standard_tpose=bool(args.bvh_standard_tpose),
        save_example_dir=bool(args.save_example_dir),
        constraints_path=constraints_path,
        example_meta=example_meta,
        verbose=verbose,
    )
    _print_saved(save_result)
    print(f"Done: wrote {len(save_result.all_paths())} path(s) ({', '.join(save_result.formats)}).")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point; returns the process exit code."""
    args = parse_args(argv)
    try:
        return _run(args)
    except (BridgeError, ValueError, FileNotFoundError, OSError) as error:
        if getattr(args, "verbose", False):
            raise
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
