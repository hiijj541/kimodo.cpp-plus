# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model registry and local GGUF artifact discovery for the plus bridge.

Upstream resolves model names through :mod:`kimodo.model.registry` (not vendored:
it pulls in the torch/LLM model stack).  This module reproduces only the *name
resolution* part that the bridge needs -- the canonical repo-id list, the derived
short keys (e.g. `kimodo-soma-rp`), and the skeleton implied by the model family
(SOMA -> `somaskel30`, SMPL-X -> `smplx22`, G1 -> `g1skel34`) -- plus a small,
explicitly best-effort GGUF file finder used when `--model` is given without
`--model-path`.  Nothing here re-implements upstream motion math.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Sequence

from .errors import ArtifactDiscoveryError, ModelResolutionError

# Canonical repo IDs (verbatim from upstream kimodo/model/registry.py; Apache-2.0).
KIMODO_REPO_IDS = [
    "nvidia/Kimodo-SOMA-RP-v1",
    "nvidia/Kimodo-SOMA-RP-v1.1",
    "nvidia/Kimodo-SOMA-RP-v1.2",
    "nvidia/Kimodo-SOMA-RP-ArdyRep-v1.2",
    "nvidia/Kimodo-SMPLX-RP-v1",
    "nvidia/Kimodo-G1-RP-v1",
    "nvidia/Kimodo-SOMA-SEED-v1",
    "nvidia/Kimodo-SOMA-SEED-v1.1",
    "nvidia/Kimodo-G1-SEED-v1",
]

DEFAULT_MODEL = "kimodo-soma-rp"
SUPPORTED_FPS = 30.0

_REPO_NAME_PATTERN = re.compile(r"^(Kimodo|TMR)-([A-Za-z0-9]+)-(RP|SEED)(?:-([A-Za-z][A-Za-z0-9]*))?-v(\d+(?:\.\d+)*)$")

# Family/skeleton token -> session skeleton key understood by kimodo_plus.skeleton.
_SKELETON_BY_FAMILY = {
    "SOMA": "soma30",
    "SMPLX": "smplx22",
    "G1": "g1skel34",
}


@dataclass(frozen=True)
class ModelSpec:
    """Metadata for one Kimodo model, derived from its upstream repo ID."""

    repo_id: str
    short_key: str
    family: str
    skeleton: str
    dataset: str
    version: str
    display_name: str

    @property
    def skeleton_key(self) -> str:
        """Session skeleton key for this model (`soma30`, `smplx22`, `g1skel34`)."""
        try:
            return _SKELETON_BY_FAMILY[self.skeleton]
        except KeyError:  # pragma: no cover - registry only contains known families
            raise ModelResolutionError(
                f"Model {self.repo_id!r} has unknown skeleton family {self.skeleton!r}"
            ) from None

    @property
    def is_g1(self) -> bool:
        return self.skeleton_key == "g1skel34"

    @property
    def is_smplx(self) -> bool:
        return self.skeleton_key == "smplx22"

    @property
    def is_soma(self) -> bool:
        return self.skeleton_key in ("soma30", "soma77")

    @property
    def fps(self) -> float:
        return SUPPORTED_FPS


def _parse_repo_id(repo_id: str) -> ModelSpec | None:
    name = repo_id.split("/", 1)[1] if "/" in repo_id else repo_id
    match = _REPO_NAME_PATTERN.match(name)
    if match is None:
        return None
    family, skeleton, dataset, variant, ver = match.groups()
    short_key = f"{family.lower()}-{skeleton.lower()}-{dataset.lower()}"
    version = f"v{ver}"
    if variant:
        short_key = f"{short_key}-{variant.lower()}"
        version = f"{variant}-{ver}"
    return ModelSpec(
        repo_id=repo_id,
        short_key=short_key,
        family=family,
        skeleton=skeleton,
        dataset=dataset,
        version=version,
        display_name=name,
    )


def _version_tuple(version: str) -> tuple[int, ...]:
    match = re.search(r"v(\d+(?:\.\d+)*)$", version)
    if match is None:
        return (0,)
    return tuple(int(part) for part in match.group(1).split("."))


def _build_registry() -> tuple[list[ModelSpec], dict[str, ModelSpec], dict[str, str]]:
    infos: list[ModelSpec] = []
    for repo_id in KIMODO_REPO_IDS:
        info = _parse_repo_id(repo_id)
        if info is None:  # pragma: no cover - guarded by the literal list above
            raise ValueError(f"Registry repo ID does not match expected pattern: {repo_id}")
        infos.append(info)

    infos_by_base: dict[str, list[ModelSpec]] = {}
    for info in infos:
        infos_by_base.setdefault(info.short_key, []).append(info)

    final_infos: list[ModelSpec] = []
    for info in infos:
        base_key = info.short_key
        group = infos_by_base[base_key]
        if len(group) > 1:
            final_infos.append(replace(info, short_key=f"{base_key}-{info.version}"))
        else:
            final_infos.append(info)

    specs = {info.short_key: info for info in final_infos}
    aliases: dict[str, str] = {key: key for key in specs}
    for base_key, group in infos_by_base.items():
        if len(group) > 1:
            latest = max(group, key=lambda info: _version_tuple(info.version))
            aliases[base_key] = f"{base_key}-{latest.version}"
    return final_infos, specs, aliases


MODEL_INFOS, MODEL_SPECS, MODEL_ALIASES = _build_registry()
AVAILABLE_MODELS: list[str] = sorted(MODEL_SPECS)
MODEL_NAMES = [info.display_name for info in MODEL_INFOS]


def resolve_model(name: str | None) -> ModelSpec:
    """Resolve a model name (short key / alias / display name / repo id / unique substring).

    Mirrors upstream *name resolution* for the Kimodo family.  Raises
    :class:`ModelResolutionError` when the name is unknown or ambiguous.
    """
    if name is None or not str(name).strip():
        name = DEFAULT_MODEL
    key = str(name).strip().lower()
    if key in MODEL_SPECS:
        return MODEL_SPECS[key]
    if key in MODEL_ALIASES:
        return MODEL_SPECS[MODEL_ALIASES[key]]
    if key.startswith("kimodo-") and key in MODEL_ALIASES:
        return MODEL_SPECS[MODEL_ALIASES[key]]
    for info in MODEL_INFOS:
        if key in (info.display_name.lower(), info.repo_id.lower()):
            return info

    candidates = [info for info in MODEL_INFOS if key in info.short_key or key in info.display_name.lower()]
    if len(candidates) == 1:
        return candidates[0]
    if candidates:
        # Deterministic preference: RP dataset first, then newest version.
        candidates.sort(key=lambda info: (info.dataset == "RP", _version_tuple(info.version)), reverse=True)
        return candidates[0]
    raise ModelResolutionError(
        f"Unknown model name {name!r}. Available models: {', '.join(AVAILABLE_MODELS)} "
        f"(versionless aliases such as {', '.join(sorted(set(MODEL_ALIASES) - set(MODEL_SPECS))) } also work)."
    )


_MODEL_BY_SKELETON = {
    "soma30": "kimodo-soma-rp",
    "soma77": "kimodo-soma-rp",
    "smplx22": "kimodo-smplx-rp",
    "g1skel34": "kimodo-g1-rp",
}


def model_name_for_skeleton(skeleton_key: str | int) -> str:
    """Registry-style model short key implied by a skeleton (output-format/postprocess rules)."""
    from .skeleton import canonical_skeleton_key

    return _MODEL_BY_SKELETON[canonical_skeleton_key(skeleton_key)]


def skeleton_key_for_model(name: str | None) -> str:
    """Session skeleton key inferred from a model name (registry) or filename (GGUF path)."""
    if name and str(name).lower().endswith(".gguf"):
        return infer_skeleton_key_from_path(name)
    return resolve_model(name).skeleton_key


def is_g1_model(name: str | None) -> bool:
    """True when the resolved model name contains `g1` (upstream postprocess CLI rule)."""
    if name is None:
        return False
    try:
        resolved = resolve_model(name)
    except ModelResolutionError:
        return "g1" in str(name).lower()
    return "g1" in resolved.short_key


def is_smplx_model(name: str | None) -> bool:
    try:
        return resolve_model(name).is_smplx
    except ModelResolutionError:
        return "smplx" in str(name or "").lower()


def infer_skeleton_key_from_path(path: str | os.PathLike[str]) -> str:
    """Infer the session skeleton from a GGUF/file name (soma/smplx/g1 token)."""
    name = Path(path).name.lower()
    if "g1" in name:
        return "g1skel34"
    if "smplx" in name:
        return "smplx22"
    if "soma" in name:
        return "soma30"
    raise ModelResolutionError(
        f"Cannot infer the skeleton from file name {Path(path).name!r}; "
        "pass an explicit --model (e.g. kimodo-soma-rp) or use a file name containing soma/smplx/g1."
    )


# --------------------------------------------------------------------------------------
# Local GGUF artifact discovery (best-effort; used when --model-path is not given)
# --------------------------------------------------------------------------------------

_TEXT_TOKENS = ("llama", "llm", "text", "tokenizer", "embedding")
_MOTION_TOKENS = ("soma", "g1", "smplx", "motion", "kimodo")
_F32_TOKENS = ("f32", "fp32", "float32")
_QUANT_TOKENS = ("q8_0", "q4_k_m", "q8", "q4", "f16", "bf16")
_SKELETON_TOKENS = {"soma30": "soma", "soma77": "soma", "smplx22": "smplx", "g1skel34": "g1"}


def _repo_root() -> Path:
    # <repo>/python/kimodo_plus/models.py -> <repo>
    return Path(__file__).resolve().parents[2]


def default_model_dirs() -> list[Path]:
    """Directories searched for local GGUF files (env-configurable, order matters)."""
    dirs: list[Path] = []

    def add(path: Path) -> None:
        try:
            resolved = path.expanduser().resolve()
        except OSError:  # pragma: no cover - unreadable path
            return
        if resolved not in dirs:
            dirs.append(resolved)

    for var in ("KIMODO_PLUS_MODEL_DIRS", "KIMODO_MODEL_DIRS"):
        raw = os.environ.get(var)
        if raw:
            for part in raw.split(os.pathsep):
                if part.strip():
                    add(Path(part.strip()))
    for var in ("KIMODO_GGUF_DIR", "KIMODO_MODELS_DIR"):
        raw = os.environ.get(var)
        if raw:
            add(Path(raw))
    raw = os.environ.get("KIMODO_DATA_DIR")
    if raw:
        add(Path(raw))
        add(Path(raw) / "models")

    repo = _repo_root()
    for candidate in (repo / "models", repo, Path.cwd() / "models", Path.cwd()):
        add(candidate)
    return [path for path in dirs if path.is_dir()]


def _iter_gguf_files(dirs: Iterable[Path]) -> list[Path]:
    seen: set[Path] = set()
    files: list[Path] = []
    for directory in dirs:
        if not directory.is_dir():
            continue
        try:
            candidates = sorted(directory.rglob("*.gguf"))
        except OSError:  # pragma: no cover - permission problems
            continue
        for path in candidates:
            try:
                resolved = path.resolve()
            except OSError:  # pragma: no cover
                continue
            if resolved not in seen and path.is_file():
                seen.add(resolved)
                files.append(path)
    return files


def _looks_like_text_bundle(name: str) -> bool:
    return any(token in name for token in _TEXT_TOKENS)


def _version_from_name(name: str) -> tuple[int, ...]:
    match = re.search(r"v(\d+(?:\.\d+)*)", name)
    if match is None:
        return (0,)
    return tuple(int(part) for part in match.group(1).split("."))


def _motion_score(path: Path, skeleton_key: str | None) -> tuple:
    name = path.name.lower()
    skeleton_token = _SKELETON_TOKENS.get(skeleton_key or "", None)
    skeleton_match = 0 if skeleton_token is None else int(skeleton_token in name)
    f32 = int(any(token in name for token in _F32_TOKENS))
    quant = -int(any(token in name for token in _QUANT_TOKENS))
    return (skeleton_match, f32, quant, _version_from_name(name), -len(name))


def discover_motion_gguf(
    model: str | None = None,
    *,
    search_dirs: Sequence[str | os.PathLike[str]] | None = None,
    skeleton_key: str | None = None,
) -> Path | None:
    """Find the motion model GGUF matching a model name/skeleton. Returns None if not found."""
    if skeleton_key is None and model is not None:
        try:
            skeleton_key = skeleton_key_for_model(model)
        except ModelResolutionError:
            skeleton_key = None
    dirs = [Path(p) for p in search_dirs] if search_dirs else default_model_dirs()
    files = _iter_gguf_files(dirs)
    motion_files = [path for path in files if not _looks_like_text_bundle(path.name.lower())]
    if skeleton_key is not None:
        token = _SKELETON_TOKENS.get(skeleton_key)
        matched = [path for path in motion_files if token and token in path.name.lower()]
        if not matched:
            return None
        motion_files = matched
    if not motion_files:
        return None
    motion_files.sort(key=lambda path: _motion_score(path, skeleton_key), reverse=True)
    return motion_files[0]


def discover_text_bundle(
    *,
    search_dirs: Sequence[str | os.PathLike[str]] | None = None,
) -> Path | None:
    """Find a text-encoder GGUF bundle (Llama-3-Kimodo ...) if present."""
    dirs = [Path(p) for p in search_dirs] if search_dirs else default_model_dirs()
    files = _iter_gguf_files(dirs)
    candidates = []
    for path in files:
        name = path.name.lower()
        if not _looks_like_text_bundle(name):
            continue
        if any(token in name for token in ("soma", "g1", "smplx", "motion")):
            continue
        candidates.append(path)
    if not candidates:
        return None
    # Prefer a packed bundle (has tokenizer inside) over a bare tokenizer file, q8_0 over
    # other quantizations, then the shortest deterministic name.
    def score(path: Path) -> tuple:
        name = path.name.lower()
        return ("tokenizer" not in name, "q8_0" in name, "q4_k_m" in name, -len(name))

    candidates.sort(key=score, reverse=True)
    return candidates[0]


def resolve_artifacts(
    model: str | None = None,
    *,
    model_path: str | os.PathLike[str] | None = None,
    text_bundle: str | os.PathLike[str] | None = None,
    search_dirs: Sequence[str | os.PathLike[str]] | None = None,
    require_motion: bool = True,
) -> tuple[Path | None, Path | None]:
    """Resolve (motion GGUF, text bundle GGUF) for a generation request.

    Explicit paths win; otherwise the local search directories are scanned.  The
    motion model is required by the current C++ CLI (its positional interface
    always takes MOTION.gguf TEXT_BUNDLE), the text bundle may be omitted when the
    backend supports a precomputed embedding route.
    """
    explicit_motion: Path | None = None
    if model_path is not None:
        explicit_motion = Path(model_path).expanduser()
        if not explicit_motion.is_file():
            raise ArtifactDiscoveryError(f"--model-path does not exist: {explicit_motion}")
    elif model and str(model).lower().endswith(".gguf"):
        candidate = Path(model).expanduser()
        if candidate.is_file():
            explicit_motion = candidate
        else:
            raise ArtifactDiscoveryError(f"Model path given as --model does not exist: {candidate}")

    dirs = [Path(p) for p in search_dirs] if search_dirs else default_model_dirs()

    if explicit_motion is None:
        skeleton_key: str | None = None
        if model:
            try:
                skeleton_key = skeleton_key_for_model(model)
            except ModelResolutionError:
                skeleton_key = None
        explicit_motion = discover_motion_gguf(model, search_dirs=dirs, skeleton_key=skeleton_key)
        if explicit_motion is None and require_motion:
            searched = ", ".join(str(path) for path in dirs) or "<none>"
            raise ArtifactDiscoveryError(
                f"No motion-model GGUF found for model {model!r}. Searched: {searched}. "
                "Pass --model-path /path/to/motion.gguf, or set KIMODO_PLUS_MODEL_DIRS "
                "(os.pathsep-separated), KIMODO_GGUF_DIR or KIMODO_DATA_DIR."
            )

    explicit_text: Path | None = None
    if text_bundle is not None:
        explicit_text = Path(text_bundle).expanduser()
        if not explicit_text.is_file():
            raise ArtifactDiscoveryError(f"--text-bundle does not exist: {explicit_text}")
    else:
        # Convenience env vars used by the kimodo.cpp-plus test/integration harnesses
        # (T1/T11). The C++ CLI itself takes the text bundle as its second positional
        # argument; these only save passing --text-bundle on the bridge command line.
        for variable in ("KIMODO_LLM_TEXT_BUNDLE", "KIMODO_PLUS_TEXT_BUNDLE"):
            raw = os.environ.get(variable)
            if raw:
                candidate = Path(raw).expanduser()
                if not candidate.is_file():
                    raise ArtifactDiscoveryError(f"${variable} does not exist: {candidate}")
                explicit_text = candidate
                break
        if explicit_text is None:
            explicit_text = discover_text_bundle(search_dirs=dirs)

    return explicit_motion, explicit_text
