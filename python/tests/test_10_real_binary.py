"""T7 real-binary binding tests: run the built C++ kmd-generate where available.

Auto-skipped when no executable is discoverable. Enable by pointing the bridge at the
built binary, e.g.:

    KIMODO_PLUS_CPP=/path/to/build/kmd-generate python -m pytest python/tests/test_10_real_binary.py -q


Optional real-weights end-to-end (SMPLX/SOMA/G1 checkpoint + a 4096-float embedding file):

    KIMODO_PLUS_CPP=/path/to/build/kmd-generate \
    KIMODO_PLUS_REAL_MODEL=/path/to/motion.gguf \
    KIMODO_PLUS_REAL_EMBEDDING=/path/to/embedding.f32 \
    python -m pytest python/tests/test_10_real_binary.py -q
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from kimodo_plus import backend as be
from kimodo_plus import models, motion

_REAL_MODEL = os.environ.get("KIMODO_PLUS_REAL_MODEL")
_REAL_EMBEDDING = os.environ.get("KIMODO_PLUS_REAL_EMBEDDING")
_RUN_REAL_E2E = bool(_REAL_MODEL and _REAL_EMBEDDING)


@pytest.fixture(scope="module")
def real_binary():
    """The built C++ generation executable, or skip the module."""
    try:
        return be.discover_binary()
    except be.BackendDiscoveryError:
        pytest.skip(
            "no built kmd-generate found; set KIMODO_PLUS_CPP=/path/to/build/kmd-generate "
            "to run the real-binary binding tests"
        )


def test_real_binary_help_contract(real_binary):
    """The adapter must detect the real T8 CLI surface from its --help output."""
    backend = be.CppBackend(real_binary)
    caps = backend.capabilities()
    assert caps.probed
    assert caps.style in ("positional_flags", "positional", "flags")
    assert caps.supports_features_output, (
        "the built binary does not advertise --features-out; rebuild with the T8 feature "
        "pipeline or check the --help output"
    )
    for group in (
        "prompt",
        "frames",
        "steps",
        "seed",
        "cfg_type",
        "constraints",
        "first_heading",
        "num_samples",
        "embedding",
        "features_out",
    ):
        assert caps.group_option(group) is not None, f"missing CLI flag group: {group}"
    # legacy positional invocation remains advertised (documented in README_BRIDGE)
    assert caps.supports_sequence
    # T8b multi-prompt surface (repeated --text/--prompt + per-segment --num-frames)
    assert caps.supports_multi_prompt, (
        "the built binary does not advertise the T8b multi-prompt surface "
        "(--multi-prompt / repeatable --text + --num-frames)"
    )


def test_real_binary_command_shape(real_binary):
    """Build (do not execute) the command for the real CLI and check the contract shape."""
    backend = be.CppBackend(real_binary)
    caps = backend.capabilities()
    request = be.GenerationRequest(
        segments=(("A person walks forward.", 16),),
        steps=1,
        seed=1,
        model="kimodo-soma-rp",
        model_path="/models/Kimodo-SOMA-RP-v1.1-f32.gguf",
        text_bundle="/models/Llama-3-Kimodo-Q8_0.gguf",
        cfg_type="separated",
        cfg_weights=(2.0, 3.0),
        expected_skeleton="soma30",
    )
    plan = backend.plan(request)
    argv = plan.argv
    assert argv[0] == str(real_binary)
    if caps.style == "positional_flags":
        # T8: MOTION.gguf TEXT_BUNDLE stay positional, everything else is a flag
        assert argv[1] == "/models/Kimodo-SOMA-RP-v1.1-f32.gguf"
        assert argv[2] == "/models/Llama-3-Kimodo-Q8_0.gguf"
        assert "--text" in argv
        assert "--frames" in argv and "16" in argv
        assert "--features-out" in argv
        assert "--cfg-type" in argv and "separated" in argv
        assert "--text-cfg" in argv and "--constraint-cfg" in argv
    elif caps.style == "flags":
        assert "--features-out" in argv
    else:  # legacy positional form extended with flags
        assert "--features-out" in argv


_REAL_TEXT_BUNDLE = os.environ.get("KIMODO_PLUS_REAL_TEXT_BUNDLE")


@pytest.mark.skipif(
    not (_REAL_TEXT_BUNDLE and _REAL_MODEL),
    reason=(
        "set KIMODO_PLUS_REAL_MODEL + KIMODO_PLUS_REAL_TEXT_BUNDLE to run the real "
        "text-encoder E2E (needs the Llama-3-Kimodo GGUF and ~4-5 GB RAM; "
        "KIMODO_TEXT_LAYER_CHUNK=4 keeps it low)"
    ),
)
def test_real_text_prompt_end_to_end(real_binary, tmp_path):
    """Real text prompt -> C++ LLM2Vec encoder -> sampler -> features -> inverse -> exports."""
    skeleton_key = models.infer_skeleton_key_from_path(_REAL_MODEL)
    backend = be.CppBackend(real_binary)
    request = be.GenerationRequest(
        segments=(("a person walks forward.", 6),),
        steps=1,
        seed=7,
        model=models.model_name_for_skeleton(skeleton_key),
        model_path=str(_REAL_MODEL),
        text_bundle=str(_REAL_TEXT_BUNDLE),
        expected_skeleton=skeleton_key,
        num_samples=1,
        keep_output=True,
        output_dir=str(tmp_path / "cpp_text_out"),
    )
    result = backend.generate(request)
    sample = result.samples[0]
    assert sample.features.ndim == 2 and sample.features.shape[1] == 9 + 12 * int(sample.meta["joints"])
    assert sample.meta["is_normalized"] is False
    assert sample.meta["prompt"] == "a person walks forward."
    output = motion.process_sample(sample.features, sample.meta, postprocess=False)
    npz_path = tmp_path / "motion_text.npz"
    motion.save_kimodo_npz(npz_path, output)
    with np.load(npz_path) as data:
        assert set(data.files) == set(motion.OUTPUT_KEYS)
    print(f"real text E2E: prompt={sample.meta['prompt']!r} {sample.features.shape} features, "
          f"{output.num_joints}-joint output")


@pytest.mark.skipif(
    not _RUN_REAL_E2E,
    reason="set KIMODO_PLUS_REAL_MODEL + KIMODO_PLUS_REAL_EMBEDDING to run real-weights E2E",
)
def test_real_binary_generates_features_end_to_end(real_binary, tmp_path):
    """Real C++ sampler -> features -> vendored inverse -> exports (no text encoder needed)."""
    skeleton_key = models.infer_skeleton_key_from_path(_REAL_MODEL)
    backend = be.CppBackend(real_binary)
    request = be.GenerationRequest(
        segments=(("", 8),),
        steps=1,
        seed=3,
        model=models.model_name_for_skeleton(skeleton_key),
        model_path=str(_REAL_MODEL),
        embedding=str(_REAL_EMBEDDING),
        expected_skeleton=skeleton_key,
        num_samples=1,
        keep_output=True,
        output_dir=str(tmp_path / "cpp_out"),
    )
    result = backend.generate(request)
    assert len(result.samples) == 1
    sample = result.samples[0]
    assert sample.features.ndim == 2 and sample.features.shape[1] == 9 + 12 * int(sample.meta["joints"])
    assert sample.meta["is_normalized"] is False
    output = motion.process_sample(sample.features, sample.meta, postprocess=False)
    assert output.num_frames == 8
    npz_path = tmp_path / "motion.npz"
    motion.save_kimodo_npz(npz_path, output)
    with np.load(npz_path) as data:
        assert set(data.files) == set(motion.OUTPUT_KEYS)
    print(f"real E2E: {sample.features.shape} features, {output.num_joints}-joint output")
