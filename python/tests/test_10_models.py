"""T7 tests: upstream model-name registry + local GGUF artifact discovery."""

import os
from pathlib import Path

import pytest

from kimodo_plus import models
from kimodo_plus.errors import ArtifactDiscoveryError, ModelResolutionError


def test_registry_keys_and_aliases():
    # canonical versioned keys + versionless aliases pointing at the latest version
    assert "kimodo-soma-rp-v1.1" in models.MODEL_SPECS
    assert "kimodo-soma-rp-v1.2" in models.MODEL_SPECS
    assert "kimodo-soma-rp-ardyrep" in models.MODEL_SPECS
    assert "kimodo-smplx-rp" in models.MODEL_SPECS
    assert "kimodo-g1-rp" in models.MODEL_SPECS
    assert models.MODEL_ALIASES["kimodo-soma-rp"] == "kimodo-soma-rp-v1.2"
    assert models.MODEL_ALIASES["kimodo-soma-seed"] == "kimodo-soma-seed-v1.1"
    assert models.DEFAULT_MODEL == "kimodo-soma-rp"
    assert models.AVAILABLE_MODELS == sorted(models.MODEL_SPECS)


def test_resolve_model_names():
    spec = models.resolve_model(None)
    assert spec.short_key == "kimodo-soma-rp-v1.2" and spec.skeleton_key == "soma30"
    assert models.resolve_model("kimodo-soma-rp").short_key == "kimodo-soma-rp-v1.2"
    assert models.resolve_model("Kimodo-G1-RP-v1").short_key == "kimodo-g1-rp"
    assert models.resolve_model("nvidia/Kimodo-SMPLX-RP-v1").skeleton_key == "smplx22"
    assert models.resolve_model("g1").skeleton_key == "g1skel34"
    assert models.resolve_model("soma").skeleton_key == "soma30"
    with pytest.raises(ModelResolutionError, match="Unknown model name"):
        models.resolve_model("totally-not-a-model")


def test_model_metadata_helpers():
    assert models.skeleton_key_for_model("kimodo-soma-rp") == "soma30"
    assert models.skeleton_key_for_model("kimodo-smplx-rp") == "smplx22"
    assert models.skeleton_key_for_model("kimodo-g1-rp") == "g1skel34"
    assert models.skeleton_key_for_model("/x/Kimodo-G1-RP-v1-f32.gguf") == "g1skel34"
    assert models.is_g1_model("kimodo-g1-rp") is True
    assert models.is_g1_model("kimodo-g1-seed-v1") is True
    assert models.is_g1_model("kimodo-soma-rp") is False
    assert models.is_g1_model("g1") is True
    assert models.is_smplx_model("kimodo-smplx-rp") is True
    assert models.is_smplx_model("kimodo-soma-rp") is False
    spec = models.resolve_model("kimodo-soma-rp-v1.1")
    assert spec.is_soma and not spec.is_g1 and spec.fps == 30.0
    assert spec.version == "v1.1" and spec.dataset == "RP" and spec.family == "Kimodo"


def test_infer_skeleton_from_path():
    assert models.infer_skeleton_key_from_path("Kimodo-SOMA-RP-v1.1-f32.gguf") == "soma30"
    assert models.infer_skeleton_key_from_path("kimodo_g1_rp.gguf") == "g1skel34"
    assert models.infer_skeleton_key_from_path("Kimodo-SMPLX-RP-v1.gguf") == "smplx22"
    with pytest.raises(ModelResolutionError, match="Cannot infer"):
        models.infer_skeleton_key_from_path("mystery.gguf")


def _touch_gguf(directory: Path, name: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_bytes(b"GGUF")
    return path


def test_discover_artifacts(tmp_path, monkeypatch):
    model_dir = tmp_path / "models"
    soma = _touch_gguf(model_dir, "Kimodo-SOMA-RP-v1.1-f32.gguf")
    _touch_gguf(model_dir, "kimodo-soma-rp-v1-q4_k_m.gguf")
    g1 = _touch_gguf(model_dir, "Kimodo-G1-RP-v1-f32.gguf")
    text = _touch_gguf(model_dir, "Llama-3-Kimodo-Q8_0.gguf")
    _touch_gguf(model_dir, "tokenizer.gguf")
    for variable in ("KIMODO_GGUF_DIR", "KIMODO_MODELS_DIR", "KIMODO_DATA_DIR", "KIMODO_PLUS_MODEL_DIRS", "KIMODO_MODEL_DIRS"):
        monkeypatch.delenv(variable, raising=False)
    assert models.discover_motion_gguf("kimodo-soma-rp", search_dirs=[model_dir]) == soma
    assert models.discover_motion_gguf("kimodo-g1-rp", search_dirs=[model_dir]) == g1
    assert models.discover_motion_gguf("kimodo-smplx-rp", search_dirs=[model_dir]) is None
    assert models.discover_text_bundle(search_dirs=[model_dir]) == text
    motion, bundle = models.resolve_artifacts("kimodo-soma-rp", search_dirs=[model_dir])
    assert motion == soma and bundle == text

    # explicit paths win and are validated
    explicit = _touch_gguf(tmp_path / "explicit", "anything.gguf")
    motion, bundle = models.resolve_artifacts(
        "kimodo-soma-rp", model_path=explicit, text_bundle=text, search_dirs=[model_dir]
    )
    assert motion == explicit and bundle == text
    with pytest.raises(ArtifactDiscoveryError, match="does not exist"):
        models.resolve_artifacts("kimodo-soma-rp", model_path=tmp_path / "missing.gguf")
    with pytest.raises(ArtifactDiscoveryError, match="does not exist"):
        models.resolve_artifacts(
            "kimodo-soma-rp", model_path=explicit, text_bundle=tmp_path / "missing.gguf"
        )
    with pytest.raises(ArtifactDiscoveryError, match="No motion-model GGUF"):
        models.resolve_artifacts("kimodo-smplx-rp", search_dirs=[model_dir])


def test_text_bundle_env_var(tmp_path, monkeypatch):
    model_dir = tmp_path / "models"
    soma = _touch_gguf(model_dir, "Kimodo-SOMA-RP-v1.1-f32.gguf")
    bundle = _touch_gguf(tmp_path / "llm", "Llama-3-Kimodo-Q8_0.gguf")
    monkeypatch.setenv("KIMODO_LLM_TEXT_BUNDLE", str(bundle))
    motion, text = models.resolve_artifacts("kimodo-soma-rp", search_dirs=[model_dir])
    assert motion == soma and text == bundle
    monkeypatch.setenv("KIMODO_LLM_TEXT_BUNDLE", str(tmp_path / "missing.gguf"))
    with pytest.raises(ArtifactDiscoveryError, match="KIMODO_LLM_TEXT_BUNDLE"):
        models.resolve_artifacts("kimodo-soma-rp", model_path=soma, search_dirs=[model_dir])
    monkeypatch.delenv("KIMODO_LLM_TEXT_BUNDLE")
    monkeypatch.setenv("KIMODO_PLUS_TEXT_BUNDLE", str(bundle))
    motion, text = models.resolve_artifacts("kimodo-soma-rp", search_dirs=[model_dir])
    assert text == bundle


def test_discover_default_dirs_env(tmp_path, monkeypatch):
    model_dir = tmp_path / "data" / "models"
    model = _touch_gguf(model_dir, "Kimodo-SOMA-RP-v1-f32.gguf")
    monkeypatch.setenv("KIMODO_DATA_DIR", str(tmp_path / "data"))
    dirs = models.default_model_dirs()
    assert model_dir in dirs
    assert models.discover_motion_gguf("kimodo-soma-rp", search_dirs=[model_dir]) == model
    monkeypatch.setenv("KIMODO_PLUS_MODEL_DIRS", str(model_dir) + os.pathsep + str(tmp_path / "other"))
    assert model_dir in models.default_model_dirs()


def test_motion_discovery_respects_version_and_variant(tmp_path, monkeypatch):
    model_dir = tmp_path / "models"
    v1_1 = _touch_gguf(model_dir, "Kimodo-SOMA-RP-v1.1-f32.gguf")
    v1_2 = _touch_gguf(model_dir, "Kimodo-SOMA-RP-v1.2-f32.gguf")
    ardyrep = _touch_gguf(model_dir, "Kimodo-SOMA-RP-ArdyRep-v1.2-f32.gguf")
    _touch_gguf(model_dir, "Llama-3-Kimodo-Q8_0.gguf")
    for variable in ("KIMODO_GGUF_DIR", "KIMODO_MODELS_DIR", "KIMODO_DATA_DIR", "KIMODO_PLUS_MODEL_DIRS", "KIMODO_MODEL_DIRS"):
        monkeypatch.delenv(variable, raising=False)

    # An explicit version request must select that exact version.
    assert models.discover_motion_gguf("kimodo-soma-rp-v1.1", search_dirs=[model_dir]) == v1_1
    assert models.resolve_artifacts("kimodo-soma-rp-v1.1", search_dirs=[model_dir])[0] == v1_1
    assert models.discover_motion_gguf("kimodo-soma-rp-v1.2", search_dirs=[model_dir]) == v1_2
    # Non-ArdyRep requests never pick the ArdyRep checkpoint.
    assert models.discover_motion_gguf("kimodo-soma-rp", search_dirs=[model_dir]) == v1_2
    # ArdyRep is only selected when explicitly requested.
    assert models.discover_motion_gguf("kimodo-soma-rp-ardyrep", search_dirs=[model_dir]) == ardyrep

    # A versionless alias falls back with a warning when the newest version is absent.
    only_v1_1 = tmp_path / "only_v1_1"
    only_v1_1_path = _touch_gguf(only_v1_1, "Kimodo-SOMA-RP-v1.1-f32.gguf")
    with pytest.warns(UserWarning, match="Versionless model alias"):
        assert models.discover_motion_gguf("kimodo-soma-rp", search_dirs=[only_v1_1]) == only_v1_1_path

    # A missing explicit version is an error, not a silent downgrade.
    only_v1_2 = tmp_path / "only_v1_2"
    _touch_gguf(only_v1_2, "Kimodo-SOMA-RP-v1.2-f32.gguf")
    with pytest.raises(ArtifactDiscoveryError, match="requested version"):
        models.discover_motion_gguf("kimodo-soma-rp-v1.1", search_dirs=[only_v1_2])
    with pytest.raises(ArtifactDiscoveryError, match="requested version"):
        models.resolve_artifacts("kimodo-soma-rp-v1.1", search_dirs=[only_v1_2])


def test_ardyrep_only_directory_rejects_default_model(tmp_path, monkeypatch):
    model_dir = tmp_path / "models"
    _touch_gguf(model_dir, "Kimodo-SOMA-RP-ArdyRep-v1.2-f32.gguf")
    _touch_gguf(model_dir, "Kimodo-SOMA-RP-ArdyRep-v1.2-q4_k_m.gguf")
    for variable in ("KIMODO_GGUF_DIR", "KIMODO_MODELS_DIR", "KIMODO_DATA_DIR", "KIMODO_PLUS_MODEL_DIRS", "KIMODO_MODEL_DIRS"):
        monkeypatch.delenv(variable, raising=False)
    assert models.discover_motion_gguf("kimodo-soma-rp", search_dirs=[model_dir]) is None
    with pytest.raises(ArtifactDiscoveryError, match="No motion-model GGUF"):
        models.resolve_artifacts("kimodo-soma-rp", search_dirs=[model_dir])
    with pytest.raises(ArtifactDiscoveryError, match="No motion-model GGUF"):
        models.resolve_artifacts(None, search_dirs=[model_dir])


def test_registry_matches_upstream_tmr_and_ardyrep_version_format():
    assert "tmr-soma-rp" in models.MODEL_SPECS
    tmr = models.resolve_model("TMR-SOMA-RP-v1")
    assert tmr.short_key == "tmr-soma-rp" and tmr.family == "TMR"
    assert tmr.skeleton_key == "soma30"
    assert "nvidia/TMR-SOMA-RP-v1" in [spec.repo_id for spec in models.MODEL_INFOS]
    assert models.resolve_model("tmr").short_key == "tmr-soma-rp"
    ardyrep = models.resolve_model("Kimodo-SOMA-RP-ArdyRep-v1.2")
    assert ardyrep.short_key == "kimodo-soma-rp-ardyrep"
    assert ardyrep.version == "ArdyRep-v1.2"
    assert models._version_tuple(ardyrep.version) == (1, 2)
