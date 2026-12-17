"""Smoke test 04: sanitize / meta / tools / stats helpers."""
import json

import numpy as np
import pytest
import torch

from kimodo.meta import load_prompts_from_meta, parse_prompts_from_meta
from kimodo.sanitize import sanitize_text, sanitize_texts
from kimodo.tools import (
    ensure_batched,
    load_json,
    save_json,
    seed_everything,
    to_numpy,
    to_torch,
)


# ---------------------------------------------------------------- sanitize
def test_sanitize_texts_upstream_examples():
    texts = [
        " A person is    walking.",
        "someone go forward",
        "jump",
        "jumping!",
        "jumping)",
        "-go",
        "blocasdji  -----",
        "",
    ]
    expected = [
        "A person is walking.",
        "Someone go forward.",
        "Jump.",
        "Jumping!",
        "Jumping).",
        "Go.",
        "Blocasdji.",
        "",
    ]
    assert sanitize_texts(texts) == expected


def test_sanitize_text_paragraph_and_single():
    assert sanitize_text("hello.   world  how are you") == "Hello. World how are you."
    assert sanitize_text("  a  b  ", paragraph=False) == "A b."
    assert sanitize_text("") == ""
    assert sanitize_text("already fine.") == "Already fine."


# -------------------------------------------------------------------- meta
def test_parse_prompts_from_meta_single_and_multi():
    texts, durations = parse_prompts_from_meta({"text": "walk", "duration": 2.0})
    assert texts == ["walk"] and durations == [2.0]
    texts, durations = parse_prompts_from_meta({"text": "walk", "duration": 2.0}, fps=30)
    assert durations == [60]

    meta = {"texts": ["walk", "jump"], "durations": [1.0, 0.5]}
    texts, durations = parse_prompts_from_meta(meta, fps=30)
    assert texts == ["walk", "jump"]
    assert durations == [30, 15]

    texts, durations = parse_prompts_from_meta(meta, sanitize=True)
    assert texts == ["Walk.", "Jump."]

    with pytest.raises(ValueError):
        parse_prompts_from_meta({"text": "walk"})
    with pytest.raises(ValueError):
        parse_prompts_from_meta({"texts": ["a"], "durations": [1.0, 2.0]})


def test_load_prompts_from_meta_demo(demo_root):
    texts, durations = load_prompts_from_meta(str(demo_root / "kimodo-soma-rp" / "01_single_text_prompt" / "meta.json"))
    assert len(texts) == 1 and isinstance(texts[0], str)
    assert durations[0] > 0
    texts, durations = load_prompts_from_meta(
        str(demo_root / "kimodo-soma-rp" / "02_multi_text_prompt" / "meta.json"), fps=30
    )
    assert len(texts) == len(durations) >= 1
    with pytest.raises(FileNotFoundError):
        load_prompts_from_meta("/nonexistent/meta.json")


# -------------------------------------------------------------------- tools
def test_json_roundtrip(tmp_path):
    path = tmp_path / "data.json"
    payload = {"a": 1, "b": [1.5, 2.5], "c": {"d": "e"}}
    save_json(path, payload)
    assert load_json(path) == payload
    with pytest.raises(FileNotFoundError):
        load_json(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        load_json(bad)


def test_to_numpy_to_torch_recursive():
    data = {
        "a": torch.arange(6, dtype=torch.float32).reshape(2, 3),
        "b": [torch.ones(2), (torch.zeros(1), 3.0)],
    }
    as_np = to_numpy(data)
    assert isinstance(as_np["a"], np.ndarray)
    assert isinstance(as_np["b"][0], np.ndarray)
    assert isinstance(as_np["b"][1][0], np.ndarray)
    assert as_np["b"][1][1] == 3.0
    back = to_torch(as_np)
    assert torch.equal(back["a"], data["a"])
    assert torch.equal(back["b"][0], data["b"][0])


def test_ensure_batched():
    @ensure_batched(x=3, lengths=1)
    def probe(x, lengths=None):
        return x, lengths

    # canonical spec ndim=3 means batched input is (B, T, F); unbatched is (T, F).
    # The wrapper restores the caller's (unbatched) shape on the way out.
    x = torch.zeros(4, 3)  # unbatched (T, F)
    y, lengths = probe(x)
    assert tuple(y.shape) == (4, 3)
    assert lengths is None

    xb = torch.zeros(2, 4, 3)
    yb, _ = probe(xb, lengths=torch.tensor([4, 2]))
    assert tuple(yb.shape) == (2, 4, 3)

    with pytest.raises(ValueError):
        probe(xb, lengths=torch.tensor([3, 2, 1]))


def test_seed_everything_deterministic():
    seed_everything(7)
    a = (torch.randn(3).tolist(), np.random.rand(2).tolist())
    seed_everything(7)
    b = (torch.randn(3).tolist(), np.random.rand(2).tolist())
    assert a == b


# ------------------------------------------------------------- Stats helper
def test_stats_normalize_roundtrip(tmp_path):
    from kimodo.motion_rep.stats import Stats

    mean = torch.arange(4, dtype=torch.float32) * 0.5
    std = torch.tensor([1.0, 2.0, 0.5, 3.0])
    stats = Stats()
    stats.register_from_tensors(mean, std)
    data = torch.randn(5, 4) * 3.0
    normalized = stats.normalize(data)
    assert torch.allclose(stats.unnormalize(normalized), data, atol=1e-6)
    assert stats.get_dim() == 4
    assert stats.is_loaded()

    folder = tmp_path / "stats"
    stats.save(folder)
    loaded = Stats(str(folder))
    assert torch.allclose(loaded.mean, mean) and torch.allclose(loaded.std, std)
    assert torch.allclose(loaded.normalize(data), normalized, atol=1e-6)

    sliced = stats.sliced([0, 2])
    assert sliced.get_dim() == 2
    assert torch.allclose(sliced.mean, mean[[0, 2]])

    # torch 2.2 compatibility: the is_compiling fallback must work
    assert hasattr(stats, "_cast_cache")


def test_stats_compile_guard_uses_dynamo_fallback(monkeypatch):
    from kimodo.motion_rep.stats import Stats

    stats = Stats()
    stats.register_from_tensors(torch.zeros(4), torch.ones(4))
    # L-090: torch 2.2 lacks torch.compiler.is_compiling; the fallback must
    # consult torch._dynamo.is_compiling so the compile-time cache guard stays
    # active instead of re-enabling the cache branch under torch.compile.
    monkeypatch.delattr(torch.compiler, "is_compiling", raising=False)
    monkeypatch.setattr(torch._dynamo, "is_compiling", lambda: True)
    mean, std_eps = stats._stats_for(torch.device("cpu"), torch.float32)
    assert torch.equal(mean, torch.zeros(4))
    assert torch.allclose(std_eps, torch.sqrt(torch.ones(4) + stats.eps))
    assert stats._cast_cache == {}
    monkeypatch.setattr(torch._dynamo, "is_compiling", lambda: False)
    stats._stats_for(torch.device("cpu"), torch.float32)
    assert (torch.device("cpu"), torch.float32) in stats._cast_cache
