"""T7 bridge tests: C++ subprocess adapter, fake binaries, features/meta loading.

No GGUF weights or real C++ binary are needed: the adapter is exercised against
small fake CLI scripts that implement the documented `--features-out` contract,
plus a `MockBackend` replaying feature fixtures.
"""

import json
import stat
import textwrap
from pathlib import Path

import numpy as np
import pytest

from kimodo_plus import backend as be
from kimodo_plus.errors import (
    BackendContractError,
    BackendDiscoveryError,
    BackendExecutionError,
    FeatureFormatError,
)


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------


def _write_script(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _fake_flag_binary(tmp_path: Path, *, mode: str = "ok") -> Path:
    """Fake flag-style C++ CLI implementing the documented features contract."""
    script = textwrap.dedent(
        f"""        #!/usr/bin/env python3
        import argparse, json, os, sys
        import numpy as np

        MODE = {mode!r}
        HELP = '''usage: kmd-generate --gguf MOTION.gguf --text TEXT --frames N --steps N --seed N
                                 --cfg-type TYPE --cfg-weight W [W ...] --text-cfg W --constraint-cfg W
                                 --constraints PATH --first-heading-angle RAD --num-samples N
                                 --num-transition-frames N --features-out DIR --meta-out FILE
                                 --output DIR --embedding FILE --prompt TEXT'''
        if '--help' in sys.argv or '-h' in sys.argv:
            print(HELP)
            raise SystemExit(0)

        ap = argparse.ArgumentParser()
        ap.add_argument('--gguf')
        ap.add_argument('--text')
        ap.add_argument('--prompt')
        ap.add_argument('--frames', type=int, required=True)
        ap.add_argument('--steps', type=int, default=100)
        ap.add_argument('--seed', type=int, default=0)
        ap.add_argument('--cfg-type')
        ap.add_argument('--cfg-weight', nargs='*')
        ap.add_argument('--text-cfg')
        ap.add_argument('--constraint-cfg')
        ap.add_argument('--constraints')
        ap.add_argument('--first-heading-angle', type=float, default=0.0)
        ap.add_argument('--num-samples', type=int, default=1)
        ap.add_argument('--num-transition-frames', type=int, default=5)
        ap.add_argument('--features-out', required=True)
        ap.add_argument('--meta-out')
        ap.add_argument('--output')
        ap.add_argument('--embedding')
        args, unknown = ap.parse_known_args()
        log = os.environ.get('FAKE_ARGV_LOG')
        if log:
            with open(log, 'w', encoding='utf-8') as handle:
                json.dump(sys.argv[1:], handle)
        if MODE == 'fail':
            print('fake backend exploded', file=sys.stderr)
            raise SystemExit(3)
        if MODE == 'no-output':
            print('ran but wrote nothing')
            raise SystemExit(0)
        joints = 30
        motion_dim = 9 + 12 * joints
        frames = int(args.frames)
        num_samples = int(args.num_samples or 1)
        os.makedirs(args.features_out, exist_ok=True)
        for index in range(num_samples):
            suffix = '' if num_samples == 1 else f'_{{index:02d}}'
            matrix = np.arange(frames * motion_dim, dtype=np.float32).reshape(frames, motion_dim)
            matrix *= 1e-4
            matrix.tofile(os.path.join(args.features_out, f'features{{suffix}}.f32'))
            meta = {{
                'format': 'kimodo-motion-features-v1',
                'frames': frames,
                'motion_dim': motion_dim,
                'joints': joints,
                'skeleton': 'somaskel30',
                'fps': 30.0,
                'is_normalized': False,
                'prompt': args.text or args.prompt,
                'seed': args.seed,
                'diffusion_steps': args.steps,
            }}
            with open(os.path.join(args.features_out, f'meta{{suffix}}.json'), 'w', encoding='utf-8') as handle:
                json.dump(meta, handle)
            if args.meta_out:
                with open(args.meta_out, 'w', encoding='utf-8') as handle:
                    json.dump(meta, handle)
        print('fake backend OK')
        """
    )
    return _write_script(tmp_path / "kmd-generate", script)


def _fake_positional_binary(tmp_path: Path, *, with_features_flag: bool = True) -> Path:
    """Fake legacy positional CLI extended with --features-out."""
    script = textwrap.dedent(
        f"""        #!/usr/bin/env python3
        import json, os, sys
        import numpy as np

        WITH_FEATURES = {with_features_flag!r}
        HELP = ('usage: kmd-generate MOTION.gguf TEXT_BUNDLE PROMPT.txt FRAMES STEPS SEED OUTPUT_DIR'
                + (' [--features-out DIR] [--constraints PATH] [--cfg-type TYPE]'
                   ' [--cfg-weight W [W ...]] [--first-heading-angle RAD] [--num-samples N]'
                   ' [--sequence TRANSITION STEPS SEED OUTPUT_DIR FRAME PROMPT ...]' if WITH_FEATURES else ''))
        if '--help' in sys.argv or '-h' in sys.argv:
            print(HELP)
            raise SystemExit(0)
        argv = sys.argv[1:]
        features_out = None
        if '--features-out' in argv:
            features_out = argv[argv.index('--features-out') + 1]
        log = os.environ.get('FAKE_ARGV_LOG')
        if log:
            with open(log, 'w', encoding='utf-8') as handle:
                json.dump(argv, handle)
        if features_out is None:
            raise SystemExit('positional fake: --features-out missing')
        prompt = open(argv[2], encoding='utf-8').read()
        frames = int(argv[3])
        joints = 30
        motion_dim = 9 + 12 * joints
        os.makedirs(features_out, exist_ok=True)
        np.zeros((frames, motion_dim), dtype=np.float32).tofile(os.path.join(features_out, 'features.f32'))
        meta = {{
            'frames': frames,
            'motion_dim': motion_dim,
            'joints': joints,
            'skeleton': 'somaskel30',
            'fps': 30.0,
            'is_normalized': False,
            'prompt': prompt,
            'positional_argv': argv,
        }}
        with open(os.path.join(features_out, 'meta.json'), 'w', encoding='utf-8') as handle:
            json.dump(meta, handle)
        print('positional fake OK')
        """
    )
    return _write_script(tmp_path / "kmd-generate", script)


def _fake_template_binary(tmp_path: Path) -> Path:
    script = textwrap.dedent(
        """        #!/usr/bin/env python3
        import json, os, sys
        import numpy as np

        argv = sys.argv[1:]
        assert argv[0] == '--write-features', argv
        features_out = argv[1]
        assert argv[2] == '--my-frames', argv
        frames = int(argv[3])
        joints = 30
        motion_dim = 9 + 12 * joints
        os.makedirs(features_out, exist_ok=True)
        np.zeros((frames, motion_dim), dtype=np.float32).tofile(os.path.join(features_out, 'features.f32'))
        meta = {'frames': frames, 'motion_dim': motion_dim, 'joints': joints,
                'skeleton': 'somaskel30', 'fps': 30.0, 'is_normalized': False}
        with open(os.path.join(features_out, 'meta.json'), 'w', encoding='utf-8') as handle:
            json.dump(meta, handle)
        print('template fake OK')
        """
    )
    return _write_script(tmp_path / "kmd-generate", script)


def _fixture(tmp_path: Path, *, frames: int = 5, joints: int = 30, num_samples: int = 1) -> Path:
    motion_dim = 9 + 12 * joints
    samples = []
    for index in range(num_samples):
        features = (np.arange(frames * motion_dim, dtype=np.float32) * 1e-3).reshape(frames, motion_dim)
        meta = {
            "format": be.FEATURES_FORMAT,
            "frames": frames,
            "motion_dim": motion_dim,
            "joints": joints,
            "skeleton": "somaskel30" if joints == 30 else "g1skel34",
            "fps": 30.0,
            "is_normalized": False,
        }
        samples.append((features, meta))
    target = tmp_path / "fixture"
    be.save_features_fixture(target, samples)
    return target


# --------------------------------------------------------------------------------------
# features / meta IO
# --------------------------------------------------------------------------------------


def test_find_features_files_layouts(tmp_path):
    directory = tmp_path / "out"
    directory.mkdir()
    assert be.find_features_files(directory) == []
    (directory / "features.f32").write_bytes(b"\x00" * 16)
    assert be.find_features_files(directory) == [directory / "features.f32"]
    (directory / "features.f32").unlink()
    for index in (1, 0, 2):
        (directory / f"features_{index:02d}.f32").write_bytes(b"\x00" * 16)
    found = be.find_features_files(directory)
    assert [path.name for path in found] == ["features_00.f32", "features_01.f32", "features_02.f32"]
    # single explicit file works too
    assert be.find_features_files(directory / "features_01.f32") == [directory / "features_01.f32"]
    with pytest.raises(FeatureFormatError):
        be.find_features_files(tmp_path / "does-not-exist")


def test_read_feature_file_validation(tmp_path):
    path = tmp_path / "features.f32"
    np.arange(24, dtype=np.float32).tofile(path)
    array = be.read_feature_file(path, frames=4, motion_dim_value=6)
    assert array.shape == (4, 6)
    with pytest.raises(FeatureFormatError, match="implies"):
        be.read_feature_file(path, frames=5, motion_dim_value=6)
    with pytest.raises(FeatureFormatError, match="divisible"):
        be.read_feature_file(path, motion_dim_value=5)
    with pytest.raises(FeatureFormatError, match="cannot reshape"):
        be.read_feature_file(path)
    empty = tmp_path / "empty.f32"
    empty.write_bytes(b"")
    with pytest.raises(FeatureFormatError, match="empty"):
        be.read_feature_file(empty, frames=1, motion_dim_value=1)


def test_load_features_dir_contract(tmp_path):
    fixture = _fixture(tmp_path, frames=7, num_samples=2)
    samples = be.load_features_dir(fixture, num_samples=2)
    assert [sample.features.shape for sample in samples] == [(7, 369), (7, 369)]
    assert [sample.meta["frames"] for sample in samples] == [7, 7]
    assert samples[0].meta["skeleton"] == "somaskel30"
    with pytest.raises(FeatureFormatError, match="expected 1 sample"):
        be.load_features_dir(fixture, num_samples=1)


def test_load_features_dir_missing_meta_synthesized(tmp_path):
    directory = tmp_path / "nometa"
    directory.mkdir()
    np.zeros((4, 369), dtype=np.float32).tofile(directory / "features.f32")
    with pytest.warns(UserWarning, match="reconstructed"):
        samples = be.load_features_dir(directory, num_samples=1, expected_skeleton="soma30")
    assert samples[0].meta["frames"] == 4
    assert samples[0].meta["motion_dim"] == 369
    assert samples[0].meta["joints"] == 30
    assert samples[0].meta["is_normalized"] is False
    with pytest.raises(FeatureFormatError, match="missing meta"):
        be.load_features_dir(directory, num_samples=1, allow_missing_meta=False)
    with pytest.raises(FeatureFormatError, match="cannot determine|no expected skeleton"):
        be.load_features_dir(directory, num_samples=1)


def test_load_features_dir_bad_meta(tmp_path):
    directory = tmp_path / "bad"
    directory.mkdir()
    (directory / "features.f32").write_bytes(b"\x00" * 8)
    (directory / "meta.json").write_text("not json")
    with pytest.raises(FeatureFormatError, match="invalid JSON"):
        be.load_features_dir(directory)


def test_save_features_fixture_layouts(tmp_path):
    features = np.zeros((3, 369), dtype=np.float32)
    meta = {"frames": 3, "motion_dim": 369, "joints": 30, "skeleton": "somaskel30", "is_normalized": False}
    single = tmp_path / "single"
    be.save_features_fixture(single, [(features, meta)])
    assert (single / "features.f32").is_file() and (single / "meta.json").is_file()
    multi = tmp_path / "multi"
    be.save_features_fixture(multi, [(features, meta), (features, meta)])
    assert (multi / "features_00.f32").is_file() and (multi / "meta_01.json").is_file()


# --------------------------------------------------------------------------------------
# binary discovery
# --------------------------------------------------------------------------------------


def test_discover_binary_explicit_and_env(tmp_path, monkeypatch):
    fake = _fake_flag_binary(tmp_path)
    assert be.discover_binary(fake) == fake
    monkeypatch.setenv("KIMODO_PLUS_CPP", str(fake))
    assert be.discover_binary() == fake
    monkeypatch.delenv("KIMODO_PLUS_CPP")
    search_dir = tmp_path / "search"
    search_dir.mkdir()
    (search_dir / "kmd-generate").write_text("#!/bin/sh\nexit 0\n")
    (search_dir / "kmd-generate").chmod(0o755)
    assert be.discover_binary(search_dirs=[search_dir]) == search_dir / "kmd-generate"


def test_discover_binary_missing_raises(monkeypatch):
    monkeypatch.setattr(be, "default_binary_search_dirs", lambda env=None: [])
    for variable in ("KIMODO_PLUS_CPP", "KIMODO_PLUS_CPP_DIR"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("PATH", "/nonexistent-bin-dir")
    with pytest.raises(BackendDiscoveryError) as info:
        be.discover_binary()
    assert "KIMODO_PLUS_CPP" in str(info.value)
    with pytest.raises(BackendDiscoveryError, match="does not point to an existing executable"):
        be.discover_binary(env={"KIMODO_PLUS_CPP": str(Path("/nope/kmd-generate"))})


def test_capabilities_styles():
    flag_help = (
        "usage: kmd-generate --gguf M --text T --frames N --features-out DIR --meta-out FILE "
        "--constraints C --cfg-type T --cfg-weight W --num-samples N"
    )
    caps = be.BackendCapabilities.from_help("x", flag_help)
    assert caps.style == "flags"
    assert caps.supports_features_output and caps.supports_sequence is False
    assert caps.option("--features-out", "--features_out") == "--features-out"
    assert caps.group_option("frames") == "--frames"
    positional_help = (
        "usage: kmd-generate MOTION.gguf TEXT_BUNDLE PROMPT.txt FRAMES STEPS SEED OUTPUT_DIR "
        "[--features-out DIR] [--sequence T S SEED OUT FRAME PROMPT ...]"
    )
    caps = be.BackendCapabilities.from_help("x", positional_help)
    assert caps.style == "positional"
    assert caps.supports_sequence
    no_features = be.BackendCapabilities.from_help("x", "usage: kmd-generate MOTION.gguf TEXT_BUNDLE PROMPT.txt FRAMES STEPS SEED OUTPUT_DIR")
    assert no_features.style == "positional" and not no_features.supports_features_output
    with pytest.raises(BackendContractError, match="--features-out"):
        no_features.require_option("features_out")
    unknown = be.BackendCapabilities.from_help("x", "")
    assert unknown.style == "unknown" and not unknown.is_usable


# --------------------------------------------------------------------------------------
# CppBackend end-to-end with fake binaries
# --------------------------------------------------------------------------------------


def _request(**overrides) -> be.GenerationRequest:
    values = dict(
        segments=(("A person walks forward.", 12),),
        steps=7,
        seed=11,
        model="kimodo-soma-rp",
        expected_skeleton="soma30",
        expected_joints=30,
        constraints_path=None,
        cfg_type="separated",
        cfg_weights=(2.0, 3.0),
        first_heading_angle=0.5,
        num_samples=1,
        num_transition_frames=5,
    )
    values.update(overrides)
    return be.GenerationRequest(**values)


def test_cpp_backend_flag_style_generate(tmp_path, monkeypatch):
    fake = _fake_flag_binary(tmp_path)
    log = tmp_path / "argv.json"
    monkeypatch.setenv("FAKE_ARGV_LOG", str(log))
    backend = be.CppBackend(fake)
    caps = backend.capabilities()
    assert caps.style == "flags" and caps.supports_features_output
    result = backend.generate(_request(model_path="motion.gguf", text_bundle="text.gguf"))
    assert len(result.samples) == 1
    assert result.samples[0].features.shape == (12, 369)
    assert result.samples[0].meta["prompt"] == "A person walks forward."
    argv = json.loads(log.read_text())
    assert "--features-out" in argv
    assert "--gguf" in argv and "motion.gguf" in argv
    assert "--frames" in argv and "12" in argv
    assert "--steps" in argv and "7" in argv
    assert "--seed" in argv and "11" in argv
    assert "--text-cfg" in argv and "--constraint-cfg" in argv
    assert "--first-heading-angle" in argv
    # temporary feature directories are cleaned up by default
    assert not Path(argv[argv.index("--features-out") + 1]).exists()


def test_cpp_backend_keep_output(tmp_path):
    fake = _fake_flag_binary(tmp_path)
    backend = be.CppBackend(fake)
    out_dir = tmp_path / "keep"
    result = backend.generate(_request(model_path="motion.gguf", text_bundle="text.gguf", output_dir=str(out_dir), keep_output=True))
    assert out_dir.is_dir()
    assert (out_dir / "features.f32").is_file()
    assert result.features_dir == out_dir


def test_cpp_backend_num_samples_files(tmp_path):
    fake = _fake_flag_binary(tmp_path)
    backend = be.CppBackend(fake)
    result = backend.generate(
        _request(model_path="motion.gguf", text_bundle="text.gguf", num_samples=2)
    )
    assert len(result.samples) == 2
    assert [sample.features.shape for sample in result.samples] == [(12, 369), (12, 369)]


def test_cpp_backend_positional_style_rejected(tmp_path):
    fake = _fake_positional_binary(tmp_path)
    backend = be.CppBackend(fake)
    caps = backend.capabilities()
    assert caps.style == "positional"
    assert caps.is_usable is False
    request = _request(model_path="motion.gguf", text_bundle="text.gguf", cfg_type=None, cfg_weights=None)
    with pytest.raises(BackendContractError, match="legacy positional"):
        backend.generate(request)


def test_cpp_backend_missing_features_flag_raises(tmp_path):
    fake = _fake_positional_binary(tmp_path, with_features_flag=False)
    backend = be.CppBackend(fake)
    with pytest.raises(BackendContractError, match="features-out"):
        backend.generate(_request(model_path="motion.gguf", text_bundle="text.gguf"))


def test_cpp_backend_failure_and_missing_output(tmp_path):
    fail_dir = tmp_path / "fail"
    fail_dir.mkdir()
    failing = _fake_flag_binary(fail_dir, mode="fail")
    backend = be.CppBackend(failing)
    with pytest.raises(BackendExecutionError, match="exit code 3"):
        backend.generate(_request(model_path="motion.gguf", text_bundle="text.gguf"))
    no_output_dir = tmp_path / "noout"
    no_output_dir.mkdir()
    silent = _fake_flag_binary(no_output_dir, mode="no-output")
    with pytest.raises(FeatureFormatError, match="no features file"):
        be.CppBackend(silent).generate(_request(model_path="motion.gguf", text_bundle="text.gguf"))


def test_cpp_backend_command_template(tmp_path):
    fake = _fake_template_binary(tmp_path)
    template = "{binary} --write-features {features_out} --my-frames {frames}"
    backend = be.CppBackend(fake, command_template=template)
    caps = backend.capabilities()
    assert caps.style == "template"
    result = backend.generate(_request(expected_skeleton="soma30"))
    assert result.samples[0].features.shape == (12, 369)


def test_cpp_backend_template_unknown_placeholder(tmp_path):
    fake = _fake_template_binary(tmp_path)
    backend = be.CppBackend(fake, command_template="{binary} {no_such_placeholder}")
    with pytest.raises(BackendContractError, match="unknown placeholder"):
        backend.build_command(_request())


def test_cpp_backend_multi_prompt_rejected_for_flag_style(tmp_path):
    fake = _fake_flag_binary(tmp_path)
    backend = be.CppBackend(fake)
    request = _request(segments=(("walk.", 10), ("jump.", 10)), model_path="motion.gguf", text_bundle="text.gguf")
    with pytest.raises(BackendContractError, match="multi-prompt"):
        backend.build_command(request)


def test_cpp_backend_positional_sequence_mode_rejected(tmp_path):
    fake = _fake_positional_binary(tmp_path)
    backend = be.CppBackend(fake)
    request = _request(
        segments=(("walk.", 10), ("jump.", 10)),
        model_path="motion.gguf",
        text_bundle="text.gguf",
        cfg_type=None,
        cfg_weights=None,
    )
    with pytest.raises(BackendContractError, match="legacy positional"):
        backend.plan(request)


# --------------------------------------------------------------------------------------
# Mock backend / factory / request validation
# --------------------------------------------------------------------------------------


def test_mock_backend_replays_fixture(tmp_path):
    fixture = _fixture(tmp_path, frames=5, num_samples=1)
    backend = be.MockBackend(fixture_dir=fixture)
    assert backend.capabilities().style == "mock"
    result = backend.generate(_request())
    assert len(result.samples) == 1
    assert result.samples[0].features.shape == (5, 369)
    assert result.command == ["mock-generate"]


def test_mock_backend_num_samples_validation(tmp_path):
    fixture = _fixture(tmp_path, frames=4, num_samples=2)
    backend = be.MockBackend.from_directory(fixture)
    result = backend.generate(_request(num_samples=2))
    assert len(result.samples) == 2
    with pytest.raises(BackendExecutionError, match="fixture provides 2"):
        backend.generate(_request(num_samples=1))


def test_create_backend_factory(tmp_path):
    fixture = _fixture(tmp_path)
    backend = be.create_backend("auto", features=fixture)
    assert isinstance(backend, be.MockBackend)
    backend = be.create_backend("mock", features=fixture)
    assert isinstance(backend, be.MockBackend)
    with pytest.raises(BackendContractError, match="--features"):
        be.create_backend("mock")
    with pytest.raises(BackendContractError, match="unknown backend"):
        be.create_backend("bogus")
    cpp = be.create_backend("cpp", binary=_fake_flag_binary(tmp_path))
    assert isinstance(cpp, be.CppBackend)


def test_generation_request_validation():
    be.GenerationRequest(segments=(("walk.", 10),)).validate()
    with pytest.raises(BackendContractError, match="at least one prompt"):
        be.GenerationRequest().validate()
    with pytest.raises(BackendContractError, match="non-positive"):
        be.GenerationRequest(segments=(("walk.", 0),)).validate()
    with pytest.raises(BackendContractError, match="steps"):
        be.GenerationRequest(segments=(("walk.", 10),), steps=0).validate()
    with pytest.raises(BackendContractError, match="cfg_type"):
        be.GenerationRequest(segments=(("walk.", 10),), cfg_type="bogus").validate()
    with pytest.raises(BackendContractError, match="two weights"):
        be.GenerationRequest(segments=(("walk.", 10),), cfg_type="separated", cfg_weights=(2.0,)).validate()
    with pytest.raises(BackendContractError, match="one weight"):
        be.GenerationRequest(segments=(("walk.", 10),), cfg_type="regular", cfg_weights=(2.0, 2.0)).validate()
    with pytest.raises(BackendContractError, match="not used with cfg_type=nocfg"):
        be.GenerationRequest(segments=(("walk.", 10),), cfg_type="nocfg", cfg_weights=(2.0,)).validate()
    with pytest.raises(BackendContractError, match="embedding-only request needs a frame count"):
        be.GenerationRequest(embedding="motion.f32").validate()

# --------------------------------------------------------------------------------------
# Hybrid CLI (kimodo.cpp-plus T8 surface: positional MOTION.gguf TEXT_BUNDLE + flags)
# --------------------------------------------------------------------------------------

T8_HELP = """usage: kmd-generate MOTION.gguf TEXT_BUNDLE PROMPT.txt FRAMES STEPS SEED OUTPUT_DIR
   or: kmd-generate --server MOTION.gguf TEXT_BUNDLE
   or: kmd-generate MOTION.gguf TEXT_BUNDLE --sequence TRANSITION STEPS SEED OUTPUT_DIR FRAME PROMPT.txt [...]
   or: kmd-generate MOTION.gguf TEXT_BUNDLE --prompt PROMPT.txt --frames N [options]
   or: kmd-generate MOTION.gguf TEXT_BUNDLE --text T1 --text T2 --num-frames N1,N2 \\
          [--num-transition-frames 5] [--constraints C.json] ... --features-out DIR
       (TEXT_BUNDLE may be - for the precomputed-embedding path)

feature generation options:
  --prompt FILE        prompt file; repeatable, one segment prompt per occurrence
  --text STRING        inline prompt; repeatable, one segment prompt per occurrence
  --prompts-file FILE  multi-prompt segments, one prompt per line
  --embedding FILE     4096-value F32 embedding (multi-prompt: same for every segment)
  --multi-prompt       force multi-prompt/segment mode (implied by >1 prompt source)
  --num-transition-frames N   segment blend length, default 5
  --frames N | --num-frames N[,N...]                 single mode: per-sample frame counts;
                                                     multi mode: per-SEGMENT frame counts
  --num-samples N --steps N --seed N
  --cfg-type nocfg|regular|separated
  --cfg-weight W[,W]   --text-cfg W   --constraint-cfg W
  --first-heading-angle RAD
  --constraints FILE   constraints JSON (constraint-conditioned generation)
  --observed FILE --mask FILE [--observed-normalized|--observed-raw]
  --headings-file FILE   per-sample F32 first-heading angles
  --noise-file FILE      deterministic [num_samples,max_frames,motion_dim] F32 noise
  --condition-out DIR    write the normalized observed.f32/mask.f32/meta.json
  --features-out DIR     write features_XX.f32 + meta_XX.json
  --stats-out FILE       write normalization statistics JSON
  --out DIR              write legacy root_positions/local_rotations_xyzw
"""


def _fake_hybrid_binary(tmp_path: Path) -> Path:
    """Fake replicating the real kimodo.cpp-plus T8 binary surface (incl. multi-prompt)."""
    script = textwrap.dedent(
        f"""\
        #!/usr/bin/env python3
        import json, os, sys
        import numpy as np

        HELP = {T8_HELP!r}
        if '--help' in sys.argv or '-h' in sys.argv:
            print(HELP)
            raise SystemExit(2)

        argv = sys.argv[1:]
        assert len(argv) >= 2, argv
        model_path, text_bundle = argv[0], argv[1]
        opts = {{}}
        texts, prompt_files = [], []
        value_flags = ('--features-out', '--out', '--stats-out', '--constraints', '--embedding',
                       '--num-frames', '--num-samples', '--steps', '--seed', '--cfg-type',
                       '--cfg-weight', '--text-cfg', '--constraint-cfg', '--first-heading-angle',
                       '--num-transition-frames', '--frames', '--prompts-file')
        index = 2
        while index < len(argv):
            flag = argv[index]
            if flag == '--text':
                texts.append(argv[index + 1])
                index += 2
            elif flag == '--prompt':
                prompt_files.append(argv[index + 1])
                index += 2
            elif flag == '--multi-prompt':
                opts[flag] = True
                index += 1
            elif flag in value_flags:
                opts[flag] = argv[index + 1]
                index += 2
            else:
                raise SystemExit('unknown option: ' + flag)
        log = os.environ.get('FAKE_ARGV_LOG')
        if log:
            with open(log, 'w', encoding='utf-8') as handle:
                json.dump({{'model': model_path, 'text_bundle': text_bundle, 'opts': opts,
                            'texts': texts, 'prompt_files': prompt_files}}, handle)
        prompts = list(texts) + [open(p, encoding='utf-8').read() for p in prompt_files]
        multi = bool(opts.get('--multi-prompt')) or len(prompts) > 1
        joints = 30
        motion_dim = 9 + 12 * joints
        num_samples = int(opts.get('--num-samples', 1))
        features_out = opts['--features-out']
        os.makedirs(features_out, exist_ok=True)
        if multi:
            segments = [int(v) for v in opts['--num-frames'].split(',')]
            transition = int(opts.get('--num-transition-frames', 5))
            # upstream _multiprompt / C++ sequence output length = sum(segment frames)
            frames = sum(segments)
        else:
            frame_text = opts.get('--frames', opts.get('--num-frames', '1').split(',')[0])
            frames = int(frame_text)
        for sample in range(num_samples):
            suffix = '' if num_samples == 1 else f'_{{sample:02d}}'
            np.zeros((frames, motion_dim), dtype=np.float32).tofile(
                os.path.join(features_out, f'features{{suffix}}.f32'))
            meta = {{'format': 'kimodo-motion-features-v1', 'frames': frames, 'motion_dim': motion_dim,
                    'joints': joints, 'skeleton': 'somaskel30', 'fps': 30.0, 'is_normalized': False,
                    'prompt': prompts[0] if prompts else '', 'seed': int(opts.get('--seed', 0)),
                    'num_samples': num_samples}}
            if multi:
                meta['multi_prompt'] = True
                meta['prompts'] = prompts
                meta['segment_frames'] = segments
                meta['num_transition_frames'] = transition
            with open(os.path.join(features_out, f'meta{{suffix}}.json'), 'w', encoding='utf-8') as handle:
                json.dump(meta, handle)
        print('generated sample(s)')
        """
    )
    return _write_script(tmp_path / "kmd-generate", script)


def test_t8_help_detected_as_positional_flags():
    caps = be.BackendCapabilities.from_help("kmd-generate", T8_HELP)
    assert caps.style == "positional_flags"
    assert caps.supports_features_output
    assert caps.supports_sequence  # legacy positional form still advertised
    assert caps.group_option("prompt") == "--text"          # inline string flag
    assert caps.group_option("prompt_file") == "--prompt"   # file flag
    assert caps.group_option("features_out") == "--features-out"
    assert caps.group_option("steps") == "--steps"
    assert caps.group_option("cfg_type") == "--cfg-type"
    assert caps.group_option("text_cfg") == "--text-cfg"
    assert caps.group_option("constraint_cfg") == "--constraint-cfg"
    assert caps.group_option("first_heading") == "--first-heading-angle"
    assert caps.group_option("num_samples") == "--num-samples"
    assert caps.group_option("embedding") == "--embedding"
    assert caps.supports_multi_prompt
    assert caps.option(*be.OPTION_ALIASES["frames_list"]) == "--num-frames"
    assert caps.option(*be.OPTION_ALIASES["multi_prompt"]) == "--multi-prompt"
    assert caps.is_usable


def test_cpp_backend_positional_flags_generate(tmp_path, monkeypatch):
    fake = _fake_hybrid_binary(tmp_path)
    log = tmp_path / "argv.json"
    monkeypatch.setenv("FAKE_ARGV_LOG", str(log))
    backend = be.CppBackend(fake)
    caps = backend.capabilities()
    assert caps.style == "positional_flags"
    request = _request(
        model_path="motion.gguf",
        text_bundle="text.gguf",
        constraints_path="constraints.json",
        cfg_type="separated",
        cfg_weights=(2.0, 3.0),
        first_heading_angle=0.5,
    )
    result = backend.generate(request)
    assert result.samples[0].features.shape == (12, 369)
    assert result.samples[0].meta["prompt"] == "A person walks forward."
    payload = json.loads(log.read_text())
    assert payload["model"] == "motion.gguf"
    assert payload["text_bundle"] == "text.gguf"
    opts = payload["opts"]
    assert payload["texts"] == ["A person walks forward."]
    assert opts["--frames"] == "12"
    assert opts["--steps"] == "7"
    assert opts["--seed"] == "11"
    assert opts["--constraints"] == "constraints.json"
    assert opts["--cfg-type"] == "separated"
    assert opts["--text-cfg"] == "2"
    assert opts["--constraint-cfg"] == "3"
    assert opts["--first-heading-angle"] == "0.5"
    assert opts["--features-out"]


def test_cpp_backend_positional_flags_multi_sample(tmp_path):
    fake = _fake_hybrid_binary(tmp_path)
    backend = be.CppBackend(fake)
    result = backend.generate(
        _request(model_path="motion.gguf", text_bundle="text.gguf", num_samples=2)
    )
    assert len(result.samples) == 2
    assert [sample.features.shape for sample in result.samples] == [(12, 369), (12, 369)]


def test_cpp_backend_positional_flags_embedding(tmp_path, monkeypatch):
    fake = _fake_hybrid_binary(tmp_path)
    log = tmp_path / "argv.json"
    monkeypatch.setenv("FAKE_ARGV_LOG", str(log))
    embedding = tmp_path / "embedding.f32"
    np.zeros(4096, dtype=np.float32).tofile(embedding)
    backend = be.CppBackend(fake)
    request = _request(
        segments=(),
        frames=12,
        model_path="motion.gguf",
        text_bundle=None,
        embedding=str(embedding),
        cfg_type=None,
        cfg_weights=None,
    )
    plan = backend.plan(request)
    assert plan.argv[1] == "motion.gguf"
    assert plan.argv[2] == "-"  # documented TEXT_BUNDLE sentinel for embedding input
    assert "--embedding" in plan.argv and str(embedding) in plan.argv
    # generating via the embedding route works too (fake writes features)
    result = backend.generate(request)
    assert result.samples[0].features.shape == (12, 369)


def test_cpp_backend_positional_flags_multi_prompt(tmp_path, monkeypatch):
    """T8b multi-prompt surface: repeated --text + per-segment --num-frames (+ --multi-prompt)."""
    fake = _fake_hybrid_binary(tmp_path)
    log = tmp_path / "argv.json"
    monkeypatch.setenv("FAKE_ARGV_LOG", str(log))
    backend = be.CppBackend(fake)
    request = _request(
        segments=(("a person walks.", 10), ("a person jumps.", 12)),
        model_path="motion.gguf",
        text_bundle="text.gguf",
        num_transition_frames=5,
        cfg_type=None,
        cfg_weights=None,
    )
    result = backend.generate(request)
    # stitched sequence length = sum(segment frames) (upstream _multiprompt semantics)
    assert result.samples[0].features.shape == (10 + 12, 369)
    payload = json.loads(log.read_text())
    assert payload["texts"] == ["a person walks.", "a person jumps."]
    opts = payload["opts"]
    assert opts["--num-frames"] == "10,12"
    assert opts["--multi-prompt"] is True
    assert opts["--num-transition-frames"] == "5"
    assert "--frames" not in opts  # single-prompt frame flag is not used in multi mode


def test_cpp_backend_positional_flags_multi_prompt_unsupported(tmp_path):
    """A CLI without the T8b flags must reject multi-prompt with a clear error."""
    fake = _fake_flag_binary(tmp_path)
    backend = be.CppBackend(fake)
    request = _request(
        segments=(("walk.", 10), ("jump.", 10)), model_path="motion.gguf", text_bundle="text.gguf"
    )
    with pytest.raises(BackendContractError, match="multi-prompt"):
        backend.build_command(request)


def test_cpp_backend_positional_flags_errors(tmp_path):
    fake = _fake_hybrid_binary(tmp_path)
    backend = be.CppBackend(fake)
    # motion GGUF is positional -> required
    with pytest.raises(BackendContractError, match="first positional argument"):
        backend.build_command(_request(segments=(("walk.", 12),), model_path=None))
    # text route needs the second positional text bundle
    with pytest.raises(BackendContractError, match="second positional argument"):
        backend.build_command(_request(segments=(("walk.", 12),), model_path="motion.gguf", text_bundle=None))



# --------------------------------------------------------------------------------------
# audit regression tests: M-15..M-19, L-061..L-064, L-066, L-068, L-070, L-072, L-073,
# L-075, L-076
# --------------------------------------------------------------------------------------


def test_find_features_files_multi_prefers_numbered_and_warns_residual(tmp_path):
    directory = tmp_path / "mixed"
    directory.mkdir()
    (directory / "features.f32").write_bytes(b"\x00" * 16)
    for index in (0, 1):
        (directory / f"features_{index:02d}.f32").write_bytes(b"\x00" * 16)
    with pytest.warns(UserWarning, match="residual single-sample"):
        found = be.find_features_files(directory, num_samples=2)
    assert [path.name for path in found] == ["features_00.f32", "features_01.f32"]
    assert be.find_features_files(directory, num_samples=1) == [directory / "features.f32"]


def test_load_features_dir_reports_residual_output_directory(tmp_path):
    fixture = _fixture(tmp_path, frames=7, num_samples=1)
    with pytest.raises(FeatureFormatError, match="reused --cpp-output-dir") as info:
        be.load_features_dir(fixture, num_samples=2)
    assert "C++ CLI should write" not in str(info.value)


def test_cpp_backend_reused_output_directory_cleans_stale_feature_files(tmp_path):
    fake = _fake_flag_binary(tmp_path)
    output_dir = tmp_path / "reuse"
    backend = be.CppBackend(fake)
    first = backend.generate(
        _request(
            model_path="motion.gguf",
            text_bundle="text.gguf",
            num_samples=1,
            output_dir=str(output_dir),
            keep_output=True,
        )
    )
    assert len(first.samples) == 1
    assert (output_dir / "features.f32").is_file()
    unrelated = output_dir / "user_note.txt"
    unrelated.write_text("keep", encoding="utf-8")
    (output_dir / "features_99.f32").write_bytes(b"\x00" * 8)
    (output_dir / "meta_99.json").write_text("{}", encoding="utf-8")
    second = backend.generate(
        _request(
            model_path="motion.gguf",
            text_bundle="text.gguf",
            num_samples=2,
            output_dir=str(output_dir),
            keep_output=True,
        )
    )
    assert len(second.samples) == 2
    assert [sample.features.shape for sample in second.samples] == [(12, 369), (12, 369)]
    assert not (output_dir / "features.f32").exists()
    assert not (output_dir / "features_99.f32").exists()
    assert not (output_dir / "meta_99.json").exists()
    assert unrelated.is_file()


def test_template_binary_placeholder_resolved_from_env(tmp_path):
    fake = _fake_template_binary(tmp_path)
    template = "{binary} --write-features {features_out} --my-frames {frames}"
    backend = be.CppBackend(None, command_template=template, env={"KIMODO_PLUS_CPP": str(fake)})
    plan = backend.plan(_request())
    assert plan.argv[0] == str(fake)
    result = backend.generate(_request())
    assert result.samples[0].features.shape == (12, 369)


def test_template_without_executable_name_is_rejected(tmp_path):
    fake = _fake_template_binary(tmp_path)
    backend = be.CppBackend(fake, command_template="--write-features {features_out} --my-frames {frames}")
    with pytest.raises(BackendContractError, match="without an executable name"):
        backend.plan(_request())


def test_cpp_backend_timeout_uses_backend_default_and_request_override(tmp_path):
    fake = _fake_flag_binary(tmp_path)
    recorded = []
    real_run = __import__("subprocess").run

    def recording_runner(argv, **kwargs):
        recorded.append(kwargs.get("timeout"))
        return real_run(argv, **kwargs)

    backend = be.CppBackend(fake, timeout=7, runner=recording_runner)
    default_request = _request(model_path="motion.gguf", text_bundle="text.gguf")
    assert default_request.timeout is None
    backend.generate(default_request)
    assert recorded[0] == 60  # --help probe
    assert recorded[-1] == 7
    backend.generate(
        _request(model_path="motion.gguf", text_bundle="text.gguf", timeout=3)
    )
    assert recorded[-1] == 3


def test_cpp_backend_timeout_error_reports_resolved_timeout(tmp_path):
    fake = _fake_flag_binary(tmp_path)
    real_run = __import__("subprocess").run

    def timeout_runner(argv, **kwargs):
        if "--help" in argv:
            return real_run(argv, **kwargs)
        raise __import__("subprocess").TimeoutExpired(argv, kwargs.get("timeout"))

    backend = be.CppBackend(fake, timeout=7, runner=timeout_runner)
    with pytest.raises(BackendExecutionError, match="timed out after 7"):
        backend.generate(_request(model_path="motion.gguf", text_bundle="text.gguf"))
    backend = be.CppBackend(fake, timeout=7, runner=timeout_runner)
    with pytest.raises(BackendExecutionError, match="timed out after 3"):
        backend.generate(
            _request(model_path="motion.gguf", text_bundle="text.gguf", timeout=3)
        )


def test_create_backend_forwards_timeout(tmp_path):
    fake = _fake_flag_binary(tmp_path)
    backend = be.create_backend("cpp", binary=fake, timeout=9)
    assert isinstance(backend, be.CppBackend) and backend._timeout == 9


def test_discover_binary_dir_before_path_and_uses_environment(tmp_path):
    path_dir = tmp_path / "path-bin"
    environment_dir = tmp_path / "env-bin"
    for directory in (path_dir, environment_dir):
        directory.mkdir()
        script = directory / "kmd-generate"
        script.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        script.chmod(0o755)
    environment = {"PATH": str(path_dir), "KIMODO_PLUS_CPP_DIR": str(environment_dir)}
    assert be.discover_binary(env=environment) == environment_dir / "kmd-generate"
    assert be.discover_binary(env={"PATH": str(path_dir)}) == path_dir / "kmd-generate"


def test_default_binary_search_dirs_accepts_injected_environment(tmp_path, monkeypatch):
    injected = tmp_path / "injected"
    injected.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.setenv("KIMODO_PLUS_CPP_SEARCH_DIRS", str(other))
    dirs = be.default_binary_search_dirs({"KIMODO_PLUS_CPP_SEARCH_DIRS": str(injected)})
    assert injected.resolve() in dirs
    assert other.resolve() not in dirs


def test_extra_backend_frames_argument_suppresses_generated_frames_flag(tmp_path):
    fake = _fake_hybrid_binary(tmp_path)
    backend = be.CppBackend(fake)
    request = _request(
        model_path="motion.gguf",
        text_bundle="text.gguf",
        extra_args=("--num-frames", "8,10"),
    )
    plan = backend.plan(request)
    assert "--frames" not in plan.argv
    assert plan.argv.count("--num-frames") == 1
    assert plan.argv[plan.argv.index("--num-frames") + 1] == "8,10"


def _capability_backend(tmp_path, help_text):
    backend = be.CppBackend(tmp_path / "kmd-generate")
    backend._resolved_binary = tmp_path / "kmd-generate"
    backend._caps = be.BackendCapabilities.from_help(backend._resolved_binary, help_text)
    return backend


def test_cfg_weight_space_separated_cli_gets_two_tokens(tmp_path):
    help_text = (
        "usage: kmd-generate --gguf M --text T --frames N --steps N --seed N --cfg-type T "
        "--cfg-weight W [W ...] --features-out DIR --meta-out FILE"
    )
    backend = _capability_backend(tmp_path, help_text)
    caps = backend.capabilities()
    assert caps.is_cfg_weight_multi_token is True
    plan = backend.plan(
        _request(
            model_path="motion.gguf",
            text_bundle="text.gguf",
            cfg_type="separated",
            cfg_weights=(2.0, 3.0),
        )
    )
    index = plan.argv.index("--cfg-weight")
    assert plan.argv[index + 1 : index + 3] == ["2", "3"]
    assert "2,3" not in plan.argv


def test_cfg_weight_comma_cli_keeps_single_token(tmp_path):
    help_text = (
        "usage: kmd-generate --gguf M --text T --frames N --steps N --seed N --cfg-type T "
        "--cfg-weight W[,W] --features-out DIR --meta-out FILE"
    )
    backend = _capability_backend(tmp_path, help_text)
    caps = backend.capabilities()
    assert caps.is_cfg_weight_multi_token is False
    plan = backend.plan(
        _request(
            model_path="motion.gguf",
            text_bundle="text.gguf",
            cfg_type="separated",
            cfg_weights=(2.0, 3.0),
        )
    )
    index = plan.argv.index("--cfg-weight")
    assert plan.argv[index + 1] == "2,3"


def test_inferred_regular_cfg_from_single_weight_uses_one_value(tmp_path):
    help_text = (
        "usage: kmd-generate --gguf M --text T --frames N --steps N --seed N "
        "--cfg-weight W[,W] --features-out DIR --meta-out FILE"
    )
    backend = _capability_backend(tmp_path, help_text)
    plan = backend.plan(
        _request(
            model_path="motion.gguf",
            text_bundle="text.gguf",
            cfg_type=None,
            cfg_weights=(2.5,),
        )
    )
    index = plan.argv.index("--cfg-weight")
    assert plan.argv[index + 1] == "2.5"


def test_regular_cfg_split_flags_send_both_matching_weights(tmp_path):
    help_text = (
        "usage: kmd-generate --gguf M --text T --frames N --steps N --seed N --cfg-type T "
        "--text-cfg W --constraint-cfg W --features-out DIR --meta-out FILE"
    )
    backend = _capability_backend(tmp_path, help_text)
    plan = backend.plan(
        _request(
            model_path="motion.gguf",
            text_bundle="text.gguf",
            cfg_type="regular",
            cfg_weights=(2.5,),
        )
    )
    assert plan.argv[plan.argv.index("--text-cfg") + 1] == "2.5"
    assert plan.argv[plan.argv.index("--constraint-cfg") + 1] == "2.5"


def test_load_features_dir_rejects_motion_dim_inconsistent_with_joints(tmp_path):
    directory = tmp_path / "bad_dim"
    directory.mkdir()
    np.zeros((4, 370), dtype=np.float32).tofile(directory / "features.f32")
    (directory / "meta.json").write_text(
        json.dumps(
            {
                "frames": 4,
                "motion_dim": 370,
                "joints": 30,
                "skeleton": "somaskel30",
                "fps": 30.0,
                "is_normalized": False,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(FeatureFormatError, match=r"motion_dim=370 does not match 9 \+ 12 \* joints=369"):
        be.load_features_dir(directory)
    no_joints = tmp_path / "bad_dim_no_joints"
    no_joints.mkdir()
    np.zeros((4, 370), dtype=np.float32).tofile(no_joints / "features.f32")
    (no_joints / "meta.json").write_text(
        json.dumps({"frames": 4, "motion_dim": 370, "fps": 30.0, "is_normalized": False}),
        encoding="utf-8",
    )
    with pytest.raises(FeatureFormatError, match=r"motion_dim=370 does not match 9 \+ 12 \* joints=369"):
        be.load_features_dir(no_joints, expected_skeleton="soma30")


def test_generation_request_validation_matches_cpp_boundaries(tmp_path):
    base = dict(segments=(("walk.", 10),), steps=7, seed=1)
    good_embedding = tmp_path / "embedding.f32"
    np.zeros(4096, dtype=np.float32).tofile(good_embedding)
    be.GenerationRequest(**base).validate()
    be.GenerationRequest(segments=(), frames=5, embedding=str(good_embedding)).validate()
    invalid = [
        ({"segments": (("walk.", 10001),)}, "1..10000"),
        ({"segments": (("walk.", 10),), "steps": 1001}, "1..1000"),
        ({"segments": (("walk.", 10),), "num_samples": 257}, "1..256"),
        ({"segments": (("walk.", 10),), "num_transition_frames": 61}, "0..60"),
        ({"segments": (("walk.", 10), ("jump.", 10)), "num_transition_frames": 0}, "1..60 for multi-prompt"),
        ({"segments": (("walk.", 10), ("jump.", 1)), "num_transition_frames": 5}, "2..10000"),
        ({"segments": (("walk.", 6), ("jump.", 10)), "num_transition_frames": 7}, "shorter than"),
        ({"segments": (("walk.", 10),), "cfg_type": "regular"}, "requires cfg_weights"),
        ({"segments": (("walk.", 10),), "cfg_type": "separated"}, "requires cfg_weights"),
        ({"segments": (("walk.", 10),), "cfg_type": "regular", "cfg_weights": (float("nan"),)}, "finite"),
        ({"segments": (("walk.", 10),), "first_heading_angle": float("inf")}, "finite"),
    ]
    for overrides, match in invalid:
        values = dict(base)
        values.update(overrides)
        with pytest.raises(BackendContractError, match=match):
            be.GenerationRequest(**values).validate()
    small_embedding = tmp_path / "small.f32"
    np.zeros(16, dtype=np.float32).tofile(small_embedding)
    with pytest.raises(BackendContractError, match="4096 float32"):
        be.GenerationRequest(segments=(), frames=5, embedding=str(small_embedding)).validate()
    nonfinite_embedding = tmp_path / "nonfinite.f32"
    values = np.zeros(4096, dtype=np.float32)
    values[0] = np.nan
    values.tofile(nonfinite_embedding)
    with pytest.raises(BackendContractError, match="4096 finite float32"):
        be.GenerationRequest(segments=(), frames=5, embedding=str(nonfinite_embedding)).validate()


def test_meta_candidates_do_not_walk_to_parent_directory(tmp_path):
    nested = tmp_path / "outer" / "inner"
    nested.mkdir(parents=True)
    parent_meta = tmp_path / "outer" / "meta.json"
    parent_meta.write_text("{}", encoding="utf-8")
    features_path = nested / "features.f32"
    np.zeros((4, 369), dtype=np.float32).tofile(features_path)
    assert parent_meta not in be._meta_candidates(features_path)
    assert nested / "meta.json" in be._meta_candidates(features_path)
    with pytest.warns(UserWarning, match="reconstructed"):
        samples = be.load_features_dir(nested, expected_skeleton="soma30")
    assert samples[0].meta["_meta_source"] == "synthesized"


def test_create_backend_env_features_and_cpp_conflict(tmp_path):
    fixture = _fixture(tmp_path)
    backend = be.create_backend("mock", env={"KIMODO_PLUS_FEATURES": str(fixture)})
    assert isinstance(backend, be.MockBackend)
    assert isinstance(be.create_backend("auto", env={"KIMODO_PLUS_FEATURES": str(fixture)}), be.MockBackend)
    with pytest.raises(BackendContractError, match="cannot be combined"):
        be.create_backend("cpp", features=fixture)
    with pytest.raises(BackendContractError, match="cannot be combined"):
        be.create_backend("cpp", env={"KIMODO_PLUS_FEATURES": str(fixture)})


def test_template_environment_variable_is_used(tmp_path):
    fake = _fake_template_binary(tmp_path)
    template = "{binary} --write-features {features_out} --my-frames {frames}"
    backend = be.create_backend(
        "cpp", binary=fake, env={"KIMODO_PLUS_CPP_TEMPLATE": template}
    )
    assert isinstance(backend, be.CppBackend)
    assert backend._command_template == template
    result = backend.generate(_request())
    assert result.samples[0].features.shape == (12, 369)
    direct = be.CppBackend(fake, env={"KIMODO_PLUS_CPP_TEMPLATE": template})
    assert direct._command_template == template
