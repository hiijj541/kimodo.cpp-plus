# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""kimodo.cpp-plus Python bridge: C++ sampler features -> upstream-equivalent motion.

The C++ side implements only the constraint-conditioned diffusion sampler and emits
**unnormalized** motion-representation features ([T, D] float32 + meta.json,
D = 9 + 12*J).  This package turns those features into the exact motion the upstream
Python stack (nv-tlabs/kimodo, Apache-2.0, vendored under python/kimodo/) produces:

    features -> KimodoMotionRep.inverse -> post_process_motion -> SOMA 30->77 -> exports

Nothing in kimodo_plus re-implements upstream math; it only orchestrates the
vendored modules and provides the subprocess bridge plus the user-facing CLIs.

CLIs
----
- `python -m kimodo_plus.generate` (console script `kimodo-plus-generate`):
  mirrors upstream `kimodo/scripts/generate.py` parameters.
- `python -m kimodo_plus.convert` (console script `kimodo-plus-convert`):
  mirrors upstream `kimodo/scripts/motion_convert.py` (delegates entirely).

Library
-------
- `kimodo_plus.backend` -- CppBackend subprocess adapter + MockBackend fixtures.
- `kimodo_plus.skeleton` -- vendored skeletons / KimodoMotionRep / stats helpers.
- `kimodo_plus.motion` -- inverse -> postprocess -> 30->77 -> export pipeline.
- `kimodo_plus.models` -- model-name registry + local GGUF discovery.

See `python/README_BRIDGE.md` for the architecture, CLI usage and the C++ CLI
contract expected by this bridge.
"""

import sys as _sys
import types as _types

__version__ = "0.1.0"

__all__ = ["__version__"]


def _parse_torch_version(raw: object) -> tuple[int, int] | None:
    """Parse the leading ``major.minor`` components of a torch version string."""
    try:
        core = str(raw).split("+", 1)[0]
        parts = core.split(".")
        if len(parts) < 2 or not parts[0].isdigit():
            return None
        minor_digits = ""
        for char in parts[1]:
            if char.isdigit():
                minor_digits += char
            else:
                break
        if not minor_digits:
            return None
        return int(parts[0]), int(minor_digits)
    except Exception:  # noqa: BLE001 - version probing must never break import
        return None


def _detect_torch_version() -> tuple[int, int] | None:
    """Detect torch's version without importing torch when it is not loaded yet."""
    torch_module = _sys.modules.get("torch")
    if torch_module is not None:
        raw = getattr(torch_module, "__version__", None)
        if raw is not None:
            return _parse_torch_version(raw)
    # Fast path: PyTorch ships a generated torch/version.py next to
    # torch/__init__.py.  Reading it avoids importing torch or paying the
    # importlib.metadata startup cost when kimodo_plus is imported first.
    try:
        import importlib.util
        import os

        spec = importlib.util.find_spec("torch")
        origin = getattr(spec, "origin", None) if spec is not None else None
        if origin:
            version_path = os.path.join(os.path.dirname(origin), "version.py")
            with open(version_path, "r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.startswith("__version__"):
                        continue
                    _, sep, value = line.partition("=")
                    if not sep:
                        break
                    raw = value.strip()
                    if len(raw) >= 2 and raw[0] in "'\"" and raw[-1] == raw[0]:
                        raw = raw[1:-1]
                    parsed = _parse_torch_version(raw)
                    if parsed is not None:
                        return parsed
                    break
    except Exception:  # noqa: BLE001 - fall through to package metadata
        pass
    try:
        import importlib.metadata

        return _parse_torch_version(importlib.metadata.version("torch"))
    except Exception:  # noqa: BLE001 - torch may be absent or have no metadata
        return None


def _install_einops_torch_stub() -> None:
    """Skip einops' import-time torch._dynamo registration on torch 2.0-2.7.

    einops 0.8.x imports ``einops._torch_specific`` the first time a torch
    tensor reaches an einops operation.  That module runs
    ``allow_ops_in_compiled_graph()`` at import time, which for torch >= 2.0
    and < 2.8 imports ``torch._dynamo`` (and through it ``torch.onnx`` and
    optional heavy dependencies).  The bridge only uses eager einops math, so
    pre-registering a minimal stub for ``einops._torch_specific`` avoids the
    cold-start cost without changing any tensor computation.  torch >= 2.8 and
    torch < 2.0 do not perform that registration, and environments without
    torch or einops are left untouched.
    """
    if "einops._torch_specific" in _sys.modules:
        return
    if "einops" not in _sys.modules:
        try:
            import importlib.util

            if importlib.util.find_spec("einops") is None:
                return
        except Exception:  # noqa: BLE001 - broken/absent einops must not break import
            return
    version = _detect_torch_version()
    if version is None or not (version[0] == 2 and version[1] < 8):
        return
    stub = _types.ModuleType("einops._torch_specific")
    stub.__doc__ = (
        "Minimal kimodo_plus stub for einops._torch_specific: skips torch._dynamo "
        "registration while leaving eager torch operations unchanged."
    )
    stub.allow_ops_in_compiled_graph = lambda: None
    stub.apply_for_scriptable_torch = None
    stub._ops_were_registered_in_torchdynamo = False
    _sys.modules["einops._torch_specific"] = stub


_install_einops_torch_stub()
