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

__version__ = "0.1.0"

__all__ = ["__version__"]
