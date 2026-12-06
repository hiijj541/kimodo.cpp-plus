# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimodo: motion representation, post-processing and export utilities.

Upstream ``kimodo/__init__.py`` re-exports the model/LLM API (``load_model``,
``AVAILABLE_MODELS``, ``DEFAULT_MODEL``) and therefore pulls in the heavy
``kimodo.model`` package. The model package is intentionally **not** vendored here
(it is not part of the post-processing/export stack), so this module is kept
minimal instead; import the submodules explicitly, e.g.::

    from kimodo.skeleton import build_skeleton, SOMASkeleton30, SOMASkeleton77
    from kimodo.motion_rep import KimodoMotionRep
    from kimodo.constraints import load_constraints_lst
    from kimodo.exports import save_kimodo_npz

See ``repo/docs/PARITY_VENDOR_LOG.md`` for the vendoring change log.
"""

__all__: list[str] = []
