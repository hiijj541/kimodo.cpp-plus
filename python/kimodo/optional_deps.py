# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Runtime capability checks for optional dependencies of the vendored stack.

The upstream post-processing entry point (kimodo.postprocess.post_process_motion)
requires the separately-installed C++ extension package 'motion_correction'. This
helper lets the bridge layer (kimodo_plus) branch without importing the extension.
"""


def motion_correction_available() -> bool:
    """Return True when the optional motion_correction extension is importable."""
    try:
        import motion_correction  # noqa: F401
        import motion_correction.motion_postprocess  # noqa: F401
    except (ImportError, OSError):
        return False
    return True
