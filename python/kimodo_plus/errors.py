# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exception hierarchy for the kimodo.cpp-plus Python bridge (T7).

The bridge layer sits between the C++ sampler (which emits unnormalized
motion-representation features) and the vendored upstream Python
post-processing / export stack.  Every failure mode that a user or a caller can
act on gets a dedicated exception type so the CLIs can print one clear line
instead of a traceback:

* :class:`BridgeError` -- base class (catch this to handle any bridge failure).
* :class:`BackendDiscoveryError` -- the C++ executable could not be located.
* :class:`BackendContractError` -- the C++ executable exists but does not expose
  the flags/behaviour the bridge requires (e.g. no `--features-out`).
* :class:`BackendExecutionError` -- the C++ executable ran and failed, or wrote
  no output files.
* :class:`FeatureFormatError` -- a features/meta file is missing, malformed, or
  inconsistent with the requested skeleton/frames.
* :class:`ModelResolutionError` -- `--model` name is unknown/ambiguous.
* :class:`ArtifactDiscoveryError` -- no local GGUF (motion model / text bundle)
  matching the requested model could be found.
"""

from __future__ import annotations


class BridgeError(Exception):
    """Base class for all kimodo_plus bridge errors."""


class BackendDiscoveryError(BridgeError):
    """The C++ generation executable could not be found."""


class BackendContractError(BridgeError):
    """The C++ executable does not implement the required CLI contract."""


class BackendExecutionError(BridgeError):
    """The C++ executable failed (non-zero exit) or produced no usable output."""


class FeatureFormatError(BridgeError):
    """A motion-features file (features.f32 / meta.json) is missing or malformed."""


class ModelResolutionError(BridgeError):
    """A model name could not be resolved to a known Kimodo model."""


class ArtifactDiscoveryError(BridgeError):
    """Local GGUF model files could not be discovered."""
