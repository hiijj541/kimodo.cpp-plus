# SPDX-FileCopyrightText: Copyright (c) 2026 LocalAI authors.
# SPDX-License-Identifier: Apache-2.0
"""Compatible eager/TorchScript implementation for einops' torch-specific hook.

Imported lazily by :mod:`kimodo_plus` only when the einops stub is active and
``apply_for_scriptable_torch`` is actually requested (for example by
``einops.layers.torch.Rearrange``/``Reduce``).  It mirrors the pure-tensor
semantics of ``einops._torch_specific.apply_for_scriptable_torch`` without
importing ``torch._dynamo`` or ``torch.onnx``.

Behaviour-compatible reimplementation of ``einops._torch_specific`` (einops,
MIT License, Copyright (c) 2018-2024 Alex Rogozhnikov and contributors); only
the tensor-transform operations needed for scriptable torch layers are kept.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
from einops.einops import TransformRecipe, _reconstruct_from_shape_uncached


class TorchJitBackend:
    """Static eager operations mirroring einops' TorchScript-compatible backend."""

    @staticmethod
    def reduce(x: torch.Tensor, operation: str, reduced_axes: List[int]):
        if operation == "min":
            return x.amin(dim=reduced_axes)
        elif operation == "max":
            return x.amax(dim=reduced_axes)
        elif operation == "sum":
            return x.sum(dim=reduced_axes)
        elif operation == "mean":
            return x.mean(dim=reduced_axes)
        elif operation == "prod":
            for i in sorted(reduced_axes)[::-1]:
                x = x.prod(dim=i)
            return x
        else:
            raise NotImplementedError("Unknown reduction ", operation)

    @staticmethod
    def transpose(x: torch.Tensor, axes: List[int]):
        return x.permute(axes)

    @staticmethod
    def stack_on_zeroth_dimension(tensors: List[torch.Tensor]):
        return torch.stack(tensors)

    @staticmethod
    def tile(x: torch.Tensor, repeats: List[int]):
        return x.repeat(repeats)

    @staticmethod
    def add_axes(x: torch.Tensor, n_axes: int, pos2len: Dict[int, int]):
        repeats = [-1] * n_axes
        for axis_position, axis_length in pos2len.items():
            x = torch.unsqueeze(x, axis_position)
            repeats[axis_position] = axis_length
        return x.expand(repeats)

    @staticmethod
    def is_float_type(x: torch.Tensor):
        return x.dtype in [torch.float16, torch.float32, torch.float64, torch.bfloat16]

    @staticmethod
    def shape(x: torch.Tensor):
        return x.shape

    @staticmethod
    def reshape(x: torch.Tensor, shape: List[int]):
        return x.reshape(shape)


def apply_for_scriptable_torch(
    recipe: TransformRecipe,
    tensor: torch.Tensor,
    reduction_type: str,
    axes_dims: List[Tuple[str, int]],
) -> torch.Tensor:
    """Apply an einops recipe with scriptable torch ops (no torch._dynamo import)."""
    backend = TorchJitBackend
    (
        init_shapes,
        axes_reordering,
        reduced_axes,
        added_axes,
        final_shapes,
        n_axes_w_added,
    ) = _reconstruct_from_shape_uncached(recipe, backend.shape(tensor), axes_dims=axes_dims)
    if init_shapes is not None:
        tensor = backend.reshape(tensor, init_shapes)
    if axes_reordering is not None:
        tensor = backend.transpose(tensor, axes_reordering)
    if len(reduced_axes) > 0:
        tensor = backend.reduce(tensor, operation=reduction_type, reduced_axes=reduced_axes)
    if len(added_axes) > 0:
        tensor = backend.add_axes(tensor, n_axes=n_axes_w_added, pos2len=added_axes)
    if final_shapes is not None:
        tensor = backend.reshape(tensor, final_shapes)
    return tensor
