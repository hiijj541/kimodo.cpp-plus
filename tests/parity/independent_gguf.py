#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent minimal GGUF reader used to cross-check motion statistics (M-27).

The C++ parity checks compare `--condition-out` output against upstream
references using normalization statistics taken from the model file.  Reading
those statistics only from the C++ CLI's own meta.json is circular: a bug in
the C++ GGUF stats reader would move both sides together.  This module parses
the GGUF container directly in Python, independently of the C++ implementation,
and returns the six `stats.*` tensors for bitwise comparison with the meta.json
values written by the production binary.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

GGUF_MAGIC = b"GGUF"
MAX_COUNT = 10_000_000

_SCALAR_FORMATS = {
    0: "<B",  # UINT8
    1: "<b",  # INT8
    2: "<H",  # UINT16
    3: "<h",  # INT16
    4: "<I",  # UINT32
    5: "<i",  # INT32
    6: "<f",  # FLOAT32
    7: "<?",  # BOOL
    10: "<Q",  # UINT64
    11: "<q",  # INT64
    12: "<d",  # FLOAT64
}


class GgufFormatError(ValueError):
    """Raised when a file is not a valid container this reader understands."""


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    contents = stream.read(size)
    if len(contents) != size:
        raise GgufFormatError(f"truncated GGUF payload (needed {size} bytes, got {len(contents)})")
    return contents


def _read_string(stream: BinaryIO) -> str:
    length = struct.unpack("<Q", _read_exact(stream, 8))[0]
    if length > 16 * 1024 * 1024:
        raise GgufFormatError("GGUF string exceeds the safety limit")
    return _read_exact(stream, length).decode("utf-8", errors="replace")


def _read_value(stream: BinaryIO, value_type: int) -> Any:
    if value_type == 8:
        return _read_string(stream)
    if value_type == 9:
        element_type, count = struct.unpack("<IQ", _read_exact(stream, 12))
        if count > MAX_COUNT:
            raise GgufFormatError("GGUF array exceeds the safety limit")
        return [_read_value(stream, element_type) for _ in range(count)]
    scalar_format = _SCALAR_FORMATS.get(value_type)
    if scalar_format is None:
        raise GgufFormatError(f"unsupported GGUF metadata type {value_type}")
    return struct.unpack(scalar_format, _read_exact(stream, struct.calcsize(scalar_format)))[0]


def read_gguf_contents(path: str | Path) -> dict[str, Any]:
    """Parse metadata and tensor descriptors from a GGUF v2/v3 container."""
    with Path(path).open("rb") as stream:
        magic = _read_exact(stream, 4)
        if magic != GGUF_MAGIC:
            raise GgufFormatError(f"not a GGUF file: magic={magic!r}")
        version = struct.unpack("<I", _read_exact(stream, 4))[0]
        if version not in (2, 3):
            raise GgufFormatError(f"unsupported GGUF version {version}")
        tensor_count, metadata_count = struct.unpack("<QQ", _read_exact(stream, 16))
        if tensor_count > MAX_COUNT or metadata_count > MAX_COUNT:
            raise GgufFormatError("GGUF count exceeds the safety limit")
        metadata: dict[str, Any] = {}
        for _ in range(metadata_count):
            key = _read_string(stream)
            value_type = struct.unpack("<I", _read_exact(stream, 4))[0]
            metadata[key] = _read_value(stream, value_type)
        tensors: dict[str, dict[str, Any]] = {}
        for _ in range(tensor_count):
            name = _read_string(stream)
            dimension_count = struct.unpack("<I", _read_exact(stream, 4))[0]
            dimensions = [
                struct.unpack("<Q", _read_exact(stream, 8))[0] for _ in range(dimension_count)
            ]
            tensor_type, offset = struct.unpack("<IQ", _read_exact(stream, 12))
            tensors[name] = {
                "dimensions": dimensions,
                "type": tensor_type,
                "offset": offset,
            }
        alignment = int(metadata.get("general.alignment", 32))
        if alignment <= 0 or alignment & (alignment - 1):
            raise GgufFormatError(f"invalid GGUF alignment {alignment}")
        directory_end = stream.tell()
        tensor_start = (directory_end + alignment - 1) // alignment * alignment
    return {
        "version": version,
        "metadata": metadata,
        "tensors": tensors,
        "tensor_start": tensor_start,
    }


def read_f32_tensor(path: str | Path, tensor_name: str) -> np.ndarray:
    """Read one F32 tensor by name from the GGUF container."""
    contents = read_gguf_contents(path)
    descriptor = contents["tensors"].get(tensor_name)
    if descriptor is None:
        raise GgufFormatError(f"missing GGUF tensor {tensor_name}")
    if descriptor["type"] != 0:
        raise GgufFormatError(f"GGUF tensor {tensor_name} is not F32 (type={descriptor['type']})")
    count = 1
    for extent in descriptor["dimensions"]:
        count *= int(extent)
    position = contents["tensor_start"] + int(descriptor["offset"])
    with Path(path).open("rb") as stream:
        stream.seek(position)
        raw = _read_exact(stream, count * 4)
    values = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
    return values


def read_model_statistics(path: str | Path) -> dict[str, Any]:
    """Return the six motion-statistics tensors plus model identity metadata."""
    contents = read_gguf_contents(path)
    metadata = contents["metadata"]
    records: dict[str, Any] = {
        "skeleton": metadata.get("kimodo.skeleton"),
        "motion_dim": int(metadata.get("kimodo.motion_dim", -1)),
        "body_dim": int(metadata.get("kimodo.body_dim", -1)),
        "global_root_dim": int(metadata.get("kimodo.global_root_dim", -1)),
    }
    expected_tensors = {
        "stats.global_root.mean": records["global_root_dim"],
        "stats.global_root.std": records["global_root_dim"],
        "stats.local_root.mean": int(metadata.get("kimodo.local_root_dim", -1)),
        "stats.local_root.std": int(metadata.get("kimodo.local_root_dim", -1)),
        "stats.body.mean": records["body_dim"],
        "stats.body.std": records["body_dim"],
    }
    for name, expected_count in expected_tensors.items():
        descriptor = contents["tensors"].get(name)
        if descriptor is None:
            raise GgufFormatError(f"missing GGUF tensor {name}")
        if descriptor["dimensions"] != [expected_count]:
            raise GgufFormatError(
                f"GGUF tensor {name} shape {descriptor['dimensions']} != [{expected_count}]"
            )
        values = read_f32_tensor(path, name)
        if values.size != expected_count:
            raise GgufFormatError(f"GGUF tensor {name} size mismatch")
        records[name] = values
    return records


def statistics_as_meta(records: dict[str, Any]) -> dict[str, Any]:
    """Convert parsed tensors to the CLI meta.json stats object layout."""

    def _values(name: str) -> list[float]:
        return [float(value) for value in np.asarray(records[name], dtype=np.float32).tolist()]

    return {
        "global_root": {
            "mean": _values("stats.global_root.mean"),
            "std": _values("stats.global_root.std"),
        },
        "local_root": {
            "mean": _values("stats.local_root.mean"),
            "std": _values("stats.local_root.std"),
        },
        "body": {
            "mean": _values("stats.body.mean"),
            "std": _values("stats.body.std"),
        },
    }


def compare_with_meta(records: dict[str, Any], meta: dict[str, Any]) -> list[str]:
    """Bitwise-compare independently parsed statistics with a CLI meta block."""
    problems: list[str] = []
    meta_stats = meta.get("stats")
    if not isinstance(meta_stats, dict):
        return ["CLI meta.json has no stats block"]
    for group in ("global_root", "local_root", "body"):
        for statistic_name in ("mean", "std"):
            tensor_name = f"stats.{group}.{statistic_name}"
            parsed = np.asarray(records[tensor_name], dtype=np.float32)
            try:
                reported = np.asarray(meta_stats[group][statistic_name], dtype=np.float32)
            except Exception:  # noqa: BLE001
                problems.append(f"meta.json stats.{group}.{statistic_name} is missing or malformed")
                continue
            if parsed.shape != reported.shape:
                problems.append(
                    f"meta.json stats.{group}.{statistic_name} shape {reported.shape} != GGUF {parsed.shape}"
                )
            elif not np.array_equal(parsed.view(np.uint32), reported.view(np.uint32)):
                difference = float(np.max(np.abs(parsed.astype(np.float64) - reported.astype(np.float64))))
                problems.append(
                    f"meta.json stats.{group}.{statistic_name} differs from the independently "
                    f"parsed GGUF tensor (max_abs={difference:.3e})"
                )
    return problems
