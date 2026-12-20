# SPDX-FileCopyrightText: Copyright (c) 2026 LocalAI authors.
# SPDX-License-Identifier: Apache-2.0
"""Safe deserialization helpers for user-supplied motion files and tensor assets.

Security policy (audit P1-6)
-----------------------------
NumPy ``.npz``/``.npy`` files may contain object-dtype arrays.  Reading such an
array requires ``allow_pickle=True`` and executes arbitrary Python code via the
pickle ``__reduce__`` protocol.  Motion/AMASS NPZ files supplied by CLI users
are therefore **always** opened with ``allow_pickle=False`` by default:

* :func:`open_safe_npz` inspects the ZIP member headers of an ``.npz`` without
  unpickling anything and rejects any object-dtype member with a clear
  :class:`UnsafeDeserializationError` before an array is loaded.
* :func:`load_npy_array` opens ``.npy`` files with ``allow_pickle=False``.
* :func:`load_torch_weights` calls ``torch.load(..., weights_only=True)`` so
  only tensor weights (and safe container types) can be loaded, not arbitrary
  pickle globals.

The only escape hatch for legacy trusted files containing object arrays is the
explicit environment variable :data:`ALLOW_UNSAFE_PICKLE_ENV_VAR`
(``KIMODO_ALLOW_UNSAFE_PICKLE=1``).  It is disabled by default and emits a
warning whenever it is used.  Never enable it for downloaded/untrusted files.
"""

from __future__ import annotations

import contextlib
import os
import warnings
from pathlib import Path
from typing import Any, Iterator

import numpy as np

ALLOW_UNSAFE_PICKLE_ENV_VAR = "KIMODO_ALLOW_UNSAFE_PICKLE"
_TRUTHY_VALUES = frozenset({"1", "true", "yes", "on"})


class UnsafeDeserializationError(ValueError):
    """Raised when a file would require unsafe (pickle-capable) deserialization."""


def _env_flag_enabled(name: str) -> bool:
    """Return True only for explicit truthy environment values (default off)."""
    return os.environ.get(name, "").strip().lower() in _TRUTHY_VALUES


def allow_unsafe_pickle() -> bool:
    """Whether the user explicitly opted into unsafe pickle loading via env var."""
    return _env_flag_enabled(ALLOW_UNSAFE_PICKLE_ENV_VAR)


def _unsafe_pickle_message(path: Any, description: str, detail: str) -> str:
    return (
        f"Refusing to load {description} {path!s}: {detail}. "
        "Object arrays require pickle deserialization, which can execute arbitrary "
        f"code; safe loading (allow_pickle=False) is the default. If you are certain "
        f"the file is trusted, set {ALLOW_UNSAFE_PICKLE_ENV_VAR}=1 to opt in to "
        "unsafe pickle loading (never do this for downloaded/untrusted files)."
    )


def _npz_object_members(npz: Any) -> list[str]:
    """Return keys of ``.npz`` members whose NumPy header declares object dtype.

    Only the tiny ``.npy`` headers are parsed from the ZIP members; no array
    payload is read and no pickle data is touched.
    """
    zip_handle = getattr(npz, "zip", None)
    if zip_handle is None:
        return []
    object_members: list[str] = []
    for member in zip_handle.namelist():
        if not member.endswith(".npy"):
            continue
        with zip_handle.open(member) as stream:
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                _, _, dtype = np.lib.format.read_array_header_1_0(stream)
            elif version == (2, 0):
                _, _, dtype = np.lib.format.read_array_header_2_0(stream)
            else:
                read_header = getattr(np.lib.format, "_read_array_header", None)
                if read_header is None:
                    continue
                _, _, dtype = read_header(stream, version)
            if getattr(dtype, "hasobject", False):
                object_members.append(member[: -len(".npy")])
    return object_members


class _SafeNpzReader:
    """Thin wrapper around ``numpy.lib.npyio.NpzFile`` with clear pickle errors."""

    def __init__(self, npz: Any, path: Any, description: str, allow_pickle: bool) -> None:
        self._npz = npz
        self._path = path
        self._description = description
        self._allow_pickle = allow_pickle

    @property
    def files(self) -> list[str]:
        return self._npz.files

    def __contains__(self, key: str) -> bool:
        return key in self._npz.files

    def __getitem__(self, key: str) -> Any:
        try:
            return self._npz[key]
        except ValueError as exc:
            if not self._allow_pickle and "allow_pickle" in str(exc):
                raise UnsafeDeserializationError(
                    _unsafe_pickle_message(
                        self._path,
                        self._description,
                        f"member {key!r} requires allow_pickle=True ({exc})",
                    )
                ) from exc
            raise

    def close(self) -> None:
        self._npz.close()

    def __enter__(self) -> "_SafeNpzReader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


@contextlib.contextmanager
def open_safe_npz(path: Any, *, description: str = "NPZ file") -> Iterator[_SafeNpzReader]:
    """Open a NumPy ``.npz`` archive without executing pickle data.

    By default the archive is opened with ``allow_pickle=False`` and all member
    headers are checked for object dtype; any such member causes
    :class:`UnsafeDeserializationError` before any array is read.  The explicit
    ``KIMODO_ALLOW_UNSAFE_PICKLE=1`` opt-in allows pickled object arrays and
    emits a :class:`UserWarning`.
    """
    allow_pickle = allow_unsafe_pickle()
    if allow_pickle:
        warnings.warn(
            f"Unsafe pickle loading is enabled via {ALLOW_UNSAFE_PICKLE_ENV_VAR}; "
            f"reading {description} {path!s} may execute arbitrary code.",
            UserWarning,
            stacklevel=3,
        )
    try:
        npz = np.load(path, allow_pickle=allow_pickle)
    except ValueError as exc:
        if not allow_pickle and "allow_pickle" in str(exc):
            raise UnsafeDeserializationError(
                _unsafe_pickle_message(path, description, str(exc))
            ) from exc
        raise
    try:
        if not allow_pickle:
            object_keys = _npz_object_members(npz)
            if object_keys:
                raise UnsafeDeserializationError(
                    _unsafe_pickle_message(
                        path,
                        description,
                        "object-dtype member(s) " + ", ".join(repr(key) for key in object_keys),
                    )
                )
        yield _SafeNpzReader(npz, path, description, allow_pickle)
    finally:
        npz.close()


def load_npy_array(path: Any, *, description: str = "NumPy array") -> np.ndarray:
    """Load a ``.npy`` array without pickle, with a clear error for object arrays."""
    allow_pickle = allow_unsafe_pickle()
    if allow_pickle:
        warnings.warn(
            f"Unsafe pickle loading is enabled via {ALLOW_UNSAFE_PICKLE_ENV_VAR}; "
            f"reading {description} {path!s} may execute arbitrary code.",
            UserWarning,
            stacklevel=3,
        )
    try:
        return np.load(path, allow_pickle=allow_pickle)
    except ValueError as exc:
        if not allow_pickle and "allow_pickle" in str(exc):
            raise UnsafeDeserializationError(
                _unsafe_pickle_message(path, description, str(exc))
            ) from exc
        raise


def load_torch_weights(path: Any, *, description: str = "PyTorch tensor asset") -> Any:
    """Load a PyTorch file with ``weights_only=True`` (never arbitrary pickle).

    The vendored ``.p`` skeleton assets are plain tensors and load cleanly with
    ``weights_only=True``.  Any payload that needs unsupported pickle globals is
    rejected with :class:`UnsafeDeserializationError`.  There is intentionally no
    unsafe fallback.
    """
    import torch

    try:
        return torch.load(path, weights_only=True)
    except FileNotFoundError:
        raise
    except OSError:
        raise
    except Exception as exc:  # noqa: BLE001 - wrap safe-load rejection clearly
        raise UnsafeDeserializationError(
            f"Refusing to load {description} {path!s}: torch.load(..., weights_only=True) "
            f"failed ({type(exc).__name__}: {exc}). Only safe tensor weights are accepted; "
            "arbitrary pickle payloads are rejected."
        ) from exc
