# `python/` — vendored upstream Kimodo Python post-processing / export stack

This directory contains a **vendored copy** of the upstream Python modules from
`nv-tlabs/kimodo` that are needed *after* the diffusion model produces
motion-representation features: motion-representation encode/inverse, constraint
conditioning, skeleton definitions + FK, SOMA 30↔77 expansion, foot-skate/constraint
post-processing (`MotionCorrection` C++ extension), and all motion export formats. The
copy stays verbatim apart from the minimal import/path adaptations, the documented
`stats.py` torch 2.2 shim, the documented scoped multi-constraint merge fix in
`kimodo/postprocess.py` (`../docs/PARITY_VENDOR_LOG.md` §3.10), and the documented
safe-deserialization / asset-integrity hardening (`../docs/PARITY_VENDOR_LOG.md` §3.11).

Every file keeps its upstream SPDX/Apache-2.0 header. The complete list of changes is in
[`../docs/PARITY_VENDOR_LOG.md`](../docs/PARITY_VENDOR_LOG.md).

## Layout

```
python/
├── kimodo/                  # vendored upstream package subset
│   ├── assets.py            # asset path resolution (repo/assets or $KIMODO_ASSETS_DIR) + SHA-256 manifest
│   ├── safe_io.py           # pickle-free NPZ/NPY and torch.load(weights_only=True) helpers
│   ├── constraints.py       # root2d / fullbody / EE constraint sets + JSON load/save
│   ├── geometry.py          # axis-angle / quaternion / matrix / cont6d conversions
│   ├── tools.py             # batching, JSON I/O, numpy<->torch, seeding
│   ├── sanitize.py          # prompt text sanitization
│   ├── meta.py              # prompt/duration meta parsing
│   ├── postprocess.py       # post_process_motion (needs motion_correction extension)
│   ├── skeleton/            # SkeletonBase, SOMA/G1/SMPL-X defs, FK, BVH parser
│   ├── motion_rep/          # KimodoMotionRep / Ardy / TMR reps, conditioning, stats,
│   │                        #   feet, ADMM smooth-root (scipy)
│   ├── exports/             # Kimodo NPZ / AMASS NPZ / SOMA BVH / G1 CSV / MuJoCo qpos
│   └── scripts/motion_convert.py   # `kimodo_convert` CLI
├── MotionCorrection/        # vendored upstream C++/pybind11 post-processing extension
├── tests/                   # smoke tests (see SMOKE_TEST.md), evidence.py metrics report
├── VENDOR_MANIFEST.sha256   # SHA-256 of every vendored file (audit)
├── SMOKE_TEST.md            # exact commands + observed results
└── pyproject.toml
```

## Install

```bash
# torch 2.2.0 CPU (aarch64) is built against numpy 1.x; numpy>=2 breaks
# torch.from_numpy()/Tensor.numpy(). The package metadata pins numpy<2.
pip install --break-system-packages -i https://pypi.tuna.tsinghua.edu.cn/simple -e python/
```

`pip install -e python/` (`PYTHONPATH=python` also works) makes `import kimodo` available.
A wheel built from the repository checkout (`pip wheel --no-deps python/`) bundles the
`<repo>/assets/` tree as `kimodo/assets`, so the same resolution order works after a
non-editable install. The distribution name is **`kimodo-plus`** while the package
namespace stays `kimodo` (the vendored imports require it), so it cannot be installed
alongside the upstream `kimodo` distribution. Resolution order (see `kimodo/assets.py`):

1. `$KIMODO_ASSETS_DIR` — explicit override, pointing at the directory that contains
   `skeletons/` and `demo/` (i.e. `<repo>/assets`);
2. `<python>/kimodo/assets` — canonical upstream layout (used automatically if present);
3. `<repo>/assets` — this repository's default.

```bash
export KIMODO_ASSETS_DIR="$PWD/assets"   # optional; only needed if assets move
```

## Optional dependencies

| Feature | Requirement |
|---|---|
| `kimodo.exports` SOMA BVH read/write | `pip install bvhio` (needs PyGLM + SpatialTransform) |
| `kimodo.postprocess.post_process_motion` | the `motion_correction` C++ extension, `pip install -e python/MotionCorrection` (builds on x86 as-is **and on aarch64 via the documented sse2neon portability shim**; see below) |

`pip install --break-system-packages -i https://pypi.tuna.tsinghua.edu.cn/simple -e python/MotionCorrection`
builds the upstream pybind11 extension. Upstream targets x86 SSE; this tree adds a
**build-portability shim only** (vendored MIT sse2neon v1.9.1 + an aarch64 CMake branch), so
it also builds on aarch64 — verified on this host, upstream `run_test.py` passes. Details:
[MotionCorrection/AARCH64.md](MotionCorrection/AARCH64.md). Without the extension the
inverse → export path works fully; `post_process_motion()` raises a clear `RuntimeError`
when called (upstream behaviour). `kimodo.optional_deps.motion_correction_available()` can
be used to branch.

## Security notes (deserialization and asset integrity)

The converter/bridge accept user-supplied motion files, so deserialization is
strictly safe by default (`kimodo.safe_io`, audit P1-6):

- `.npz` / `.npy` motion and stats inputs are opened with `allow_pickle=False`.
  Object-dtype arrays are detected from the array headers and rejected with
  `UnsafeDeserializationError` before any pickle can execute.
- PyTorch `.p` skeleton assets are loaded with `torch.load(..., weights_only=True)`;
  there is no unsafe fallback.
- Skeleton files loaded by Python are checked against the pinned SHA-256 values in
  `kimodo.assets.SKELETON_ASSET_SHA256`, including when `KIMODO_ASSETS_DIR` redirects
  the asset root; tampered/replaced files raise `AssetIntegrityError`. Asset path
  components containing `..` or absolute paths are rejected.

Documented opt-outs (both **off** by default; keep them off for untrusted files):

| Environment variable | Effect |
|---|---|
| `KIMODO_ALLOW_UNSAFE_PICKLE=1` | Allow reading trusted legacy `.npz`/`.npy` files that legitimately contain object arrays (emits a `UserWarning`; enables arbitrary code execution on malicious files). |
| `KIMODO_ALLOW_UNVERIFIED_ASSETS=1` | Skip only the SHA-256 asset pinning for trusted custom skeleton asset trees. Safe deserializers (`weights_only=True`, `allow_pickle=False`) stay active. |

## Quick check

```bash
python -m pytest python/tests -q         # or: python python/tests/run_all.py
```

See `SMOKE_TEST.md` for the full command list and observed results.

> Vendored from `nv-tlabs/kimodo` (Apache-2.0). `python/kimodo/**` and
> `python/MotionCorrection/**` are copied verbatim except for the documented
> minimal adaptations in `docs/PARITY_VENDOR_LOG.md`.
