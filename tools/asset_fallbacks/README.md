# Tool-side fallbacks for corrupt upstream skeleton assets

The upstream reference snapshot (kept outside this repository) originally
contained two assets that are **not real torch files**: they were 151/183-byte
GitHub download-error text files (`Package size exceeded the configured limit
of 50 MB. ...`). The vendored copy in `assets/skeletons/` has since been
repaired from the upstream mirror and now holds the real serialized tensors
(`smplx22/joints.p` 1,431 B and
`somaskel77/standard_t_pose_global_offsets_rots.p` 4,653 B; see
`assets/README.md` for the repair table and hashes).

These two files remain under `tools/` as an automatic safety net: they are only
substituted when `tools/_kimodo_upstream.py` reads a skeleton asset whose
header is not a real serialized tensor (for example, an unrepaired external
`upstream-src` snapshot). With the repaired repository assets the loader uses
`assets/skeletons/` directly and records no fallback substitutions.

| asset | unrepaired snapshot state | fallback here |
|---|---|---|
| `smplx22/joints.p` | corrupt (151 B text) | `smplx22_joints.p` |
| `somaskel77/standard_t_pose_global_offsets_rots.p` | corrupt (183 B text) | `somaskel77_standard_t_pose_global_offsets_rots.p` |

Both fallback files were fetched from the mirror used elsewhere in this project:

    https://cdn.jsdelivr.net/gh/nv-tlabs/kimodo@main/kimodo/assets/skeletons/smplx22/joints.p
    https://cdn.jsdelivr.net/gh/nv-tlabs/kimodo@main/kimodo/assets/skeletons/somaskel77/standard_t_pose_global_offsets_rots.p

SHA-256 of the checked-in copies:

    1431 B  cb4a2fdb4f1a5b49314b3e13eb33bf35700f4a2aef09c7a1976123f9154976e9  smplx22_joints.p
    4653 B  464a8a95159d5e26ad24a702107aec86698935deeb034e02c9fe51e55472d75b  somaskel77_standard_t_pose_global_offsets_rots.p

Validation (2026-12-05, torch 2.2.0 CPU):

* `smplx22_joints.p`: `torch.load` -> float32 tensor [22, 3]. Its parent-local
  offsets (`neutral[j] - neutral[parent]`) equal the `smplx22_offsets` already
  hard-coded in `src/skeleton.hpp` to 1.5e-8 (float32 rounding), which confirms
  the fetched bytes are the intended asset.
* `somaskel77_standard_t_pose_global_offsets_rots.p`: `torch.load` -> float32
  tensor [77, 3, 3]; column 0 is `+Z` for the root, consistent with a T-pose
  global frame.

`tools/_kimodo_upstream.py` transparently substitutes these files when it
builds the upstream skeletons and records any substitution in the generator
provenance output. The fallback files live under `tools/` (outside the shipped
library) because the constraint module itself is asset-free: all skeleton data
is compiled into `src/constraint/skeleton_data_gen.inc`.

## Licensing of the assets these fallbacks stand in for

The vendored skeleton assets are redistributed from NVIDIA's Apache-2.0 Kimodo
repository (see `assets/README.md` and the repository root `LICENSE`/`NOTICE`).
The G1 MuJoCo model lineage file `assets/skeletons/g1skel34/xml/g1.xml` is
covered by the Unitree BSD-3-Clause notice retained in
`assets/skeletons/g1skel34/ATTRIBUTIONS.md` and in the root `ATTRIBUTIONS.md`;
the fallback `.p` files themselves are upstream skeleton data under the
Apache-2.0 project license.
