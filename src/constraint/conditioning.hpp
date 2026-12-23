// SPDX-FileCopyrightText: Copyright (c) 2026 LocalAI authors.
// SPDX-FileCopyrightText: Portions derived from NVIDIA Kimodo, Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Constraint conditioning: build the denoiser's sparse conditioning tensors
// (observed_motion / motion_mask) from parsed constraint sets.
//
// Reference: upstream
//   kimodo/motion_rep/reps/kimodo_motionrep.py  KimodoMotionRep.create_conditions
//   kimodo/motion_rep/reps/base.py              MotionRepBase.create_conditions_from_constraints[_batched]
//   kimodo/motion_rep/conditioning.py           ConditionWriters / build_condition_dicts /
//                                               get_unique_index_and_data
//   kimodo/motion_rep/stats.py                  Stats.normalize
//
// The motion-representation feature layout is (upstream FeatureLayout):
//
//   block                  start..stop          width   written by
//   smooth_root_pos        0               3     3       root2d/fullbody/EE (x,z from JSON or FK;
//                                                        y from root_y_pos)
//   global_root_heading    3               5     2       root2d (only when the JSON provided it),
//                                                        fullbody, EE
//   local_joints_positions 5               5+3J  3J      fullbody (all joints), EE (pos chains + Hips)
//   global_rot_data        5+3J            5+9J  6J      EE only (chain heads + Hips, cont6d)
//   velocities             5+9J            5+12J 3J      never constrained
//   foot_contacts          5+12J           9+12J 4       never constrained
//
//   D = 9 + 12 J.
//
// Critical upstream semantics reproduced here (see
// docs/CONSTRAINT_INPUT_SPEC.md sections 7.2-7.5):
//
//   * gather(): every per-feature write list is concatenated in constraint
//     list order, then deduplicated as
//         indices_unique, inverse = torch.unique(indices, dim=0, return_inverse=True)
//         first_idx.scatter_(0, inverse, arange(N))
//     torch.unique returns unique rows in ascending lexicographic order and the
//     scatter makes the LAST occurrence of a duplicated target win on CPU (the
//     upstream variable name "first_idx" is misleading). This C++ port keeps
//     the last occurrence and emits rows in ascending (frame[, joint]) order.
//   * global positions write requires the corresponding smooth-root (x, z)
//     cells to be masked, otherwise the exact upstream ValueError message
//     "For constraining global positions, the smooth root should also be
//     constrained." is raised.
//   * local_joints_positions = global position - smooth_root_pos with y = 0.
//   * to_normalize normalizes the WHOLE observed buffer, including cells no
//     constraint wrote: they become (0 - mean) / sqrt(std^2 + 1e-5), NOT zero.
//     The mask stays 0/1.
//
// API summary for the integration layer (T8):
//
//   auto result = kimodo::build_constraint_condition(
//       skeleton_key, mean, std, constraints_json_text, frames,
//       to_normalize);
//   result->observed  // [frames * motion_dim] f32, row-major
//   result->mask      // [frames * motion_dim] f32 0/1
//
// or build_constraint_condition_detailed() to also receive the resolved
// constraint sets (FK intermediates, EE indices) for diagnostics/metadata.
//
// The unnormalized ("raw feature space") buffer is what you get with
// to_normalize=false; motion_feature_layout describes its blocks.
// create_conditions() can be called with an already-resolved constraint list
// when the caller parses once and reuses it.

#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <kimodo/constraint_policy.h>
#include <kimodo/constraint_warning.hpp>

#include "constraints_json.hpp"
#include "skeleton_data.hpp"

namespace kimodo::detail {

// ---------------------------------------------------------------------------
// Motion-representation feature layout (upstream FeatureLayout with
// last_root_feature="global_root_heading").
// ---------------------------------------------------------------------------
struct motion_feature_layout {
    std::size_t joints = 0;
    std::size_t motion_dim = 0;
    std::size_t global_root_dim = 5; // smooth_root_pos[3] + global_root_heading[2]
    std::size_t body_dim = 0;        // motion_dim - 5

    // Block starts (widths derived from roots).
    std::size_t smooth_root_pos_begin = 0;
    std::size_t global_root_heading_begin = 3;
    std::size_t local_joints_positions_begin = 5;
    std::size_t global_rot_data_begin = 0;
    std::size_t velocities_begin = 0;
    std::size_t foot_contacts_begin = 0;

    static constexpr std::size_t smooth_root_pos_width = 3;
    static constexpr std::size_t global_root_heading_width = 2;
    static constexpr std::size_t foot_contacts_width = 4;

    [[nodiscard]] constexpr std::size_t local_joints_positions_width() const noexcept { return 3 * joints; }
    [[nodiscard]] constexpr std::size_t global_rot_data_width() const noexcept { return 6 * joints; }
    [[nodiscard]] constexpr std::size_t velocities_width() const noexcept { return 3 * joints; }
};

[[nodiscard]] motion_feature_layout make_motion_feature_layout(const skeleton_data& skeleton) noexcept;

// ---------------------------------------------------------------------------
// Conditioning diagnostics.
//
// The public kimodo::constraint_warning type (include/kimodo/constraint_warning.hpp)
// is shared with the model feature API and the C ABI.  In the default
// upstream_last_wins policy, overlapping constraints that write different
// values to the same feature cell keep upstream gather semantics (last JSON
// entry wins -> see section 7.3 of docs/CONSTRAINT_INPUT_SPEC.md) while
// Python post-processing applies deterministic priority
// end-effector < root2d < fullbody; create_conditions() records structured
// warnings and prints them to stderr.  The deterministic_priority policy
// processes writes in the exact Python total order so both paths select the
// same winner; warnings are then emitted only for residual ambiguities or
// representation-scope inconsistencies (for example fullbody rotation targets
// that conditioning never writes).
// ---------------------------------------------------------------------------
using constraint_warning = ::kimodo::constraint_warning;

// ---------------------------------------------------------------------------
// Conditioning tensors.
// ---------------------------------------------------------------------------
struct condition_tensors {
    std::uint32_t frames = 0;
    std::uint32_t motion_dim = 0;
    bool normalized = false;       // observed already passed through normalize()
    std::vector<float> observed;   // [frames * motion_dim] row-major f32
    std::vector<float> mask;       // [frames * motion_dim] 0.0f / 1.0f
    std::vector<constraint_warning> warnings; // overlapping-target diagnostics
    constraint_conflict_policy conflict_policy =
        constraint_conflict_policy::upstream_last_wins; // policy used for merge

    // Bounds-checked row views. Return an EMPTY span when frame >= frames (or
    // when the buffers are inconsistent), so a bad caller index can never
    // trigger UB (std::span::subspan has an unchecked precondition).
    [[nodiscard]] std::span<const float> observed_frame(std::size_t frame) const;
    [[nodiscard]] std::span<const float> mask_frame(std::size_t frame) const;
    [[nodiscard]] std::size_t mask_true_count() const;
};

// ---------------------------------------------------------------------------
// Normalization statistics (upstream Stats with eps=1e-5).
//
//   std_eps = sqrt(std^2 + 1e-5)      (f32, exactly as upstream)
//   normalize(x)   = (x - mean) / std_eps
//   unnormalize(x) = x * std_eps + mean
//
// Conditioning uses concat([global_root(5) | body(D-5)]) mean/std. The
// local_root(4) block is a separate statistics block used only by the
// denoiser's global_root_to_local_root (not by this module).
// ---------------------------------------------------------------------------
struct feature_stats {
    std::vector<float> mean; // [motion_dim]
    std::vector<float> std;  // [motion_dim]
};

inline constexpr float kNormalizeEpsilon = 1e-5F;

// Deterministic synthetic statistics used by kmd-constraint-dump (and the
// golden fixtures) when no stats file is supplied:
//   mean[d] = 0.02 * ((d % 7) - 3)
//   std[d]  = 0.5 + 0.01 * (d % 11)
// Values are computed in double and rounded to f32, like numpy's
// np.asarray([...], dtype=np.float32) in docs/ref_conditioning.py.
[[nodiscard]] feature_stats canonical_feature_stats(std::size_t motion_dim);

// Validates mean/std sizes against motion_dim and rejects non-finite values
// (zero std is allowed: std_eps = sqrt(eps) > 0).
[[nodiscard]] std::expected<void, std::string>
validate_feature_stats(std::span<const float> mean, std::span<const float> std_deviation, std::size_t motion_dim);

// std_eps = sqrt(std^2 + 1e-5) in f32 (upstream Stats.std_eps).
[[nodiscard]] std::vector<float> normalization_std_eps(std::span<const float> std_deviation);

// In-place (row - mean) / std_eps over data [rows * motion_dim].
// std_eps must be normalization_std_eps(std). Returns an error for size
// mismatches.
[[nodiscard]] std::expected<void, std::string> normalize_observed(std::span<float> data,
                                                                 std::span<const float> mean,
                                                                 std::span<const float> std_eps,
                                                                 std::size_t motion_dim);

// Upstream create_conditions guard:
//   "For constraining global positions, the smooth root should also be
//    constrained."
// All 7 upstream JSON constraint types write the smooth root together with the
// global positions, so this is defensive for externally built conditioning
// buffers (and for custom constraint classes in upstream's duck-typed
// build_condition_dicts). Exposed so orchestrators that build observed/mask
// externally (T8 option b) can validate the invariant, and so the exact error
// path is unit-testable.
//
// position_frames are the frame indices of the gathered global-position write
// rows; mask is the [frames * motion_dim] mask buffer; the smooth root x/z
// columns (0 and 2) must be set for every one of those frames.
[[nodiscard]] std::expected<void, std::string>
validate_global_positions_have_smooth_root(std::span<const std::int64_t> position_frames,
                                           std::span<const float> mask, std::size_t frames,
                                           std::size_t motion_dim);

// Upper bounds for the public conditioning API.  The model layer already caps
// frames at 10000 and the sample count at 256; the standalone constraint module
// must enforce the same bounds because it allocates frames * motion_dim floats
// up front.  Without the cap a hostile uint32 frame count either throws
// bad_alloc out of the library or, on a 32-bit size_t, wraps the product around
// a small value and turns the write loop into an out-of-bounds write.
inline constexpr std::uint32_t kMaxConditionFrames = 10000;
inline constexpr std::uint32_t kMaxConditionBatch = 256;

// ---------------------------------------------------------------------------
// create_conditions: the exact upstream KimodoMotionRep.create_conditions.
//
//   constraints   resolved constraint sets, in JSON list order (order matters
//                 for duplicate targets: later entries win)
//   frames        T (the observed/mask height)
//   to_normalize  normalize the whole observed buffer (see file header)
//   mean/std      [D] normalization statistics; ignored when to_normalize
//                 is false (may be empty then)
//
// Errors: unresolved constraint sets, frame indices >= frames, non-finite
// numeric payloads / overflow, smooth-root missing for global positions (exact
// upstream message), stats size mismatch, normalization overflow.
//
// Warnings: overlapping constraints that write different values to the same
// feature cell are reported in condition_tensors::warnings (and printed to
// stderr); the observed/mask values keep upstream last-JSON-entry-wins semantics.
// ---------------------------------------------------------------------------
[[nodiscard]] std::expected<condition_tensors, std::string>
create_conditions(const skeleton_data& skeleton, std::span<const constraint_set> constraints,
                  std::uint32_t frames, bool to_normalize, std::span<const float> mean,
                  std::span<const float> std_deviation,
                  constraint_conflict_policy conflict_policy =
                      constraint_conflict_policy::upstream_last_wins);

// Batched variant with constraints shared by every sample (upstream
// create_conditions_from_constraints_batched when the constraint list is a
// plain list, or empty): builds ONE condition tensor of T = max(lengths) and
// repeats it for each sample. Output is [batch * frames * motion_dim].
struct condition_batch {
    std::uint32_t batch = 0;
    std::uint32_t frames = 0;
    std::uint32_t motion_dim = 0;
    bool normalized = false;
    std::vector<float> observed; // [batch * frames * motion_dim]
    std::vector<float> mask;     // [batch * frames * motion_dim]
    std::vector<constraint_warning> warnings; // copied from the shared condition
    constraint_conflict_policy conflict_policy =
        constraint_conflict_policy::upstream_last_wins; // policy used for merge

    // Bounds-checked sample views; empty span when sample >= batch.
    [[nodiscard]] std::span<const float> observed_sample(std::size_t sample) const;
    [[nodiscard]] std::span<const float> mask_sample(std::size_t sample) const;
};

[[nodiscard]] std::expected<condition_batch, std::string>
create_conditions_batched_shared(const skeleton_data& skeleton, std::span<const constraint_set> constraints,
                                 std::span<const std::uint32_t> lengths, bool to_normalize,
                                 std::span<const float> mean, std::span<const float> std_deviation,
                                 constraint_conflict_policy conflict_policy =
                                     constraint_conflict_policy::upstream_last_wins);

// ---------------------------------------------------------------------------
// End-to-end convenience API (the T8 integration surface).
// ---------------------------------------------------------------------------
struct constraint_condition_build {
    // Resolved constraint sets in JSON list order (FK intermediates, effective
    // smooth root, root y, heading, EE indices). Useful for metadata and for
    // the kmd-constraint-dump --fk-dump mode.
    std::vector<constraint_set> constraints;
    condition_tensors tensors;
};

// skeleton_key accepts the canonical keys ("smplx22", "somaskel30",
// "somaskel77", "g1skel34") and the model aliases used by kimodo.cpp
// ("soma30", "soma77", "g1"). Returns an error for unknown keys.
[[nodiscard]] std::expected<constraint_condition_build, std::string>
build_constraint_condition_detailed(std::string_view skeleton_key, std::string_view constraints_json,
                                    std::uint32_t frames, std::span<const float> mean,
                                    std::span<const float> std_deviation, bool to_normalize,
                                    constraint_conflict_policy conflict_policy =
                                        constraint_conflict_policy::upstream_last_wins);

[[nodiscard]] std::expected<constraint_condition_build, std::string>
build_constraint_condition_detailed(const skeleton_data& skeleton, std::string_view constraints_json,
                                    std::uint32_t frames, std::span<const float> mean,
                                    std::span<const float> std_deviation, bool to_normalize,
                                    constraint_conflict_policy conflict_policy =
                                        constraint_conflict_policy::upstream_last_wins);

[[nodiscard]] std::expected<condition_tensors, std::string>
build_constraint_condition(std::string_view skeleton_key, std::span<const float> feature_mean,
                           std::span<const float> feature_std, std::string_view constraints_json,
                           std::uint32_t frames, bool to_normalize,
                           constraint_conflict_policy conflict_policy =
                               constraint_conflict_policy::upstream_last_wins);

[[nodiscard]] std::expected<condition_tensors, std::string>
build_constraint_condition(const skeleton_data& skeleton, std::span<const float> feature_mean,
                           std::span<const float> feature_std, std::string_view constraints_json,
                           std::uint32_t frames, bool to_normalize,
                           constraint_conflict_policy conflict_policy =
                               constraint_conflict_policy::upstream_last_wins);

// End-to-end batched convenience for num_samples > 1 (upstream
// create_conditions_from_constraints_batched with one shared constraint list):
// parses + resolves the JSON once, builds the condition of T = max(lengths) and
// repeats it for every sample. Output is [batch * frames * motion_dim].
[[nodiscard]] std::expected<condition_batch, std::string>
build_constraint_condition_batched(std::string_view skeleton_key, std::span<const float> feature_mean,
                                   std::span<const float> feature_std, std::string_view constraints_json,
                                   std::span<const std::uint32_t> lengths, bool to_normalize,
                                   constraint_conflict_policy conflict_policy =
                                       constraint_conflict_policy::upstream_last_wins);

} // namespace kimodo::detail

// ---------------------------------------------------------------------------
// Stable convenience aliases for the model/denoiser integration (T8).
//
// The constraint module keeps its implementation types in kimodo::detail like
// the rest of src/constraint; these aliases are the surface new code should
// use. They are additive - nothing in the existing kimodo::model API changes.
// ---------------------------------------------------------------------------
namespace kimodo {

using constraint_condition = detail::condition_tensors;
using constraint_condition_batch = detail::condition_batch;
using constraint_condition_build = detail::constraint_condition_build;
using constraint_warning = detail::constraint_warning;
using constraint_feature_layout = detail::motion_feature_layout;
using constraint_feature_stats = detail::feature_stats;

using detail::build_constraint_condition;
using detail::build_constraint_condition_batched;
using detail::build_constraint_condition_detailed;
using detail::canonical_feature_stats;
using detail::create_conditions;
using detail::create_conditions_batched_shared;
using detail::make_motion_feature_layout;
using detail::normalize_observed;
using detail::validate_feature_stats;
using detail::validate_global_positions_have_smooth_root;

} // namespace kimodo