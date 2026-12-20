// SPDX-FileCopyrightText: Copyright (c) 2026 LocalAI authors.
// SPDX-License-Identifier: Apache-2.0
//
// Unit tests for src/constraint/conditioning.{hpp,cpp}: feature layout,
// normalization statistics, the exact upstream create_conditions semantics
// (writers, last-occurrence-wins gather, normalize(0) for unwritten cells) and
// the end-to-end build_constraint_condition API. Cross-implementation golden
// parity lives in conditioning_golden_test.cpp.
//
// The hard-coded expected values in test_golden_reference() are the upstream
// torch numbers published in docs/CONSTRAINT_INPUT_SPEC.md section 7.7 (also
// produced by docs/ref_conditioning.py --selftest).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "conditioning.hpp"
#include "constraints_json.hpp"
#include "golden_io.hpp"
#include "skeleton_data.hpp"

namespace {

using json = nlohmann::json;
using kimodo::detail::condition_tensors;
using kimodo::detail::feature_stats;
using kimodo::detail::find_skeleton_data;
using kimodo::detail::motion_feature_layout;
using kimodo::test::test_reporter;

constexpr std::size_t kSoma30Joints = 30;
constexpr std::size_t kSoma30Dim = 9 + 12 * kSoma30Joints; // 369

const kimodo::detail::skeleton_data& soma30() {
    const kimodo::detail::skeleton_data* skeleton = find_skeleton_data("somaskel30");
    if (skeleton == nullptr) {
        throw std::runtime_error("somaskel30 skeleton data missing");
    }
    return *skeleton;
}

json axis_angle_zeros(std::size_t frames, std::size_t joints) {
    json block = json::array();
    for (std::size_t frame = 0; frame < frames; ++frame) {
        json row = json::array();
        for (std::size_t joint = 0; joint < joints; ++joint) {
            row.push_back(json::array({0.0, 0.0, 0.0}));
        }
        block.push_back(std::move(row));
    }
    return block;
}

// docs/CONSTRAINT_INPUT_SPEC.md section 7.7 golden constraints (somaskel30).
json golden_reference_constraints() {
    return json::parse(R"json([
      {
        "type": "fullbody",
        "frame_indices": [1],
        "local_joints_rot": [[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]],
        "root_positions": [[0.1, 0.9, 0.2]],
        "smooth_root_2d": [[0.1, 0.2]]
      },
      {
        "type": "end-effector",
        "frame_indices": [2],
        "local_joints_rot": [[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]],
        "root_positions": [[0.1, 0.9, 0.2]],
        "smooth_root_2d": [[0.1, 0.2]],
        "joint_names": ["LeftHand", "Hips"]
      }
    ])json");
}

struct built_condition {
    kimodo::detail::constraint_condition_build build;
    condition_tensors raw;
    condition_tensors normalized;
};

built_condition build_both(const std::string_view skeleton_key, const json& constraints, std::uint32_t frames) {
    feature_stats stats = kimodo::detail::canonical_feature_stats(kimodo::detail::motion_rep_dim(kSoma30Joints));
    std::expected<kimodo::detail::constraint_condition_build, std::string> raw =
        kimodo::detail::build_constraint_condition_detailed(skeleton_key, constraints.dump(), frames, stats.mean,
                                                            stats.std, false);
    if (!raw) {
        throw std::runtime_error("raw build failed: " + raw.error());
    }
    std::expected<kimodo::detail::constraint_condition_build, std::string> normalized =
        kimodo::detail::build_constraint_condition_detailed(skeleton_key, constraints.dump(), frames, stats.mean,
                                                            stats.std, true);
    if (!normalized) {
        throw std::runtime_error("normalized build failed: " + normalized.error());
    }
    built_condition result;
    result.raw = std::move(raw->tensors);
    result.build = std::move(*raw);
    result.normalized = std::move(normalized->tensors);
    return result;
}

void check_value(test_reporter& reporter, float actual, float expected, float tolerance, const std::string& label) {
    reporter.check(std::fabs(actual - expected) <= tolerance,
                   label + " (actual " + std::to_string(actual) + " expected " + std::to_string(expected) + ")");
}

bool text_contains(std::string_view text, std::string_view needle) {
    return text.find(needle) != std::string_view::npos;
}

void test_layout(test_reporter& reporter) {
    for (const std::string_view key : {"smplx22", "somaskel30", "somaskel77", "g1skel34"}) {
        const kimodo::detail::skeleton_data& skeleton = *find_skeleton_data(key);
        const motion_feature_layout layout = kimodo::detail::make_motion_feature_layout(skeleton);
        const std::size_t joints = skeleton.joints();
        const std::string label = std::string(key) + ": ";
        reporter.check(layout.joints == joints && layout.motion_dim == 9 + 12 * joints &&
                           layout.body_dim == layout.motion_dim - 5,
                       label + "motion_dim = 9 + 12J and body_dim = D - 5");
        reporter.check(layout.smooth_root_pos_begin == 0 && layout.global_root_heading_begin == 3 &&
                           layout.local_joints_positions_begin == 5 &&
                           layout.global_rot_data_begin == 5 + 3 * joints &&
                           layout.velocities_begin == 5 + 9 * joints &&
                           layout.foot_contacts_begin == 5 + 12 * joints,
                       label + "feature block starts match upstream FeatureLayout");
    }
}

void test_normalization_math(test_reporter& reporter) {
    const feature_stats stats = kimodo::detail::canonical_feature_stats(kSoma30Dim);
    reporter.check(stats.mean.size() == kSoma30Dim && stats.std.size() == kSoma30Dim,
                   "canonical stats have one mean/std per feature");
    // f32 values of the canonical recipe (mean[d] = 0.02*((d%7)-3)).
    check_value(reporter, stats.mean[0], -0.05999999865889549F, 1e-9F, "canonical mean[0]");
    check_value(reporter, stats.mean[6], 0.05999999865889549F, 1e-9F, "canonical mean[6]");
    check_value(reporter, stats.std[0], 0.5F, 0.0F, "canonical std[0]");
    check_value(reporter, stats.std[10], 0.6000000238418579F, 1e-9F, "canonical std[10]");
    const std::vector<float> std_eps = kimodo::detail::normalization_std_eps(stats.std);
    check_value(reporter, std_eps[10], static_cast<float>(std::sqrt(0.36 + 1e-5)), 1e-7F,
                "std_eps = sqrt(std^2 + 1e-5)");
    // Measured upstream Stats.normalize(0) for std 3: -2 / sqrt(9 + 1e-5).
    const std::vector<float> three{3.0F};
    const std::vector<float> eps3 = kimodo::detail::normalization_std_eps(three);
    check_value(reporter, -2.0F / eps3[0], -0.6666662693023682F, 1e-7F,
                "normalize(0) matches measured upstream value for std=3");
    // Non-finite statistics are rejected; zero std is allowed.
    std::vector<float> bad = stats.mean;
    bad[0] = std::numeric_limits<float>::quiet_NaN();
    reporter.check(!kimodo::detail::validate_feature_stats(bad, stats.std, kSoma30Dim).has_value(),
                   "non-finite mean is rejected");
    std::vector<float> zero_std(stats.std.size(), 0.0F);
    reporter.check(kimodo::detail::validate_feature_stats(stats.mean, zero_std, kSoma30Dim).has_value(),
                   "zero std is allowed (std_eps = sqrt(eps))");
    reporter.check(!kimodo::detail::validate_feature_stats(stats.mean, stats.std, kSoma30Dim + 1).has_value(),
                   "stats size mismatch is rejected");
}

void test_golden_reference(test_reporter& reporter) {
    const built_condition condition = build_both("somaskel30", golden_reference_constraints(), 4);
    const condition_tensors& raw = condition.raw;
    const condition_tensors& normalized = condition.normalized;
    reporter.check(raw.frames == 4 && raw.motion_dim == kSoma30Dim && !raw.normalized &&
                       normalized.normalized,
                   "golden_ref: tensor shapes and normalized flags");
    std::size_t masked_frame1 = 0;
    std::size_t masked_frame2 = 0;
    for (std::size_t dimension = 0; dimension < kSoma30Dim; ++dimension) {
        masked_frame1 += raw.mask[1 * kSoma30Dim + dimension] != 0.0F ? 1 : 0;
        masked_frame2 += raw.mask[2 * kSoma30Dim + dimension] != 0.0F ? 1 : 0;
    }
    reporter.check(masked_frame1 == 95, "golden_ref: frame 1 mask count 95 (3 + 2 + 3*30)");
    reporter.check(masked_frame2 == 26, "golden_ref: frame 2 mask count 26 (3 + 2 + 9 + 12)");
    const std::size_t frame1 = 1 * kSoma30Dim;
    const std::size_t frame2 = 2 * kSoma30Dim;
    check_value(reporter, raw.observed[frame1 + 0], 0.10000000149011612F, 1e-7F, "golden_ref: frame1 smooth x");
    check_value(reporter, raw.observed[frame1 + 1], 0.8999999761581421F, 1e-7F, "golden_ref: frame1 smooth y");
    check_value(reporter, raw.observed[frame1 + 2], 0.20000000298023224F, 1e-7F, "golden_ref: frame1 smooth z");
    check_value(reporter, raw.observed[frame1 + 3], 0.9999992251396179F, 2e-6F, "golden_ref: frame1 heading cos");
    check_value(reporter, raw.observed[frame1 + 4], 0.0012275902554392815F, 2e-6F,
                "golden_ref: frame1 heading sin");
    check_value(reporter, raw.observed[frame1 + 5], 0.0F, 1e-7F, "golden_ref: frame1 local j0 x");
    check_value(reporter, raw.observed[frame1 + 6], 0.8999999761581421F, 1e-7F, "golden_ref: frame1 local j0 y");
    check_value(reporter, raw.observed[frame1 + 7], 0.0F, 1e-7F, "golden_ref: frame1 local j0 z");
    check_value(reporter, raw.observed[frame2 + 5 + 13 * 3 + 0], 0.7236105799674988F, 1e-6F,
                "golden_ref: frame2 local LeftHand x");
    check_value(reporter, raw.observed[frame2 + 5 + 13 * 3 + 1], 1.329162836074829F, 1e-6F,
                "golden_ref: frame2 local LeftHand y");
    check_value(reporter, raw.observed[frame2 + 5 + 13 * 3 + 2], -0.012884140014648438F, 1e-6F,
                "golden_ref: frame2 local LeftHand z");
    const std::size_t rot_begin = 5 + 3 * kSoma30Joints;
    check_value(reporter, raw.observed[frame2 + rot_begin + 13 * 6 + 0], 1.0F, 1e-7F,
                "golden_ref: frame2 rot LeftHand cont6d[0]");
    check_value(reporter, raw.observed[frame2 + rot_begin + 13 * 6 + 1], 0.0F, 1e-7F,
                "golden_ref: frame2 rot LeftHand cont6d[1]");
    check_value(reporter, raw.observed[frame2 + rot_begin + 13 * 6 + 4], 1.0F, 1e-7F,
                "golden_ref: frame2 rot LeftHand cont6d[4]");
    check_value(reporter, normalized.observed[frame1 + 0], 0.3199935853481293F, 2e-6F,
                "golden_ref: normalized frame1 smooth x");
    check_value(reporter, normalized.observed[frame1 + 1], 1.843101978302002F, 2e-6F,
                "golden_ref: normalized frame1 smooth y");
    check_value(reporter, normalized.observed[frame1 + 2], 0.4230690896511078F, 2e-6F,
                "golden_ref: normalized frame1 smooth z");
    check_value(reporter, normalized.observed[frame1 + 3], 1.8867573738098145F, 2e-6F,
                "golden_ref: normalized frame1 heading cos");
    check_value(reporter, normalized.observed[frame1 + 4], -0.03476312384009361F, 2e-6F,
                "golden_ref: normalized frame1 heading sin");
    check_value(reporter, normalized.observed[frame1 + 5], -0.0727260634303093F, 2e-6F,
                "golden_ref: normalized frame1 local j0 x");
    check_value(reporter, normalized.observed[frame1 + 6], 1.4999760389328003F, 2e-6F,
                "golden_ref: normalized frame1 local j0 y");
    check_value(reporter, normalized.observed[frame1 + 7], 0.10526152700185776F, 2e-6F,
                "golden_ref: normalized frame1 local j0 z");
    check_value(reporter, normalized.observed[frame2 + 5 + 13 * 3 + 0], 1.4871913194656372F, 2e-6F,
                "golden_ref: normalized frame2 local LeftHand x");
    check_value(reporter, normalized.observed[frame2 + 5 + 13 * 3 + 1], 2.606151819229126F, 2e-6F,
                "golden_ref: normalized frame2 local LeftHand y");
    check_value(reporter, normalized.observed[frame2 + 5 + 13 * 3 + 2], -0.06323755532503128F, 2e-6F,
                "golden_ref: normalized frame2 local LeftHand z");
    // Unwritten cells are normalize(0), not zero.
    check_value(reporter, normalized.observed[0], 0.05999999865889549F / 0.5000099999F, 2e-6F,
                "golden_ref: never-written normalized cell = (0 - mean) / std_eps");
    // The mask is identical for raw and normalized builds.
    reporter.check(raw.mask == normalized.mask, "golden_ref: mask is identical raw vs normalized");
}

void test_duplicate_last_wins(test_reporter& reporter) {
    json first = json::array({{
        {"type", "fullbody"},
        {"frame_indices", json::array({2})},
        {"local_joints_rot", axis_angle_zeros(1, kSoma30Joints)},
        {"root_positions", json::array({json::array({0.0, 0.5, 0.0})})},
        {"smooth_root_2d", json::array({json::array({1.0, 1.0})})},
    }});
    json second = json::array({{
        {"type", "fullbody"},
        {"frame_indices", json::array({2})},
        {"local_joints_rot", axis_angle_zeros(1, kSoma30Joints)},
        {"root_positions", json::array({json::array({0.0, 1.75, 0.0})})},
        {"smooth_root_2d", json::array({json::array({-7.25, 3.5})})},
    }});
    // Vary the winner's root rotation so its heading differs from the first
    // constraint's (local joint 0 = Hips, rotation about the Y axis).
    second[0]["local_joints_rot"][0][0] = json::array({0.0, 1.0, 0.0});
    json both = json::array();
    both.push_back(first[0]);
    both.push_back(second[0]);

    const condition_tensors only_first = build_both("somaskel30", first, 4).raw;
    const condition_tensors only_second = build_both("somaskel30", second, 4).raw;
    const condition_tensors merged = build_both("somaskel30", both, 4).raw;
    reporter.check(merged.mask == only_second.mask, "duplicate frames: mask equals the later constraint's");
    bool all_equal = true;
    for (std::size_t dimension = 0; dimension < kSoma30Dim; ++dimension) {
        if (merged.mask[2 * kSoma30Dim + dimension] != 0.0F &&
            merged.observed[2 * kSoma30Dim + dimension] != only_second.observed[2 * kSoma30Dim + dimension]) {
            all_equal = false;
        }
    }
    reporter.check(all_equal, "duplicate frames: the second constraint wins on every masked cell");
    reporter.check(merged.observed[2 * kSoma30Dim + 0] == -7.25F &&
                       merged.observed[2 * kSoma30Dim + 1] == 1.75F &&
                       merged.observed[2 * kSoma30Dim + 2] == 3.5F,
                   "duplicate frames: smooth root comes from the later constraint");
    bool differs_from_first = false;
    for (std::size_t dimension = 0; dimension < kSoma30Dim; ++dimension) {
        if (only_first.mask[2 * kSoma30Dim + dimension] != 0.0F &&
            only_first.observed[2 * kSoma30Dim + dimension] != only_second.observed[2 * kSoma30Dim + dimension]) {
            differs_from_first = true;
        }
    }
    reporter.check(differs_from_first, "duplicate frames: the two source constraints really differ");
    // The heading of the winner is written (root rotation changes the hip
    // direction), and is not the first constraint's heading.
    reporter.check(merged.observed[2 * kSoma30Dim + 3] != only_first.observed[2 * kSoma30Dim + 3] ||
                       merged.observed[2 * kSoma30Dim + 4] != only_first.observed[2 * kSoma30Dim + 4],
                   "duplicate frames: heading comes from the later constraint");
}

void test_3d_quirk_conditioning(test_reporter& reporter) {
    const json constraints = json::array({{
        {"type", "root2d"},
        {"frame_indices", json::array({0})},
        {"smooth_root_2d", json::array({json::array({10.0, 20.0, 30.0})})},
    }});
    const condition_tensors raw = build_both("somaskel30", constraints, 2).raw;
    reporter.check(raw.observed[0] == 10.0F && raw.observed[2] == 20.0F,
                   "3-D quirk: smooth root written as (x, y) = (10, 20)");
    reporter.check(raw.mask[0] == 1.0F && raw.mask[1] == 0.0F && raw.mask[2] == 1.0F,
                   "3-D quirk: only x and z components are masked");
    reporter.check(raw.observed[1] == 0.0F, "3-D quirk: root y stays unwritten (raw zero)");
}

void test_validator(test_reporter& reporter) {
    const std::size_t frames = 2;
    const std::size_t dim = kSoma30Dim;
    std::vector<float> mask(frames * dim, 0.0F);
    const std::vector<std::int64_t> position_frames{0, 1};
    mask[0 * dim + 0] = 1.0F;
    mask[0 * dim + 2] = 1.0F;
    mask[1 * dim + 0] = 1.0F;
    mask[1 * dim + 2] = 1.0F;
    reporter.check(kimodo::detail::validate_global_positions_have_smooth_root(position_frames, mask, frames, dim)
                       .has_value(),
                   "validator: masked smooth root passes");
    mask[1 * dim + 2] = 0.0F;
    const std::expected<void, std::string> missing =
        kimodo::detail::validate_global_positions_have_smooth_root(position_frames, mask, frames, dim);
    reporter.check(!missing.has_value() &&
                       missing.error() ==
                           "For constraining global positions, the smooth root should also be constrained.",
                   "validator: exact upstream missing-smooth-root error message");
    // Also check the create_conditions plumbing: every JSON type that writes
    // global positions always writes the smooth root, so the real constraint
    // path never trips the guard (verified on the golden reference).
    const condition_tensors raw = build_both("somaskel30", golden_reference_constraints(), 4).raw;
    reporter.check(raw.mask[1 * kSoma30Dim + 0] == 1.0F && raw.mask[1 * kSoma30Dim + 2] == 1.0F,
                   "validator: fullbody constraints mask the smooth root for their frames");
}

void test_end_effector_masks(test_reporter& reporter) {
    const json constraints = json::parse(R"json([
      {
        "type": "end-effector",
        "frame_indices": [2],
        "local_joints_rot": [[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]],
        "root_positions": [[0.1, 0.9, 0.2]],
        "smooth_root_2d": [[0.1, 0.2]],
        "joint_names": ["LeftHand", "Hips"]
      }
    ])json");
    const condition_tensors raw = build_both("somaskel30", constraints, 3).raw;
    std::size_t masked = 0;
    for (std::size_t dimension = 0; dimension < kSoma30Dim; ++dimension) {
        masked += raw.mask[2 * kSoma30Dim + dimension] != 0.0F ? 1 : 0;
    }
    reporter.check(masked == 26, "EE: mask count = 3 + 2 + 3*3 + 2*6 = 26");
    const std::size_t local_begin = 5;
    const std::size_t rot_begin = 5 + 3 * kSoma30Joints;
    const std::array<std::int64_t, 3> pos_joints{13, 15, 0};
    const std::array<std::int64_t, 2> rot_joints{13, 0};
    bool pos_masked = true;
    for (const std::int64_t joint : pos_joints) {
        for (std::size_t component = 0; component < 3; ++component) {
            if (raw.mask[2 * kSoma30Dim + local_begin + joint * 3 + component] == 0.0F) {
                pos_masked = false;
            }
        }
    }
    bool rot_masked = true;
    for (const std::int64_t joint : rot_joints) {
        for (std::size_t component = 0; component < 6; ++component) {
            if (raw.mask[2 * kSoma30Dim + rot_begin + joint * 6 + component] == 0.0F) {
                rot_masked = false;
            }
        }
    }
    reporter.check(pos_masked, "EE: local positions masked for the position chain + Hips");
    reporter.check(rot_masked, "EE: global rotations masked for the chain head + Hips");
    reporter.check(raw.observed[2 * kSoma30Dim + rot_begin + 13 * 6 + 0] == 1.0F &&
                       raw.observed[2 * kSoma30Dim + rot_begin + 0 * 6 + 0] == 1.0F,
                   "EE: identity rotations produce identity cont6d");
    reporter.check(raw.observed[2 * kSoma30Dim + local_begin + 0 * 3 + 0] == 0.0F &&
                       raw.observed[2 * kSoma30Dim + local_begin + 0 * 3 + 1] == 0.9F,
                   "EE: Hips local position = root - smooth root");
}

void test_empty_frame_constraint(test_reporter& reporter) {
    // A zero-frame constraint produced by crop_move (upstream crop_move can
    // return one) is a valid no-op at conditioning time: it contributes empty
    // write lists, masks nothing, and leaves the raw observed buffer at zero.
    const kimodo::detail::skeleton_data& skeleton = soma30();
    const std::size_t joints = skeleton.joints();
    const json fullbody = json::array({{
        {"type", "fullbody"},
        {"frame_indices", json::array({2})},
        {"local_joints_rot", axis_angle_zeros(1, joints)},
        {"root_positions", json::array({json::array({0.1, 0.9, 0.2})})},
    }});
    std::expected<std::vector<kimodo::detail::constraint_set>, std::string> loaded =
        kimodo::detail::load_constraints_lst(skeleton, fullbody.dump());
    if (!loaded || loaded->size() != 1) {
        reporter.check(false, "empty-frame constraint: setup load failed");
        return;
    }
    std::expected<kimodo::detail::constraint_set, std::string> cropped =
        kimodo::detail::crop_move(skeleton, (*loaded)[0], 100, 200);
    if (!cropped || cropped->frames() != 0) {
        reporter.check(false, "empty-frame constraint: setup crop_move failed");
        return;
    }
    const std::array<kimodo::detail::constraint_set, 1> constraints{*cropped};
    std::expected<condition_tensors, std::string> raw = kimodo::detail::create_conditions(
        skeleton, constraints, 4, false, {}, {});
    reporter.check(raw.has_value() && raw->frames == 4 && raw->mask_true_count() == 0 &&
                       std::all_of(raw->observed.begin(), raw->observed.end(),
                                   [](float value) { return value == 0.0F; }),
                   "empty-frame constraint is a no-op (nothing masked, raw observed zero)");
    const feature_stats stats = kimodo::detail::canonical_feature_stats(kSoma30Dim);
    std::expected<condition_tensors, std::string> normalized = kimodo::detail::create_conditions(
        skeleton, constraints, 4, true, stats.mean, stats.std);
    bool normalize_zero = normalized.has_value();
    if (normalize_zero) {
        const std::vector<float> std_eps = kimodo::detail::normalization_std_eps(stats.std);
        for (std::size_t index = 0; index < normalized->observed.size(); ++index) {
            const float expected = (0.0F - stats.mean[index % kSoma30Dim]) / std_eps[index % kSoma30Dim];
            if (std::fabs(normalized->observed[index] - expected) > 1e-6F) {
                normalize_zero = false;
                break;
            }
        }
    }
    reporter.check(normalize_zero,
                   "empty-frame constraint normalized observed is normalize(0) everywhere");
}

void test_errors(test_reporter& reporter) {
    const kimodo::detail::skeleton_data& skeleton = soma30();
    const feature_stats stats = kimodo::detail::canonical_feature_stats(kSoma30Dim);
    // Out-of-range frame index.
    const json out_of_range = json::array({{
        {"type", "root2d"},
        {"frame_indices", json::array({5})},
        {"smooth_root_2d", json::array({json::array({0.0, 0.0})})},
    }});
    std::expected<condition_tensors, std::string> bounds = kimodo::detail::build_constraint_condition(
        "soma30", stats.mean, stats.std, out_of_range.dump(), 3, false);
    reporter.check(!bounds.has_value() && bounds.error().find("out of range") != std::string::npos,
                   "errors: frame index >= T is rejected with an out-of-range message");
    // Unresolved constraint set.
    std::expected<std::vector<kimodo::detail::constraint_set>, std::string> parsed =
        kimodo::detail::parse_constraints_json(out_of_range.dump());
    if (parsed) {
        std::expected<condition_tensors, std::string> unresolved = kimodo::detail::create_conditions(
            skeleton, *parsed, 6, false, std::span<const float>{}, std::span<const float>{});
        reporter.check(!unresolved.has_value() &&
                           unresolved.error().find("not resolved") != std::string::npos,
                       "errors: unresolved constraint set is rejected");
    } else {
        reporter.check(false, "errors: setup parse failed");
    }
    // Stats size mismatch when normalizing.
    const json valid = json::array({{
        {"type", "root2d"},
        {"frame_indices", json::array({0})},
        {"smooth_root_2d", json::array({json::array({0.0, 0.0})})},
    }});
    const std::vector<float> short_mean(3, 0.0F);
    std::expected<condition_tensors, std::string> bad_stats = kimodo::detail::build_constraint_condition(
        "soma30", short_mean, short_mean, valid.dump(), 2, true);
    reporter.check(!bad_stats.has_value() && bad_stats.error().find("normalization mean") != std::string::npos,
                   "errors: normalization stats size mismatch is rejected");
    // Unknown skeleton key.
    std::expected<condition_tensors, std::string> bad_skeleton = kimodo::detail::build_constraint_condition(
        "not-a-skeleton", stats.mean, stats.std, valid.dump(), 2, false);
    reporter.check(!bad_skeleton.has_value() &&
                       bad_skeleton.error().find("unknown skeleton key") != std::string::npos,
                   "errors: unknown skeleton key is rejected");
    // Invalid JSON.
    std::expected<condition_tensors, std::string> bad_json = kimodo::detail::build_constraint_condition(
        "soma30", stats.mean, stats.std, "{invalid", 2, false);
    reporter.check(!bad_json.has_value() && bad_json.error().find("invalid constraints JSON") != std::string::npos,
                   "errors: invalid constraints JSON is rejected");
}

void test_defensive_bounds(test_reporter& reporter) {
    const feature_stats stats = kimodo::detail::canonical_feature_stats(kSoma30Dim);
    const json ee = json::array({{
        {"type", "end-effector"},
        {"frame_indices", json::array({1})},
        {"local_joints_rot", axis_angle_zeros(1, kSoma30Joints)},
        {"root_positions", json::array({json::array({0.0, 0.9, 0.0})})},
        {"smooth_root_2d", json::array({json::array({0.0, 0.0})})},
        {"joint_names", json::array({"LeftHand", "Hips"})},
    }});
    std::expected<std::vector<kimodo::detail::constraint_set>, std::string> loaded =
        kimodo::detail::load_constraints_lst(soma30(), ee.dump());
    if (!loaded || loaded->size() != 1) {
        reporter.check(false, "bounds: setup could not resolve the end-effector fixture");
        return;
    }
    constexpr std::uint32_t kFrames = 4;
    const std::expected<condition_tensors, std::string> baseline =
        kimodo::detail::create_conditions(soma30(), *loaded, kFrames, false, std::span<const float>{},
                                          std::span<const float>{});
    reporter.check(baseline.has_value(), "bounds: baseline end-effector condition builds");
    if (!baseline) {
        return;
    }
    auto expect_error = [&](const std::vector<kimodo::detail::constraint_set>& constraints,
                            std::string_view needle, const std::string& label) {
        const std::expected<condition_tensors, std::string> result =
            kimodo::detail::create_conditions(soma30(), constraints, kFrames, false, std::span<const float>{},
                                              std::span<const float>{});
        reporter.check(!result.has_value() && text_contains(result.error(), needle),
                       label + " (error: " + (result ? std::string("<none>") : result.error()) + ")");
    };
    // Public pos_indices / rot_indices are trusted by the writer: out-of-range
    // or negative joint indices must be rejected (no out-of-bounds read/write).
    std::vector<kimodo::detail::constraint_set> tampered = *loaded;
    tampered[0].pos_indices[0] = static_cast<std::int64_t>(kSoma30Joints);
    expect_error(tampered, "position joint index", "bounds: out-of-range pos_indices is rejected");
    tampered = *loaded;
    tampered[0].pos_indices[0] = -1;
    expect_error(tampered, "position joint index", "bounds: negative pos_indices is rejected");
    tampered = *loaded;
    tampered[0].rot_indices[0] = static_cast<std::int64_t>(kSoma30Joints);
    expect_error(tampered, "rotation joint index", "bounds: out-of-range rot_indices is rejected");
    tampered = *loaded;
    tampered[0].rot_indices[0] = -1;
    expect_error(tampered, "rotation joint index", "bounds: negative rot_indices is rejected");
    tampered = *loaded;
    tampered[0].frame_indices[0] = -2;
    expect_error(tampered, "out of range", "bounds: negative frame index is rejected");

    // Bounds-checked row/sample views never form an invalid std::span.
    const condition_tensors& tensors = *baseline;
    reporter.check(tensors.observed_frame(0).size() == kSoma30Dim &&
                       tensors.mask_frame(0).size() == kSoma30Dim,
                   "bounds: observed_frame/mask_frame valid rows have motion_dim values");
    reporter.check(tensors.observed_frame(kFrames).empty() && tensors.observed_frame(1000000).empty() &&
                       tensors.mask_frame(kFrames).empty(),
                   "bounds: observed_frame/mask_frame out-of-range frames return an empty span");
    std::expected<kimodo::detail::condition_batch, std::string> batch =
        kimodo::detail::create_conditions_batched_shared(soma30(), *loaded, std::vector<std::uint32_t>{2}, false,
                                                         std::span<const float>{}, std::span<const float>{});
    reporter.check(batch.has_value() && batch->observed_sample(0).size() == 2 * kSoma30Dim,
                   "bounds: batch sample view of a valid sample has frames * motion_dim values");
    reporter.check(batch.has_value() && batch->observed_sample(1).empty() && batch->mask_sample(1).empty() &&
                       batch->observed_sample(1000).empty(),
                   "bounds: batch sample views out of range return an empty span");
    (void)stats;
}

void test_empty_and_normalization_relationship(test_reporter& reporter) {
    const feature_stats stats = kimodo::detail::canonical_feature_stats(kSoma30Dim);
    const json empty = json::array();
    const condition_tensors raw = build_both("somaskel30", empty, 6).raw;
    const condition_tensors normalized = build_both("somaskel30", empty, 6).normalized;
    reporter.check(raw.observed.size() == 6 * kSoma30Dim &&
                       std::all_of(raw.observed.begin(), raw.observed.end(), [](float value) { return value == 0.0F; }),
                   "empty constraints: raw observed is all zeros");
    reporter.check(std::all_of(raw.mask.begin(), raw.mask.end(), [](float value) { return value == 0.0F; }),
                   "empty constraints: mask is all false");
    const std::vector<float> std_eps = kimodo::detail::normalization_std_eps(stats.std);
    bool normalized_ok = true;
    for (std::size_t dimension = 0; dimension < kSoma30Dim; ++dimension) {
        const float expected = (0.0F - stats.mean[dimension]) / std_eps[dimension];
        if (normalized.observed[dimension] != expected) {
            normalized_ok = false;
        }
    }
    reporter.check(normalized_ok, "empty constraints: normalized observed is normalize(0) for every cell");
    // Normalization of a real condition: masked and unmasked cells both follow
    // (x - mean) / std_eps.
    const built_condition condition = build_both("somaskel30", golden_reference_constraints(), 4);
    bool relationship_ok = true;
    for (std::size_t cell = 0; cell < condition.raw.observed.size(); ++cell) {
        const std::size_t dimension = cell % kSoma30Dim;
        const float expected =
            (condition.raw.observed[cell] - stats.mean[dimension]) / std_eps[dimension];
        if (std::fabs(condition.normalized.observed[cell] - expected) > 1e-6F) {
            relationship_ok = false;
        }
    }
    reporter.check(relationship_ok, "normalization: observed_norm == (observed_raw - mean) / std_eps everywhere");
}

void test_batched_shared(test_reporter& reporter) {
    const feature_stats stats = kimodo::detail::canonical_feature_stats(kSoma30Dim);
    const json constraints = golden_reference_constraints();
    std::expected<std::vector<kimodo::detail::constraint_set>, std::string> parsed =
        kimodo::detail::parse_constraints_json(constraints.dump());
    if (!parsed) {
        reporter.check(false, "batched: setup parse failed");
        return;
    }
    if (!kimodo::detail::resolve_constraints(soma30(), *parsed)) {
        reporter.check(false, "batched: setup resolve failed");
        return;
    }
    const std::vector<std::uint32_t> lengths{2, 5};
    std::expected<kimodo::detail::condition_batch, std::string> batch =
        kimodo::detail::create_conditions_batched_shared(soma30(), *parsed, lengths, true, stats.mean, stats.std);
    reporter.check(batch.has_value() && batch->batch == 2 && batch->frames == 5 &&
                       batch->observed.size() == 2 * 5 * kSoma30Dim,
                   "batched: shared constraints broadcast to [batch, max(lengths), D]");
    if (batch.has_value()) {
        const std::expected<condition_tensors, std::string> single =
            kimodo::detail::create_conditions(soma30(), *parsed, 5, true, stats.mean, stats.std);
        reporter.check(single.has_value() &&
                           std::vector<float>(batch->observed.begin(), batch->observed.begin() + 5 * kSoma30Dim) ==
                               single->observed,
                       "batched: sample 0 equals the single-sample condition");
        reporter.check(batch->mask_sample(1).size() == 5 * kSoma30Dim,
                       "batched: mask_sample has T * D cells");
    }
    reporter.check(!kimodo::detail::create_conditions_batched_shared(soma30(), *parsed,
                                                                     std::span<const std::uint32_t>{}, true,
                                                                     stats.mean, stats.std)
                        .has_value(),
                   "batched: empty lengths are rejected");
    // End-to-end batched build convenience (parses + resolves + batches).
    std::expected<kimodo::detail::condition_batch, std::string> end_to_end =
        kimodo::detail::build_constraint_condition_batched("somaskel30", stats.mean, stats.std,
                                                           constraints.dump(), lengths, true);
    reporter.check(end_to_end.has_value() && batch.has_value() && end_to_end->batch == 2 &&
                       end_to_end->frames == 5 && end_to_end->observed == batch->observed &&
                       end_to_end->mask == batch->mask,
                   "batched: build_constraint_condition_batched matches the explicit path");
    std::expected<kimodo::detail::condition_batch, std::string> bad_key =
        kimodo::detail::build_constraint_condition_batched("nope", stats.mean, stats.std, constraints.dump(),
                                                           lengths, true);
    reporter.check(!bad_key.has_value() && bad_key.error().find("unknown skeleton key") != std::string::npos,
                   "batched: unknown skeleton key is rejected");
}

void test_request_limits(test_reporter& reporter) {
    // P-11 regression: the public conditioning API must reject requests that
    // would either allocate absurd amounts of memory (bad_alloc escaping the
    // library) or, on a 32-bit size_t, wrap the frames * motion_dim product.
    const kimodo::detail::skeleton_data& skeleton = soma30();
    std::expected<condition_tensors, std::string> oversized = kimodo::detail::create_conditions(
        skeleton, std::span<const kimodo::detail::constraint_set>{},
        kimodo::detail::kMaxConditionFrames + 1, false, std::span<const float>{},
        std::span<const float>{});
    reporter.check(!oversized && oversized.error().find("exceeds the supported maximum") != std::string::npos,
                   "limits: create_conditions rejects frames above the maximum");
    std::vector<std::uint32_t> long_lengths{kimodo::detail::kMaxConditionFrames + 1};
    std::expected<kimodo::detail::condition_batch, std::string> long_batch =
        kimodo::detail::create_conditions_batched_shared(
            skeleton, std::span<const kimodo::detail::constraint_set>{}, long_lengths, false,
            std::span<const float>{}, std::span<const float>{});
    reporter.check(!long_batch && long_batch.error().find("exceeds the supported maximum") != std::string::npos,
                   "limits: batched conditioning rejects oversized sample lengths");
    std::vector<std::uint32_t> too_many_lengths(kimodo::detail::kMaxConditionBatch + 1, 1);
    std::expected<kimodo::detail::condition_batch, std::string> big_batch =
        kimodo::detail::create_conditions_batched_shared(
            skeleton, std::span<const kimodo::detail::constraint_set>{}, too_many_lengths, false,
            std::span<const float>{}, std::span<const float>{});
    reporter.check(!big_batch && big_batch.error().find("batch size") != std::string::npos,
                   "limits: batched conditioning rejects an oversized batch");
}

void test_build_api(test_reporter& reporter) {
    const feature_stats stats = kimodo::detail::canonical_feature_stats(kSoma30Dim);
    const json constraints = golden_reference_constraints();
    std::expected<kimodo::detail::constraint_condition_build, std::string> detailed =
        kimodo::detail::build_constraint_condition_detailed("soma30", constraints.dump(), 4, stats.mean, stats.std,
                                                           false);
    reporter.check(detailed.has_value() && detailed->constraints.size() == 2 &&
                       detailed->tensors.frames == 4 && detailed->tensors.motion_dim == kSoma30Dim,
                   "build API: detailed build returns resolved constraints and tensors (alias soma30)");
    if (detailed) {
        reporter.check(detailed->constraints[0].type == kimodo::detail::constraint_type::fullbody &&
                           detailed->constraints[1].type == kimodo::detail::constraint_type::end_effector,
                       "build API: resolved constraints keep JSON list order");
    }
    std::expected<condition_tensors, std::string> plain = kimodo::detail::build_constraint_condition(
        "somaskel30", stats.mean, stats.std, constraints.dump(), 4, true);
    reporter.check(plain.has_value() && plain->normalized && plain->mask_true_count() == 121,
                   "build API: plain build with canonical name, normalized, mask_true = 95 + 26");
}

void test_overlap_warnings(test_reporter& reporter) {
    const feature_stats stats = kimodo::detail::canonical_feature_stats(kSoma30Dim);

    auto find_warning = [](const condition_tensors& tensors, std::string_view feature,
                           std::string_view field) -> const kimodo::detail::constraint_warning* {
        for (const kimodo::detail::constraint_warning& warning : tensors.warnings) {
            if (warning.feature == feature && warning.field == field) {
                return &warning;
            }
        }
        return nullptr;
    };

    // EE + fullbody on the same frame with deliberately different root, smooth
    // root, heading and limb pose.  Conditioning keeps JSON last-wins (the EE
    // constraint), while Python post-processing would pick fullbody; the
    // conflict must produce warnings without changing observed/mask.
    json fullbody = json::array({{
        {"type", "fullbody"},
        {"frame_indices", json::array({2})},
        {"local_joints_rot", axis_angle_zeros(1, kSoma30Joints)},
        {"root_positions", json::array({json::array({0.0, 0.9, 0.0})})},
        {"smooth_root_2d", json::array({json::array({1.0, 2.0})})},
    }});
    json left_hand = json::array({{
        {"type", "left-hand"},
        {"frame_indices", json::array({2})},
        {"local_joints_rot", axis_angle_zeros(1, kSoma30Joints)},
        {"root_positions", json::array({json::array({5.0, 1.0, 5.0})})},
        {"smooth_root_2d", json::array({json::array({3.0, 4.0})})},
    }});
    left_hand[0]["local_joints_rot"][0][0] = json::array({0.0, 1.0, 0.0});

    auto build = [&](const json& constraints) {
        return kimodo::detail::build_constraint_condition_detailed(
            "somaskel30", constraints.dump(), 4, stats.mean, stats.std, false);
    };

    const auto forward = build(json::array({fullbody[0], left_hand[0]}));
    reporter.check(forward.has_value(), "overlap: EE + fullbody build succeeds");
    if (forward) {
        const condition_tensors& tensors = forward->tensors;
        reporter.check(!tensors.warnings.empty(),
                       "overlap: conflicting EE + fullbody emits structured warnings");
        const auto* smooth_warning = find_warning(tensors, "smooth_root_pos", "smooth_root_2d");
        const auto* root_y_warning = find_warning(tensors, "smooth_root_pos", "root_y_pos");
        const auto* heading_warning = find_warning(tensors, "global_root_heading", "global_root_heading");
        const auto* position_warning =
            find_warning(tensors, "local_joints_positions", "global_joints_positions");
        reporter.check(smooth_warning != nullptr && root_y_warning != nullptr && heading_warning != nullptr &&
                           position_warning != nullptr,
                       "overlap: warnings cover smooth root, root y, heading and local positions");
        if (smooth_warning != nullptr) {
            reporter.check(smooth_warning->code == "overlapping_constraint_targets" && smooth_warning->frame == 2 &&
                               smooth_warning->winning_constraint == 1 &&
                               smooth_warning->constraint_indices == std::vector<std::size_t>{0, 1} &&
                               text_contains(smooth_warning->message, "constraint[0] (fullbody)") &&
                               text_contains(smooth_warning->message, "constraint[1] (left-hand)") &&
                               text_contains(smooth_warning->message, "last JSON entry") &&
                               text_contains(smooth_warning->message, "end-effector < root2d < fullbody"),
                           "overlap: smooth-root warning is structured and explains both paths");
        }
        if (position_warning != nullptr) {
            reporter.check(position_warning->joints == std::vector<std::int64_t>{13, 15},
                           "overlap: local-position warning lists the conflicting left-hand chain joints");
        }
        // Numerical last-wins behavior is unchanged: frame 2 smooth root,
        // root y and heading come from the second (EE) constraint.
        const std::size_t frame = 2 * kSoma30Dim;
        const auto& resolved_ee = forward->constraints[1];
        check_value(reporter, tensors.observed[frame + 0], resolved_ee.resolved_smooth_root_2d[0], 0.0F,
                    "overlap: smooth root x uses last JSON entry (EE)");
        check_value(reporter, tensors.observed[frame + 1], resolved_ee.root_y_pos[0], 0.0F,
                    "overlap: root y uses last JSON entry (EE)");
        check_value(reporter, tensors.observed[frame + 2], resolved_ee.resolved_smooth_root_2d[1], 0.0F,
                    "overlap: smooth root z uses last JSON entry (EE)");
        const std::size_t local_begin = 5;
        const std::size_t joint13_global = 13 * 3;
        check_value(reporter, tensors.observed[frame + local_begin + 13 * 3 + 0],
                    resolved_ee.global_joints_positions[joint13_global + 0] -
                        resolved_ee.resolved_smooth_root_2d[0],
                    0.0F, "overlap: local position x uses last JSON entry (EE)");
        check_value(reporter, tensors.observed[frame + local_begin + 13 * 3 + 2],
                    resolved_ee.global_joints_positions[joint13_global + 2] -
                        resolved_ee.resolved_smooth_root_2d[1],
                    0.0F, "overlap: local position z uses last JSON entry (EE)");
    }

    const auto reverse = build(json::array({left_hand[0], fullbody[0]}));
    reporter.check(reverse.has_value(), "overlap: reversed EE + fullbody build succeeds");
    if (reverse) {
        reporter.check(reverse->tensors.warnings.size() == forward->tensors.warnings.size() &&
                           !reverse->tensors.warnings.empty(),
                       "overlap: swapped order keeps the same conflict set");
        const auto* smooth_warning = find_warning(reverse->tensors, "smooth_root_pos", "smooth_root_2d");
        reporter.check(smooth_warning != nullptr && smooth_warning->winning_constraint == 1 &&
                           text_contains(smooth_warning->message, "constraint[1] (fullbody)"),
                       "overlap: swapped order reports fullbody as the conditioning winner");
        const std::size_t frame = 2 * kSoma30Dim;
        const auto& resolved_fullbody = reverse->constraints[1];
        check_value(reporter, reverse->tensors.observed[frame + 0],
                    resolved_fullbody.resolved_smooth_root_2d[0], 0.0F,
                    "overlap: swapped order writes fullbody smooth root x (last JSON entry)");
        check_value(reporter, reverse->tensors.observed[frame + 1], resolved_fullbody.root_y_pos[0], 0.0F,
                    "overlap: swapped order writes fullbody root y (last JSON entry)");
    }

    // Batched shared conditioning copies the warnings.
    if (forward) {
        const std::vector<std::uint32_t> lengths{2, 4};
        const std::expected<kimodo::detail::condition_batch, std::string> batch =
            kimodo::detail::create_conditions_batched_shared(soma30(), forward->constraints, lengths, false, {},
                                                             {});
        reporter.check(batch.has_value() && batch->warnings.size() == forward->tensors.warnings.size() &&
                           !batch->warnings.empty(),
                       "overlap: batched shared conditioning propagates warnings");
    }

    // root2d + fullbody conflicting smooth root on the same frame.
    json fullbody_root = json::array({{
        {"type", "fullbody"},
        {"frame_indices", json::array({0})},
        {"local_joints_rot", axis_angle_zeros(1, kSoma30Joints)},
        {"root_positions", json::array({json::array({0.0, 0.9, 0.0})})},
        {"smooth_root_2d", json::array({json::array({0.0, 0.0})})},
    }});
    json root_path = json::array({{
        {"type", "root2d"},
        {"frame_indices", json::array({0})},
        {"smooth_root_2d", json::array({json::array({2.0, 3.0})})},
    }});
    const auto mixed = build(json::array({fullbody_root[0], root_path[0]}));
    reporter.check(mixed.has_value(), "overlap: root2d + fullbody build succeeds");
    if (mixed) {
        const auto* smooth_warning = find_warning(mixed->tensors, "smooth_root_pos", "smooth_root_2d");
        reporter.check(smooth_warning != nullptr && smooth_warning->frame == 0 &&
                           smooth_warning->winning_constraint == 1 &&
                           smooth_warning->constraint_indices == std::vector<std::size_t>{0, 1},
                       "overlap: root2d + fullbody conflicting root warns with the last JSON winner");
        check_value(reporter, mixed->tensors.observed[0], 2.0F, 0.0F,
                    "overlap: root2d + fullbody smooth root x follows last JSON entry");
        check_value(reporter, mixed->tensors.observed[1], 0.9F, 0.0F,
                    "overlap: root2d + fullbody root y still comes from fullbody");
        check_value(reporter, mixed->tensors.observed[2], 3.0F, 0.0F,
                    "overlap: root2d + fullbody smooth root z follows last JSON entry");
    }

    // Non-conflicting overlap: two EEs on the same frame with identical shared
    // root/smooth-root/heading and disjoint limb chains must not warn.
    json left_pose = json::array({{
        {"type", "left-hand"},
        {"frame_indices", json::array({3})},
        {"local_joints_rot", axis_angle_zeros(1, kSoma30Joints)},
        {"root_positions", json::array({json::array({0.0, 0.9, 0.0})})},
        {"smooth_root_2d", json::array({json::array({0.1, 0.2})})},
    }});
    json right_pose = json::array({{
        {"type", "right-hand"},
        {"frame_indices", json::array({3})},
        {"local_joints_rot", axis_angle_zeros(1, kSoma30Joints)},
        {"root_positions", json::array({json::array({0.0, 0.9, 0.0})})},
        {"smooth_root_2d", json::array({json::array({0.1, 0.2})})},
    }});
    left_pose[0]["local_joints_rot"][0][12] = json::array({0.0, 0.4, 0.0});
    right_pose[0]["local_joints_rot"][0][18] = json::array({0.0, -0.4, 0.0});
    const auto disjoint = build(json::array({left_pose[0], right_pose[0]}));
    reporter.check(disjoint.has_value() && disjoint->tensors.warnings.empty(),
                   "overlap: disjoint EE limbs with identical shared root/heading emit no false warnings");

    // Same disjoint limb chains but different root rotation (different heading):
    // conditioning and post-processing disagree on the shared heading target.
    json right_pose_rotated = right_pose[0];
    right_pose_rotated["local_joints_rot"][0][0] = json::array({0.0, 0.6, 0.0});
    const auto ee_heading_conflict = build(json::array({left_pose[0], right_pose_rotated}));
    reporter.check(ee_heading_conflict.has_value(), "overlap: rotated-EE pair build succeeds");
    if (ee_heading_conflict) {
        const auto* heading_warning =
            find_warning(ee_heading_conflict->tensors, "global_root_heading", "global_root_heading");
        const auto* smooth_warning =
            find_warning(ee_heading_conflict->tensors, "smooth_root_pos", "smooth_root_2d");
        reporter.check(heading_warning != nullptr && smooth_warning == nullptr &&
                           heading_warning->frame == 3 &&
                           heading_warning->constraint_indices == std::vector<std::size_t>{0, 1} &&
                           text_contains(heading_warning->message, "left-hand") &&
                           text_contains(heading_warning->message, "right-hand"),
                       "overlap: two EEs with different shared heading warn even when limb chains are disjoint");
    }

    // Two identical fullbody constraints write identical values: no warning.
    const auto duplicate = build(json::array({fullbody[0], fullbody[0]}));
    reporter.check(duplicate.has_value() && duplicate->tensors.warnings.empty(),
                   "overlap: identical duplicate constraints emit no warnings");
}

void test_non_finite_conditioning(test_reporter& reporter) {
    const feature_stats stats = kimodo::detail::canonical_feature_stats(kSoma30Dim);
    const kimodo::detail::skeleton_data& skeleton = soma30();

    json fullbody_doc = json::array({{
        {"type", "fullbody"},
        {"frame_indices", json::array({1})},
        {"local_joints_rot", axis_angle_zeros(1, kSoma30Joints)},
        {"root_positions", json::array({json::array({0.1, 0.9, 0.2})})},
        {"smooth_root_2d", json::array({json::array({0.1, 0.2})})},
    }});
    std::expected<std::vector<kimodo::detail::constraint_set>, std::string> loaded =
        kimodo::detail::load_constraints_lst(skeleton, fullbody_doc.dump());
    reporter.check(loaded.has_value() && loaded->size() == 1, "non-finite conditioning: setup load");
    if (loaded && loaded->size() == 1) {
        auto expect_create_error = [&](const kimodo::detail::constraint_set& constraint,
                                       std::initializer_list<std::string_view> needles,
                                       const std::string& label) {
            const std::array<kimodo::detail::constraint_set, 1> one{constraint};
            const std::expected<condition_tensors, std::string> result =
                kimodo::detail::create_conditions(skeleton, one, 4, false, {}, {});
            bool ok = !result.has_value();
            if (ok) {
                for (const std::string_view needle : needles) {
                    ok = ok && text_contains(result.error(), needle);
                }
            }
            reporter.check(ok, label + " (error: " + (result ? std::string("<none>") : result.error()) + ")");
        };

        {
            kimodo::detail::constraint_set mutated = (*loaded)[0];
            mutated.resolved_smooth_root_2d[0] = std::numeric_limits<float>::infinity();
            expect_create_error(mutated,
                                {"constraint[0]", "fullbody", "resolved_smooth_root_2d", "frame 0",
                                 "not finite"},
                                "non-finite conditioning: smooth root is rejected before writing");
        }
        {
            kimodo::detail::constraint_set mutated = (*loaded)[0];
            mutated.root_y_pos[0] = std::numeric_limits<float>::quiet_NaN();
            expect_create_error(mutated, {"constraint[0]", "fullbody", "root_y_pos", "frame 0", "not finite"},
                                "non-finite conditioning: root y is rejected");
        }
        {
            kimodo::detail::constraint_set mutated = (*loaded)[0];
            mutated.heading_cos_sin[1] = std::numeric_limits<float>::infinity();
            expect_create_error(mutated,
                                {"constraint[0]", "fullbody", "heading_cos_sin", "frame 0", "component 1",
                                 "not finite"},
                                "non-finite conditioning: heading is rejected");
        }
        {
            kimodo::detail::constraint_set mutated = (*loaded)[0];
            mutated.global_joints_positions[2] = std::numeric_limits<float>::quiet_NaN();
            expect_create_error(mutated,
                                {"constraint[0]", "fullbody", "global_joints_positions", "frame 0",
                                 "joint 0", "component 2", "not finite"},
                                "non-finite conditioning: global positions are rejected");
        }
        {
            kimodo::detail::constraint_set mutated = (*loaded)[0];
            mutated.global_joints_rots[1] = std::numeric_limits<float>::infinity();
            expect_create_error(mutated,
                                {"constraint[0]", "fullbody", "global_joints_rots", "frame 0", "joint 0",
                                 "component 1", "not finite"},
                                "non-finite conditioning: global rotations are rejected");
        }
    }

    // Control-flow paths that overflow float32 only when combining finite
    // values: local position subtraction and normalization.
    json overflow_local_doc = json::array({{
        {"type", "fullbody"},
        {"frame_indices", json::array({0})},
        {"local_joints_rot", axis_angle_zeros(1, kSoma30Joints)},
        {"root_positions", json::array({json::array({3.0e38, 0.9, -3.0e38})})},
        {"smooth_root_2d", json::array({json::array({-3.0e38, 3.0e38})})},
    }});
    const std::expected<condition_tensors, std::string> local_overflow =
        kimodo::detail::build_constraint_condition("somaskel30", stats.mean, stats.std, overflow_local_doc.dump(),
                                                   2, false);
    reporter.check(!local_overflow &&
                       text_contains(local_overflow.error(), "constraint[0]") &&
                       text_contains(local_overflow.error(), "local_joints_positions") &&
                       text_contains(local_overflow.error(), "frame 0") &&
                       text_contains(local_overflow.error(), "joint 0") &&
                       text_contains(local_overflow.error(), "not finite"),
                   "non-finite conditioning: local position subtraction overflow is rejected "
                   "(error: " +
                       (local_overflow ? std::string("<none>") : local_overflow.error()) + ")");

    json normalization_doc = json::array({{
        {"type", "root2d"},
        {"frame_indices", json::array({0})},
        {"smooth_root_2d", json::array({json::array({3.0e38, 0.0})})},
    }});
    const std::expected<condition_tensors, std::string> normalize_overflow =
        kimodo::detail::build_constraint_condition("somaskel30", stats.mean, stats.std, normalization_doc.dump(),
                                                   2, true);
    reporter.check(!normalize_overflow &&
                       text_contains(normalize_overflow.error(), "normalize_observed") &&
                       text_contains(normalize_overflow.error(), "not finite"),
                   "non-finite conditioning: normalization overflow is rejected "
                   "(error: " +
                       (normalize_overflow ? std::string("<none>") : normalize_overflow.error()) + ")");
}

} // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    test_reporter reporter;
    try {
        test_layout(reporter);
        test_normalization_math(reporter);
        test_golden_reference(reporter);
        test_duplicate_last_wins(reporter);
        test_3d_quirk_conditioning(reporter);
        test_validator(reporter);
        test_end_effector_masks(reporter);
        test_empty_frame_constraint(reporter);
        test_errors(reporter);
        test_defensive_bounds(reporter);
        test_empty_and_normalization_relationship(reporter);
        test_batched_shared(reporter);
        test_request_limits(reporter);
        test_build_api(reporter);
        test_overlap_warnings(reporter);
        test_non_finite_conditioning(reporter);
    } catch (const std::exception& exception) {
        std::printf("[FAIL] unexpected exception: %s\n", exception.what());
        return 1;
    }
    return reporter.finish("kimodo-constraint-conditioning-test");
}