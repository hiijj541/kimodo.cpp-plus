// SPDX-FileCopyrightText: Copyright (c) 2026 LocalAI authors.
// SPDX-License-Identifier: Apache-2.0
//
// Unit tests for src/constraint/constraints_json.{hpp,cpp}: JSON parsing,
// per-type from_dict resolution (FK, SOMA 30<->77, smooth-root fallback, 3-D
// quirk, end-effector expansion) and crop_move. These tests are
// dependency-free (no golden files); the cross-implementation parity tests live
// in conditioning_golden_test.cpp.

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "conditioning.hpp"
#include "constraints_json.hpp"
#include "fk.hpp"
#include "golden_io.hpp"
#include "math3d.hpp"
#include "skeleton_data.hpp"

namespace {

using json = nlohmann::json;
using kimodo::detail::constraint_set;
using kimodo::detail::constraint_type;
using kimodo::detail::find_skeleton_data;
using kimodo::detail::fk_output;
using kimodo::detail::forward_kinematics;
using kimodo::detail::skeleton_data;
using kimodo::test::test_reporter;

const skeleton_data& get_skeleton(std::string_view key) {
    const skeleton_data* skeleton = find_skeleton_data(key);
    if (skeleton == nullptr) {
        throw std::runtime_error("unknown skeleton in test: " + std::string(key));
    }
    return *skeleton;
}

std::vector<constraint_set> load_ok(const skeleton_data& skeleton, const json& document) {
    std::expected<std::vector<constraint_set>, std::string> loaded =
        kimodo::detail::load_constraints_lst(skeleton, document.dump());
    if (!loaded) {
        throw std::runtime_error("load_constraints_lst failed: " + loaded.error());
    }
    return std::move(*loaded);
}

std::string load_error_text(const skeleton_data& skeleton, std::string_view text) {
    std::expected<std::vector<constraint_set>, std::string> loaded =
        kimodo::detail::load_constraints_lst(skeleton, text);
    if (loaded) {
        return {};
    }
    return loaded.error();
}

std::string load_error(const skeleton_data& skeleton, const json& document) {
    std::expected<std::vector<constraint_set>, std::string> loaded =
        kimodo::detail::load_constraints_lst(skeleton, document.dump());
    if (loaded) {
        return {};
    }
    return loaded.error();
}

bool contains(std::string_view text, std::string_view needle) {
    return text.find(needle) != std::string_view::npos;
}

void check_error(test_reporter& reporter, const skeleton_data& skeleton, const json& document,
                 std::string_view needle, const std::string& label) {
    const std::string error = load_error(skeleton, document);
    reporter.check(!error.empty() && contains(error, needle),
                   label + " (error: " + (error.empty() ? std::string("<none>") : error) + ")");
}

json axis_angle_block(std::size_t frames, std::size_t joints, double value = 0.0) {
    json block = json::array();
    for (std::size_t frame = 0; frame < frames; ++frame) {
        json row = json::array();
        for (std::size_t joint = 0; joint < joints; ++joint) {
            row.push_back(json::array({value, 0.0, 0.0}));
        }
        block.push_back(std::move(row));
    }
    return block;
}

json root_positions_block(std::initializer_list<std::array<double, 3>> positions) {
    json block = json::array();
    for (const std::array<double, 3>& position : positions) {
        block.push_back(json::array({position[0], position[1], position[2]}));
    }
    return block;
}

json smooth_block(std::initializer_list<std::array<double, 2>> values) {
    json block = json::array();
    for (const std::array<double, 2>& value : values) {
        block.push_back(json::array({value[0], value[1]}));
    }
    return block;
}

void test_root2d(test_reporter& reporter) {
    const skeleton_data& soma30 = get_skeleton("somaskel30");
    const json document = json::array({{
        {"type", "root2d"},
        {"frame_indices", json::array({2, 5})},
        {"smooth_root_2d", smooth_block({{10.0, 20.0}, {11.0, 21.0}})},
        {"global_root_heading", json::array({json::array({1.0, 0.0}), json::array({0.0, 1.0})})},
    }});
    const std::vector<constraint_set> constraints = load_ok(soma30, document);
    reporter.check(constraints.size() == 1, "root2d: one constraint parsed");
    if (constraints.size() != 1) {
        return;
    }
    const constraint_set& constraint = constraints[0];
    reporter.check(constraint.type == constraint_type::root2d, "root2d: type");
    reporter.check(constraint.frames() == 2, "root2d: frame count");
    reporter.check(constraint.resolved, "root2d: resolved");
    reporter.check(constraint.has_heading, "root2d: json heading kept");
    reporter.check(constraint.resolved_smooth_root_2d.size() == 4 &&
                       constraint.resolved_smooth_root_2d[0] == 10.0F &&
                       constraint.resolved_smooth_root_2d[1] == 20.0F &&
                       constraint.resolved_smooth_root_2d[2] == 11.0F &&
                       constraint.resolved_smooth_root_2d[3] == 21.0F,
                   "root2d: resolved smooth root = JSON values");
    reporter.check(constraint.heading_cos_sin.size() == 4 && constraint.heading_cos_sin[0] == 1.0F &&
                       constraint.heading_cos_sin[3] == 1.0F,
                   "root2d: heading = JSON cos/sin");
    reporter.check(constraint.global_joints_positions.empty() && constraint.global_joints_rots.empty(),
                   "root2d: never runs FK");

    // No JSON heading: nothing is constrained beyond smooth root x/z.
    const json without_heading = json::array({{
        {"type", "root2d"},
        {"frame_indices", json::array({0})},
        {"smooth_root_2d", json::array({json::array({1.0, 2.0})})},
    }});
    const std::vector<constraint_set> plain = load_ok(soma30, without_heading);
    reporter.check(plain.size() == 1 && !plain[0].has_heading, "root2d: absent heading stays unconstrained");

    // 3-component smooth_root_2d quirk: columns (0, 1) = (x, y) are kept.
    const json quirk = json::array({{
        {"type", "root2d"},
        {"frame_indices", json::array({0, 1})},
        {"smooth_root_2d", json::array({json::array({10.0, 20.0, 30.0}), json::array({11.0, 21.0, 31.0})})},
    }});
    const std::vector<constraint_set> quirky = load_ok(soma30, quirk);
    reporter.check(quirky.size() == 1 && quirky[0].smooth_root_2d_was_3d, "root2d: 3-D quirk flag set");
    reporter.check(quirky.size() == 1 && quirky[0].resolved_smooth_root_2d.size() == 4 &&
                       quirky[0].resolved_smooth_root_2d[0] == 10.0F &&
                       quirky[0].resolved_smooth_root_2d[1] == 20.0F &&
                       quirky[0].resolved_smooth_root_2d[2] == 11.0F &&
                       quirky[0].resolved_smooth_root_2d[3] == 21.0F,
                   "root2d: 3-D quirk keeps columns [0, 1] = (x, y), not (x, z)");
}

void test_fullbody(test_reporter& reporter) {
    const skeleton_data& soma30 = get_skeleton("somaskel30");
    const std::size_t joints = soma30.joints();
    const json document = json::array({{
        {"type", "fullbody"},
        {"frame_indices", json::array({1, 3})},
        {"local_joints_rot", axis_angle_block(2, joints)},
        {"root_positions", root_positions_block({{0.1, 0.9, 0.2}, {-0.5, 1.1, 0.7}})},
    }});
    const std::vector<constraint_set> constraints = load_ok(soma30, document);
    reporter.check(constraints.size() == 1, "fullbody: one constraint parsed");
    if (constraints.size() != 1) {
        return;
    }
    const constraint_set& constraint = constraints[0];
    reporter.check(constraint.resolved && constraint.frames() == 2, "fullbody: resolved with 2 frames");
    reporter.check(constraint.global_joints_positions.size() == 2 * joints * 3, "fullbody: FK positions stored");
    reporter.check(constraint.global_joints_rots.size() == 2 * joints * 9, "fullbody: FK rotations stored");
    // Identity local rotations + root translation: the FK root is exactly the
    // requested root translation (recentered neutral root is zero).
    const std::size_t root = static_cast<std::size_t>(soma30.root_idx);
    reporter.check(constraint.global_joints_positions[(0 * joints + root) * 3 + 0] == 0.1F &&
                       constraint.global_joints_positions[(0 * joints + root) * 3 + 1] == 0.9F &&
                       constraint.global_joints_positions[(0 * joints + root) * 3 + 2] == 0.2F,
                   "fullbody: FK root equals JSON root position");
    // Smooth-root fallback = FK root (x, z); root_y = FK root y.
    reporter.check(constraint.resolved_smooth_root_2d.size() == 4 &&
                       constraint.resolved_smooth_root_2d[0] == 0.1F &&
                       constraint.resolved_smooth_root_2d[1] == 0.2F &&
                       constraint.resolved_smooth_root_2d[2] == -0.5F &&
                       constraint.resolved_smooth_root_2d[3] == 0.7F,
                   "fullbody: smooth-root fallback is the FK root (x, z)");
    reporter.check(constraint.root_y_pos.size() == 2 && std::fabs(constraint.root_y_pos[0] - 0.9F) < 1e-7F &&
                       std::fabs(constraint.root_y_pos[1] - 1.1F) < 1e-7F,
                   "fullbody: root_y_pos = FK root y");
    // Neutral-pose heading measured upstream (docs/CONSTRAINT_INPUT_SPEC 2).
    reporter.check(std::fabs(constraint.heading_cos_sin[0] - 0.9999992251396179F) < 2e-6F &&
                       std::fabs(constraint.heading_cos_sin[1] - 0.0012275902554392815F) < 2e-6F,
                   "fullbody: global heading from the FK hip vector");

    // Provided smooth root wins over the fallback.
    json with_smooth = document;
    with_smooth[0]["smooth_root_2d"] = smooth_block({{-2.0, 3.0}, {4.0, -5.0}});
    const std::vector<constraint_set> provided = load_ok(soma30, with_smooth);
    reporter.check(provided.size() == 1 && provided[0].resolved_smooth_root_2d[0] == -2.0F &&
                       provided[0].resolved_smooth_root_2d[1] == 3.0F,
                   "fullbody: JSON smooth root wins over FK fallback");
}

void test_soma_conversion(test_reporter& reporter) {
    // 30-joint JSON on a 77-joint session: relax-hands expansion.
    const skeleton_data& soma77 = get_skeleton("somaskel77");
    const skeleton_data& soma30 = get_skeleton("somaskel30");
    const std::size_t frames = 2;
    json local = json::array();
    for (std::size_t frame = 0; frame < frames; ++frame) {
        json row = json::array();
        for (std::size_t joint = 0; joint < 30; ++joint) {
            const double angle = 0.01 * static_cast<double>(joint + 1) * static_cast<double>(frame + 1);
            row.push_back(json::array({angle, -0.5 * angle, 0.25 * angle}));
        }
        local.push_back(std::move(row));
    }
    const json document = json::array({{
        {"type", "fullbody"},
        {"frame_indices", json::array({0, 1})},
        {"local_joints_rot", local},
        {"root_positions", root_positions_block({{0.0, 0.9, 0.0}, {0.1, 0.95, -0.1}})},
    }});
    const std::vector<constraint_set> widened = load_ok(soma77, document);
    reporter.check(widened.size() == 1 && widened[0].resolved, "30->77: resolves on a 77-joint session");
    if (widened.size() == 1) {
        // Independent reproduction of the upstream path: axis-angle -> matrix,
        // 30->77 expansion, FK against the 77-joint skeleton.
        std::vector<float> mats30(frames * 30 * 9);
        for (std::size_t entry = 0; entry < frames * 30; ++entry) {
            const kimodo::detail::mat3 rotation = kimodo::detail::axis_angle_to_matrix(kimodo::detail::vec3{
                static_cast<float>(local[entry / 30][entry % 30][0]),
                static_cast<float>(local[entry / 30][entry % 30][1]),
                static_cast<float>(local[entry / 30][entry % 30][2])});
            rotation.store_row_major(mats30.data() + entry * 9);
        }
        std::vector<float> mats77(frames * 77 * 9);
        kimodo::detail::soma30_to_soma77_rots_frames(mats30, frames, mats77);
        const std::vector<float> roots{0.0F, 0.9F, 0.0F, 0.1F, 0.95F, -0.1F};
        const fk_output expected = forward_kinematics(soma77, mats77, roots);
        reporter.check_close(widened[0].global_joints_positions, expected.posed_joints, 0.0F,
                             "30->77: FK positions equal the independent expansion+FK path");
        reporter.check_close(widened[0].global_joints_rots, expected.global_joint_rots, 0.0F,
                             "30->77: FK rotations equal the independent expansion+FK path");
    }

    // 77-joint JSON on a 30-joint session: slice to the 30-joint subset.
    json local77 = json::array();
    for (std::size_t frame = 0; frame < frames; ++frame) {
        json row = json::array();
        for (std::size_t joint = 0; joint < 77; ++joint) {
            const double angle = 0.005 * static_cast<double>(joint + 1) * static_cast<double>(frame + 1);
            row.push_back(json::array({0.0, angle, -angle}));
        }
        local77.push_back(std::move(row));
    }
    json document77 = document;
    document77[0]["local_joints_rot"] = local77;
    const std::vector<constraint_set> narrowed = load_ok(soma30, document77);
    reporter.check(narrowed.size() == 1 && narrowed[0].resolved, "77->30: resolves on a 30-joint session");
    if (narrowed.size() == 1) {
        std::vector<float> mats77(frames * 77 * 9);
        for (std::size_t entry = 0; entry < frames * 77; ++entry) {
            const kimodo::detail::mat3 rotation = kimodo::detail::axis_angle_to_matrix(kimodo::detail::vec3{
                static_cast<float>(local77[entry / 77][entry % 77][0]),
                static_cast<float>(local77[entry / 77][entry % 77][1]),
                static_cast<float>(local77[entry / 77][entry % 77][2])});
            rotation.store_row_major(mats77.data() + entry * 9);
        }
        std::vector<float> mats30(frames * 30 * 9);
        kimodo::detail::soma77_to_soma30_rots_frames(mats77, frames, mats30);
        const std::vector<float> roots{0.0F, 0.9F, 0.0F, 0.1F, 0.95F, -0.1F};
        const fk_output expected = forward_kinematics(soma30, mats30, roots);
        reporter.check_close(narrowed[0].global_joints_positions, expected.posed_joints, 0.0F,
                             "77->30: FK positions equal the independent slice+FK path");
        reporter.check_close(narrowed[0].global_joints_rots, expected.global_joint_rots, 0.0F,
                             "77->30: FK rotations equal the independent slice+FK path");
    }

    // A mismatch that is not SOMA 30<->77 raises the exact upstream message.
    json mismatch = document;
    json local22 = json::array();
    local22.push_back(json::array());
    for (std::size_t joint = 0; joint < 22; ++joint) {
        local22[0].push_back(json::array({0.0, 0.0, 0.0}));
    }
    mismatch[0]["local_joints_rot"] = json::array({local22[0]});
    mismatch[0]["frame_indices"] = json::array({0});
    mismatch[0]["root_positions"] = root_positions_block({{0.0, 0.9, 0.0}});
    const std::string expected_message =
        "Constraint joint count (22) does not match skeleton joint count (30). Only SOMA 30\u219477 conversion is "
        "supported.";
    const std::string error = load_error(soma30, mismatch);
    reporter.check(error.find(expected_message) != std::string::npos,
                   "30<->77: exact upstream joint-count error message (got: " + error + ")");
}

void test_end_effectors(test_reporter& reporter) {
    const skeleton_data& soma30 = get_skeleton("somaskel30");
    const std::size_t joints = soma30.joints();
    auto make_ee = [&](std::string_view type, std::optional<json> joint_names) {
        json entry = {
            {"type", std::string(type)},
            {"frame_indices", json::array({2})},
            {"local_joints_rot", json::array({axis_angle_block(1, joints)[0]})},
            {"root_positions", root_positions_block({{0.1, 0.9, 0.2}})},
        };
        if (joint_names.has_value()) {
            entry["joint_names"] = *joint_names;
        }
        return json::array({entry});
    };

    // Subclass names expand to the hard-coded upstream chains.
    const std::vector<constraint_set> left_hand = load_ok(soma30, make_ee("left-hand", std::nullopt));
    reporter.check(left_hand.size() == 1 && left_hand[0].pos_indices == std::vector<std::int64_t>{13, 15} &&
                       left_hand[0].rot_indices == std::vector<std::int64_t>{13},
                   "left-hand: pos chain [13, 15] and rotation chain head [13]");
    const std::vector<constraint_set> hips_and_hand =
        load_ok(soma30, make_ee("end-effector", json::array({"LeftHand", "Hips"})));
    reporter.check(hips_and_hand.size() == 1 && hips_and_hand[0].pos_indices == std::vector<std::int64_t>{13, 15, 0} &&
                       hips_and_hand[0].rot_indices == std::vector<std::int64_t>{13, 0},
                   "end-effector: joint_names expansion LeftHand+Hips");
    reporter.check(hips_and_hand.size() == 1 && hips_and_hand[0].resolved_smooth_root_2d.size() == 2 &&
                       std::fabs(hips_and_hand[0].resolved_smooth_root_2d[0] - 0.1F) < 1e-7F &&
                       std::fabs(hips_and_hand[0].resolved_smooth_root_2d[1] - 0.2F) < 1e-7F,
                   "end-effector: smooth-root fallback is the FK root (x, z)");

    // A JSON joint_names field on a subclass is ignored (upstream semantics).
    json subclass_with_names = make_ee("left-hand", json::array({"NotAnEndEffectorName"}));
    const std::vector<constraint_set> ignored = load_ok(soma30, subclass_with_names);
    reporter.check(ignored.size() == 1 && ignored[0].pos_indices == std::vector<std::int64_t>{13, 15},
                   "left-hand: JSON joint_names field is ignored");

    // The base type requires joint_names and validates every entry.
    check_error(reporter, soma30, make_ee("end-effector", std::nullopt), "joint_names",
                "end-effector: missing joint_names is an error");
    check_error(reporter, soma30, make_ee("end-effector", json::array({"Bogus"})), "unknown end-effector",
                "end-effector: unknown joint name is an error");
    check_error(reporter, soma30, make_ee("end-effector", json::array({42})), "strings",
                "end-effector: non-string joint name is an error");
}

void test_crop_move(test_reporter& reporter) {
    const skeleton_data& soma30 = get_skeleton("somaskel30");
    const std::size_t joints = soma30.joints();
    const json document = json::array(
        {json{{"type", "root2d"},
             {"frame_indices", json::array({2, 5, 9})},
             {"smooth_root_2d", smooth_block({{2.0, 3.0}, {5.0, 6.0}, {9.0, 10.0}})},
             {"global_root_heading", json::array({json::array({1.0, 0.0}), json::array({0.0, 1.0}),
                                                  json::array({-1.0, 0.0})})}},
         json{{"type", "fullbody"},
             {"frame_indices", json::array({1, 4, 7})},
             {"local_joints_rot", axis_angle_block(3, joints)},
             {"root_positions", root_positions_block({{0.1, 0.9, 0.2}, {0.5, 0.95, 0.3}, {0.9, 1.0, 0.4}})}}});
    const std::vector<constraint_set> constraints = load_ok(soma30, document);
    if (constraints.size() != 2) {
        reporter.check(false, "crop_move: setup parsed two constraints");
        return;
    }
    std::expected<constraint_set, std::string> cropped_root =
        kimodo::detail::crop_move(soma30, constraints[0], 3, 8);
    reporter.check(cropped_root.has_value(), "crop_move: root2d cropped");
    if (cropped_root) {
        reporter.check(cropped_root->frame_indices == std::vector<std::int64_t>{2},
                       "crop_move: root2d frame rebased by -start");
        reporter.check(cropped_root->resolved_smooth_root_2d.size() == 2 &&
                           cropped_root->resolved_smooth_root_2d[0] == 5.0F &&
                           cropped_root->resolved_smooth_root_2d[1] == 6.0F,
                       "crop_move: root2d smooth root row selected");
        reporter.check(cropped_root->has_heading && cropped_root->heading_cos_sin.size() == 2 &&
                           cropped_root->heading_cos_sin[0] == 0.0F &&
                           cropped_root->heading_cos_sin[1] == 1.0F,
                       "crop_move: root2d heading row selected");
    }
    // range [2, 7) selects only the original frame 4 of [1, 4, 7].
    std::expected<constraint_set, std::string> cropped_body =
        kimodo::detail::crop_move(soma30, constraints[1], 2, 7);
    reporter.check(cropped_body.has_value(), "crop_move: fullbody cropped");
    if (cropped_body) {
        reporter.check(cropped_body->frame_indices == std::vector<std::int64_t>{2},
                       "crop_move: fullbody frame rebased by -start");
        reporter.check(cropped_body->global_joints_positions.size() == 1 * joints * 3,
                       "crop_move: fullbody positions cropped");
        bool same_row = true;
        for (std::size_t index = 0; index < joints * 3; ++index) {
            if (cropped_body->global_joints_positions[index] !=
                constraints[1].global_joints_positions[(1 * joints * 3) + index]) {
                same_row = false;
            }
        }
        reporter.check(same_row, "crop_move: fullbody keeps the selected FK rows");
        reporter.check(cropped_body->resolved_smooth_root_2d.size() == 2 &&
                           cropped_body->root_y_pos.size() == 1 &&
                           cropped_body->heading_cos_sin.size() == 2,
                       "crop_move: fullbody rebuilds smooth root / root_y / heading");
        reporter.check(std::fabs(cropped_body->root_y_pos[0] - constraints[1].root_y_pos[1]) < 1e-7F,
                       "crop_move: fullbody root_y equals the selected original row");
        reporter.check(cropped_body->global_joints_rots.size() == 1 * joints * 9,
                       "crop_move: fullbody rotations cropped");
    }
    // Empty selection is a valid no-op constraint.
    std::expected<constraint_set, std::string> empty_crop =
        kimodo::detail::crop_move(soma30, constraints[1], 100, 200);
    reporter.check(empty_crop.has_value() && empty_crop->frames() == 0 && empty_crop->resolved,
                   "crop_move: empty selection gives a resolved no-op constraint");
    // Unresolved constraints cannot be cropped.
    std::expected<std::vector<constraint_set>, std::string> parsed =
        kimodo::detail::parse_constraints_json(document.dump());
    if (!parsed || parsed->empty()) {
        reporter.check(false, "crop_move: raw parse for unresolved check");
        return;
    }
    reporter.check(!kimodo::detail::crop_move(soma30, (*parsed)[0], 0, 10).has_value(),
                   "crop_move: unresolved constraint is rejected");
}

void test_parse_errors(test_reporter& reporter) {
    const skeleton_data& soma30 = get_skeleton("somaskel30");
    reporter.check(load_ok(soma30, json::parse("[]")).empty(), "empty constraints array parses to an empty list");
    check_error(reporter, soma30, json::parse(R"json({"type": "root2d"})json"), "must be an array",
                "document must be a JSON array");
    check_error(reporter, soma30, json::parse(R"json([{"type": "bogus", "frame_indices": []}])json"),
                "unknown constraint type", "unknown constraint type is rejected");
    check_error(reporter, soma30, json::parse(R"json([{"type": "root2d"}])json"), "frame_indices",
                "missing frame_indices is rejected");
    check_error(reporter, soma30,
                json::parse(R"json([{"type": "root2d", "frame_indices": [0]}])json"),
                "missing required field 'smooth_root_2d'", "root2d without smooth_root_2d is rejected");
    check_error(reporter, soma30,
                json::parse(
                    R"json([{"type": "root2d", "frame_indices": [-1], "smooth_root_2d": [[0.0, 0.0]]}])json"),
                "non-negative", "negative frame index is rejected");
    check_error(reporter, soma30,
                json::parse(
                    R"json([{"type": "fullbody", "frame_indices": [0], "root_positions": [[0.0, 1.0, 0.0]]}])json"),
                "local_joints_rot", "fullbody without local_joints_rot is rejected");
    const std::size_t joints = soma30.joints();
    check_error(reporter, soma30,
                json::array({{
                    {"type", "fullbody"},
                    {"frame_indices", json::array({0, 1})},
                    {"local_joints_rot", axis_angle_block(2, joints)},
                    {"root_positions", root_positions_block({{0.0, 1.0, 0.0}})},
                }}),
                "rows", "root_positions row count must match frame_indices");
    reporter.check(!kimodo::detail::parse_constraints_json("{not json").has_value(),
                   "invalid JSON is rejected");
    // Upstream fullbody/EE from_dict fails on a zero-frame JSON document (the
    // empty rotation block cannot be turned into FK matrices), so the JSON
    // parser rejects it with a clear message.  crop_move can still produce a
    // zero-frame resolved set programmatically (see test_crop_move).
    const json empty_frames = json::array({{
        {"type", "fullbody"},
        {"frame_indices", json::array()},
        {"local_joints_rot", json::array()},
        {"root_positions", json::array()},
    }});
    check_error(reporter, soma30, empty_frames, "frame_indices must not be empty",
                "empty-frame fullbody JSON is rejected (upstream from_dict fails)");
    const json empty_ee = json::array({{
        {"type", "end-effector"},
        {"frame_indices", json::array()},
        {"local_joints_rot", json::array()},
        {"root_positions", json::array()},
        {"joint_names", json::array({"LeftHand", "Hips"})},
    }});
    check_error(reporter, soma30, empty_ee, "frame_indices must not be empty",
                "empty-frame end-effector JSON is rejected (upstream from_dict fails)");
    // Root2D has no rotation block: upstream accepts the empty document at
    // load time, so the parser keeps it as a resolved zero-frame selection.
    const json empty_root = json::array({{
        {"type", "root2d"},
        {"frame_indices", json::array()},
        {"smooth_root_2d", json::array()},
    }});
    const std::vector<constraint_set> parsed_empty_root = load_ok(soma30, empty_root);
    reporter.check(parsed_empty_root.size() == 1 && parsed_empty_root[0].frames() == 0 &&
                       parsed_empty_root[0].resolved && parsed_empty_root[0].has_smooth_root_2d,
                   "empty-frame root2d JSON parses and resolves as a no-op");
    // Empty joint_names on the base end-effector type would silently constrain
    // only the smooth root; require at least one name (documented strictness).
    const std::size_t empty_joints = soma30.joints();
    const json empty_names = json::array({{
        {"type", "end-effector"},
        {"frame_indices", json::array({0})},
        {"local_joints_rot", axis_angle_block(1, empty_joints)},
        {"root_positions", root_positions_block({{0.0, 1.0, 0.0}})},
        {"joint_names", json::array()},
    }});
    check_error(reporter, soma30, empty_names, "must not be empty",
                "end-effector with empty joint_names is rejected");
}

void test_json_hardening(test_reporter& reporter) {
    const skeleton_data& soma30 = get_skeleton("somaskel30");
    // M1: numeric overflow (1e400) is a json::out_of_range, not a parse_error;
    // it must become a structured error and never escape as an exception.
    const std::string overflow_smooth =
        R"json([{"type":"root2d","frame_indices":[0],"smooth_root_2d":[[1e400,0.0]]}])json";
    reporter.check(contains(load_error_text(soma30, overflow_smooth), "invalid constraints JSON"),
                   "hardening: smooth_root_2d numeric overflow returns an error");
    const std::size_t joints = soma30.joints();
    json local_rows = json::array();
    json row = json::array();
    for (std::size_t joint = 0; joint < joints; ++joint) {
        row.push_back(json::array({0.0, 0.0, 0.0}));
    }
    local_rows.push_back(row);
    std::string overflow_local = json::array({{
        {"type", "fullbody"},
        {"frame_indices", json::array({0})},
        {"local_joints_rot", local_rows},
        {"root_positions", root_positions_block({{0.0, 1.0, 0.0}})},
    }}).dump();
    // Replace one axis-angle component with an overflowing literal.
    const std::string needle = "[[[0.0,0.0,0.0]";
    const std::size_t position = overflow_local.find(needle);
    reporter.check(position != std::string::npos, "hardening: overflow fixture layout");
    if (position != std::string::npos) {
        overflow_local.replace(position, needle.size(), "[[[1e400,0.0,0.0]");
    }
    reporter.check(contains(load_error_text(soma30, overflow_local), "invalid constraints JSON"),
                   "hardening: local_joints_rot numeric overflow returns an error");
    const std::string overflow_roots =
        R"json([{"type":"fullbody","frame_indices":[0],"local_joints_rot":[[[0.0,0.0,0.0]]],"root_positions":[[1e400,1.0,0.0]]}])json";
    reporter.check(contains(load_error_text(soma30, overflow_roots), "invalid constraints JSON"),
                   "hardening: root_positions numeric overflow returns an error");
    // An integer token too large even for double overflows at parse time
    // (json::out_of_range); a merely >64-bit value is parsed as a double by
    // nlohmann and is not an error.
    const std::string huge_integer =
        R"json([{"type":"root2d","frame_indices":[0],"smooth_root_2d":[[)json" + std::string(400, '9') +
        R"json(,0.0]]}])json";
    reporter.check(contains(load_error_text(soma30, huge_integer), "invalid constraints JSON"),
                   "hardening: out-of-range integer returns an error");

    // M3: nesting pre-scan (iterative, before the recursive DOM parser).
    std::string nested;
    for (int depth = 0; depth < 100; ++depth) {
        nested += '[';
    }
    nested += "0.0";
    for (int depth = 0; depth < 100; ++depth) {
        nested += ']';
    }
    reporter.check(kimodo::detail::validate_json_nesting(nested).has_value(),
                   "hardening: moderate nesting is accepted");
    std::string too_deep;
    for (std::size_t depth = 0; depth < kimodo::detail::kMaxJsonNestingDepth + 1; ++depth) {
        too_deep += '[';
    }
    too_deep += "0.0";
    for (std::size_t depth = 0; depth < kimodo::detail::kMaxJsonNestingDepth + 1; ++depth) {
        too_deep += ']';
    }
    const std::expected<void, std::string> deep_result = kimodo::detail::validate_json_nesting(too_deep);
    reporter.check(!deep_result.has_value() && contains(deep_result.error(), "nesting depth"),
                   "hardening: nesting deeper than the limit is rejected by the pre-scan");
    const std::string brackets_in_string =
        R"json({"a":"[[[[[[[[[[[[[[[[[[[[ not real nesting","b":1})json";
    reporter.check(kimodo::detail::validate_json_nesting(brackets_in_string).has_value(),
                   "hardening: brackets inside JSON strings do not count as nesting");
    // A ~200 KB, 100k-level deep numeric field must fail cleanly (no segfault).
    std::string deep_field = R"json([{"type":"root2d","frame_indices":[0],"smooth_root_2d":)json";
    for (int depth = 0; depth < 100000; ++depth) {
        deep_field += '[';
    }
    deep_field += "0.0";
    for (int depth = 0; depth < 100000; ++depth) {
        deep_field += ']';
    }
    deep_field += "}]";
    const std::string deep_error = load_error_text(soma30, deep_field);
    reporter.check(contains(deep_error, "nesting depth"),
                   "hardening: 100k-deep numeric field is rejected without crashing");
    // The same limit protects the stats parser through the shared helper.
    reporter.check(!kimodo::detail::validate_json_nesting(too_deep, 32).has_value(),
                   "hardening: custom nesting limits are honoured");
}

void test_public_api_validation(test_reporter& reporter) {
    // P-03 regression: the constraint_set fields are public, so manually built
    // or truncated sets must fail with a structured error instead of being read
    // past their end.  (The original report reproduced these as ASan heap
    // overflows in resolve_constraint and crop_move.)
    const skeleton_data& soma30 = get_skeleton("somaskel30");
    const skeleton_data& smplx22 = get_skeleton("smplx22");
    const std::size_t joints = soma30.joints();

    {
        constraint_set truncated;
        truncated.type = constraint_type::fullbody;
        truncated.frame_indices = {0, 1};
        truncated.json_joints = 3;
        truncated.has_local_joints_rot = true;
        truncated.local_joints_rot.assign(6, 0.0F); // expects frames * 3 * 3 = 18
        truncated.has_root_positions = true;
        truncated.root_positions = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
        const std::expected<void, std::string> resolved =
            kimodo::detail::resolve_constraint(soma30, truncated);
        reporter.check(!resolved && contains(resolved.error(), "local_joints_rot"),
                       "public API: truncated local_joints_rot is rejected");
    }
    {
        constraint_set truncated;
        truncated.type = constraint_type::fullbody;
        truncated.frame_indices = {0, 1};
        truncated.json_joints = joints;
        truncated.has_local_joints_rot = true;
        truncated.local_joints_rot.assign(2 * joints * 3, 0.0F);
        truncated.has_root_positions = true;
        truncated.root_positions = {0.0F, 0.0F, 0.0F}; // expects frames * 3 = 6
        const std::expected<void, std::string> resolved =
            kimodo::detail::resolve_constraint(soma30, truncated);
        reporter.check(!resolved && contains(resolved.error(), "root_positions"),
                       "public API: truncated root_positions is rejected");
    }
    {
        constraint_set root;
        root.type = constraint_type::root2d;
        root.frame_indices = {0, 1};
        root.has_smooth_root_2d = true;
        root.smooth_root_2d = {0.0F, 0.0F, 0.0F}; // expects frames * 2 = 4
        const std::expected<void, std::string> resolved =
            kimodo::detail::resolve_constraint(soma30, root);
        reporter.check(!resolved && contains(resolved.error(), "smooth_root_2d"),
                       "public API: truncated root2d smooth_root_2d is rejected");
    }

    // A valid fullbody constraint records the resolved skeleton and joint count
    // so crop_move can verify caller/skeleton agreement.
    const json document = json::array({{
        {"type", "fullbody"},
        {"frame_indices", json::array({1, 4})},
        {"local_joints_rot", axis_angle_block(2, joints)},
        {"root_positions", root_positions_block({{0.1, 0.9, 0.2}, {0.5, 0.95, 0.3}})},
    }});
    const std::vector<constraint_set> constraints = load_ok(soma30, document);
    if (constraints.size() != 1) {
        reporter.check(false, "public API: valid fullbody setup");
        return;
    }
    reporter.check(constraints[0].resolved_skeleton_key == soma30.key &&
                       constraints[0].resolved_joint_count == joints,
                   "public API: resolve_constraint records skeleton and joint count");

    // P-03 reproduction 2: cropping a somaskel30-resolved set with another
    // skeleton used to read the 22/30-stride arrays with the 77-stride index.
    const std::expected<constraint_set, std::string> cross_skeleton =
        kimodo::detail::crop_move(smplx22, constraints[0], 0, 10);
    reporter.check(!cross_skeleton && contains(cross_skeleton.error(), "resolved against skeleton"),
                   "public API: cross-skeleton crop_move is rejected");

    // Truncated derived state must be rejected too.
    {
        constraint_set broken = constraints[0];
        broken.global_joints_positions.clear();
        const std::expected<constraint_set, std::string> cropped =
            kimodo::detail::crop_move(soma30, broken, 0, 10);
        reporter.check(!cropped && contains(cropped.error(), "global_joints_positions"),
                       "public API: truncated FK positions are rejected by crop_move");
    }
    {
        constraint_set broken = constraints[0];
        broken.global_joints_rots.resize(broken.global_joints_rots.size() - 1);
        const std::expected<constraint_set, std::string> cropped =
            kimodo::detail::crop_move(soma30, broken, 0, 10);
        reporter.check(!cropped && contains(cropped.error(), "global_joints_rots"),
                       "public API: truncated FK rotations are rejected by crop_move");
    }
    {
        constraint_set broken = constraints[0];
        broken.root_y_pos.clear();
        const std::expected<constraint_set, std::string> cropped =
            kimodo::detail::crop_move(soma30, broken, 0, 10);
        reporter.check(!cropped && contains(cropped.error(), "root_y_pos"),
                       "public API: truncated root_y_pos is rejected by crop_move");
    }
    {
        constraint_set broken = constraints[0];
        broken.global_joints_positions[0] = std::numeric_limits<float>::quiet_NaN();
        const std::expected<constraint_set, std::string> cropped =
            kimodo::detail::crop_move(soma30, broken, 0, 10);
        reporter.check(!cropped && contains(cropped.error(), "crop_move") &&
                           contains(cropped.error(), "global_joints_positions") &&
                           contains(cropped.error(), "frame 0") && contains(cropped.error(), "not finite"),
                       "public API: non-finite global_joints_positions is rejected by crop_move");
    }
    {
        constraint_set empty_root;
        empty_root.type = constraint_type::root2d;
        empty_root.frame_indices = {0};
        empty_root.has_smooth_root_2d = true;
        empty_root.smooth_root_2d = {1.0F, 2.0F};
        if (kimodo::detail::resolve_constraint(soma30, empty_root)) {
            empty_root.resolved_smooth_root_2d.clear();
            const std::expected<constraint_set, std::string> cropped =
                kimodo::detail::crop_move(soma30, empty_root, 0, 10);
            reporter.check(!cropped && contains(cropped.error(), "resolved_smooth_root_2d"),
                           "public API: truncated resolved smooth root is rejected by crop_move");
        } else {
            reporter.check(false, "public API: root2d validation setup failed");
        }
    }
    // Valid crops propagate the recorded skeleton metadata.
    const std::expected<constraint_set, std::string> valid_crop =
        kimodo::detail::crop_move(soma30, constraints[0], 0, 10);
    reporter.check(valid_crop && valid_crop->resolved_skeleton_key == soma30.key &&
                       valid_crop->resolved_joint_count == joints,
                   "public API: crop_move propagates resolved skeleton metadata");
}

void test_float_indices_and_broadcast(test_reporter& reporter) {
    const skeleton_data& soma30 = get_skeleton("somaskel30");
    const std::size_t joints = soma30.joints();
    // Integral JSON floats are accepted like np.asarray(..., dtype=int64);
    // non-integral values and non-numeric entries are rejected.
    const json float_indices = json::array({{
        {"type", "root2d"},
        {"frame_indices", json::array({1.0, 2.0})},
        {"smooth_root_2d", smooth_block({{1.0, 2.0}, {3.0, 4.0}})},
    }});
    const std::vector<constraint_set> parsed_float = load_ok(soma30, float_indices);
    reporter.check(parsed_float.size() == 1 && parsed_float[0].frames() == 2 &&
                       parsed_float[0].frame_indices[0] == 1 && parsed_float[0].frame_indices[1] == 2,
                   "frame_indices: integral JSON floats convert to int64");
    check_error(reporter, soma30,
                json::array({{{"type", "root2d"},
                              {"frame_indices", json::array({1.5})},
                              {"smooth_root_2d", json::array({json::array({0.0, 0.0})})}}}),
                "non-integral", "frame_indices: non-integral float is rejected");
    check_error(reporter, soma30,
                json::array({{{"type", "root2d"},
                              {"frame_indices", json::array({true})},
                              {"smooth_root_2d", json::array({json::array({0.0, 0.0})})}}}),
                "only integers", "frame_indices: boolean entry is rejected");
    check_error(reporter, soma30,
                json::array({{{"type", "root2d"},
                              {"frame_indices", json::array({"1"})},
                              {"smooth_root_2d", json::array({json::array({0.0, 0.0})})}}}),
                "only integers", "frame_indices: string entry is rejected");
    // Width-1 smooth_root_2d / global_root_heading broadcasts across both columns.
    const json width_one = json::array({{
        {"type", "root2d"},
        {"frame_indices", json::array({0, 1})},
        {"smooth_root_2d", json::array({json::array({5.0}), json::array({6.0})})},
        {"global_root_heading", json::array({json::array({0.25}), json::array({0.75})})},
    }});
    const std::vector<constraint_set> parsed_width_one = load_ok(soma30, width_one);
    reporter.check(parsed_width_one.size() == 1 &&
                       parsed_width_one[0].resolved_smooth_root_2d ==
                           std::vector<float>{5.0F, 5.0F, 6.0F, 6.0F} &&
                       parsed_width_one[0].heading_cos_sin ==
                           std::vector<float>{0.25F, 0.25F, 0.75F, 0.75F},
                   "smooth_root_2d/heading: width-1 broadcasts to both columns");
    const json fullbody_width_one = json::array({{
        {"type", "fullbody"},
        {"frame_indices", json::array({0})},
        {"local_joints_rot", axis_angle_block(1, joints)},
        {"root_positions", root_positions_block({{0.0, 1.0, 0.0}})},
        {"smooth_root_2d", json::array({json::array({7.0})})},
    }});
    const std::vector<constraint_set> parsed_fullbody = load_ok(soma30, fullbody_width_one);
    reporter.check(parsed_fullbody.size() == 1 &&
                       parsed_fullbody[0].resolved_smooth_root_2d == std::vector<float>{7.0F, 7.0F},
                   "fullbody smooth_root_2d: width-1 broadcasts to (x, z)");
    check_error(reporter, soma30,
                json::array({{{"type", "root2d"},
                              {"frame_indices", json::array({0})},
                              {"smooth_root_2d", json::array({json::array({1.0, 2.0, 3.0, 4.0})})}}}),
                "must have 1, 2 or 3 columns", "smooth_root_2d: width 4 is rejected");
    check_error(reporter, soma30,
                json::array({{{"type", "root2d"},
                              {"frame_indices", json::array({0})},
                              {"smooth_root_2d", json::array({json::array({1.0, 2.0})})},
                              {"global_root_heading",
                               json::array({json::array({1.0, 0.0, 0.0})})}}}),
                "must be a [K, 2] array", "global_root_heading: width 3 is rejected");
}

void test_resolve_reuse_rollback_and_enum(test_reporter& reporter) {
    const skeleton_data& soma30 = get_skeleton("somaskel30");
    const skeleton_data& soma77 = get_skeleton("somaskel77");
    const std::size_t joints = soma30.joints();
    // L-001: a resolved constraint can be reused for the same skeleton only.
    const json valid_document = json::array({{
        {"type", "fullbody"},
        {"frame_indices", json::array({0})},
        {"local_joints_rot", axis_angle_block(1, joints)},
        {"root_positions", root_positions_block({{0.0, 1.0, 0.0}})},
    }});
    std::expected<std::vector<constraint_set>, std::string> parsed =
        kimodo::detail::parse_constraints_json(valid_document.dump());
    if (!parsed || parsed->size() != 1) {
        reporter.check(false, "resolve reuse: setup parse failed");
        return;
    }
    reporter.check(kimodo::detail::resolve_constraint(soma30, (*parsed)[0]).has_value(),
                   "resolve reuse: first resolve succeeds");
    reporter.check(kimodo::detail::resolve_constraint(soma30, (*parsed)[0]).has_value(),
                   "resolve reuse: resolving again with the same skeleton succeeds");
    const std::expected<void, std::string> cross =
        kimodo::detail::resolve_constraint(soma77, (*parsed)[0]);
    reporter.check(!cross && contains(cross.error(), "resolved against skeleton"),
                   "resolve reuse: cross-skeleton reuse is rejected");
    const std::expected<kimodo::detail::condition_tensors, std::string> cross_condition =
        kimodo::detail::create_conditions(soma77, *parsed, 4, false, {}, {});
    reporter.check(!cross_condition && contains(cross_condition.error(), "resolved against skeleton"),
                   "create_conditions: cross-skeleton resolved state is rejected");

    // L-005: resolve_constraints is all-or-nothing on failure.
    const std::size_t root_frames = 1;
    const json mixed = json::array(
        {{{"type", "root2d"},
          {"frame_indices", json::array({0})},
          {"smooth_root_2d", json::array({json::array({1.0, 2.0})})}},
         {{"type", "end-effector"},
          {"frame_indices", json::array({1})},
          {"local_joints_rot", axis_angle_block(root_frames, joints)},
          {"root_positions", root_positions_block({{0.0, 1.0, 0.0}})},
          {"joint_names", json::array({"Bogus"})}}});
    std::expected<std::vector<constraint_set>, std::string> mixed_parsed =
        kimodo::detail::parse_constraints_json(mixed.dump());
    if (!mixed_parsed || mixed_parsed->size() != 2) {
        reporter.check(false, "rollback: setup parse failed");
        return;
    }
    const std::expected<void, std::string> failed =
        kimodo::detail::resolve_constraints(soma30, *mixed_parsed);
    reporter.check(!failed && contains(failed.error(), "constraint[1]"),
                   "rollback: failing second constraint reports its index");
    reporter.check(!(*mixed_parsed)[0].resolved && (*mixed_parsed)[0].resolved_smooth_root_2d.empty() &&
                       !(*mixed_parsed)[1].resolved,
                   "rollback: earlier constraint stays unresolved after a failure");

    // L-007: invalid enum values never index the name table or reach write loops.
    const constraint_type invalid_type = static_cast<constraint_type>(200);
    reporter.check(kimodo::detail::constraint_type_name(invalid_type) == "invalid",
                   "enum bounds: constraint_type_name returns 'invalid'");
    constraint_set invalid;
    invalid.type = invalid_type;
    const std::expected<void, std::string> resolved_invalid =
        kimodo::detail::resolve_constraint(soma30, invalid);
    reporter.check(!resolved_invalid && contains(resolved_invalid.error(), "out of range") &&
                       !invalid.resolved,
                   "enum bounds: resolve_constraint rejects an out-of-range type");
    invalid.resolved = true;
    invalid.resolved_skeleton_key = soma30.key;
    const std::expected<kimodo::detail::condition_tensors, std::string> invalid_condition =
        kimodo::detail::create_conditions(soma30, std::span<const constraint_set>(&invalid, 1), 2, false, {},
                                          {});
    reporter.check(!invalid_condition && contains(invalid_condition.error(), "out of range"),
                   "enum bounds: create_conditions rejects an out-of-range type");
    const std::expected<constraint_set, std::string> invalid_crop =
        kimodo::detail::crop_move(soma30, invalid, 0, 10);
    reporter.check(!invalid_crop && contains(invalid_crop.error(), "out of range"),
                   "enum bounds: crop_move rejects an out-of-range type");
}

void test_non_finite_payloads(test_reporter& reporter) {
    const skeleton_data& soma30 = get_skeleton("somaskel30");
    const std::size_t joints = soma30.joints();

    auto expect_error = [&](std::string_view text, std::initializer_list<std::string_view> needles,
                            const std::string& label) {
        const std::string error = load_error_text(soma30, text);
        bool ok = !error.empty();
        for (const std::string_view needle : needles) {
            ok = ok && contains(error, needle);
        }
        reporter.check(ok, label + " (error: " + (error.empty() ? std::string("<none>") : error) + ")");
    };

    // ---- JSON literals that are valid doubles but overflow float32 to inf ----
    expect_error(R"json([{"type":"root2d","frame_indices":[0],"smooth_root_2d":[[1e39,0.0]]}])json",
                 {"constraint[0]", "root2d", "smooth_root_2d", "frame 0", "not finite"},
                 "non-finite: root2d smooth_root_2d 1e39 is rejected with index/field/frame");
    expect_error(
        R"json([{"type":"root2d","frame_indices":[0],"smooth_root_2d":[[0.0,0.0]],"global_root_heading":[[0.0,1e39]]}])json",
        {"constraint[0]", "global_root_heading", "frame 0", "component 1", "not finite"},
        "non-finite: root2d global_root_heading 1e39 is rejected");
    expect_error(
        R"json([{"type":"root2d","frame_indices":[0],"smooth_root_2d":[[1e39]]}])json",
        {"constraint[0]", "smooth_root_2d", "frame 0", "not finite"},
        "non-finite: width-1 smooth_root_2d 1e39 is rejected");
    // The 3-component smooth_root_2d quirk drops column 2, but a non-finite
    // value in that dropped column is still rejected.
    expect_error(
        R"json([{"type":"root2d","frame_indices":[0],"smooth_root_2d":[[0.0,0.0,1e39]]}])json",
        {"constraint[0]", "smooth_root_2d", "frame 0", "component 2", "not finite"},
        "non-finite: dropped 3rd smooth_root_2d column with 1e39 is rejected");

    // constraint index 1 must be reported for the second entry.
    json indexed = json::array({{
        {"type", "root2d"},
        {"frame_indices", json::array({0})},
        {"smooth_root_2d", smooth_block({{0.0, 0.0}})},
    }});
    json bad_fullbody = {
        {"type", "fullbody"},
        {"frame_indices", json::array({0, 1})},
        {"local_joints_rot", axis_angle_block(2, joints)},
        {"root_positions", root_positions_block({{0.0, 0.9, 0.0}, {0.0, 1e39, 0.0}})},
    };
    indexed.push_back(std::move(bad_fullbody));
    expect_error(indexed.dump(),
                 {"constraint[1]", "fullbody", "root_positions", "frame 1", "component 1", "not finite"},
                 "non-finite: root_positions 1e39 reports constraint index 1 and frame index 1");

    json bad_local = json::array({{
        {"type", "fullbody"},
        {"frame_indices", json::array({0, 1})},
        {"local_joints_rot", axis_angle_block(2, joints)},
        {"root_positions", root_positions_block({{0.0, 0.9, 0.0}, {0.1, 1.0, 0.2}})},
    }});
    bad_local[0]["local_joints_rot"][1][5][2] = 1e39;
    expect_error(bad_local.dump(),
                 {"constraint[0]", "fullbody", "local_joints_rot", "frame 1", "joint 5", "component 2",
                  "not finite"},
                 "non-finite: local_joints_rot 1e39 reports frame/joint/component");

    json bad_smooth = json::array({{
        {"type", "fullbody"},
        {"frame_indices", json::array({0})},
        {"local_joints_rot", axis_angle_block(1, joints)},
        {"root_positions", root_positions_block({{0.0, 0.9, 0.0}})},
        {"smooth_root_2d", smooth_block({{1.0, 2.0}})},
    }});
    bad_smooth[0]["smooth_root_2d"][0][0] = 1e39;
    expect_error(bad_smooth.dump(),
                 {"constraint[0]", "fullbody", "smooth_root_2d", "frame 0", "component 0", "not finite"},
                 "non-finite: optional fullbody smooth_root_2d 1e39 is rejected");

    // NaN/Infinity are not valid JSON tokens; nlohmann rejects them at parse
    // time (structured error, no exception escape).
    expect_error(R"json([{"type":"root2d","frame_indices":[0],"smooth_root_2d":[[NaN,0.0]]}])json",
                 {"invalid constraints JSON"}, "non-finite: NaN literal is rejected");
    expect_error(R"json([{"type":"root2d","frame_indices":[0],"smooth_root_2d":[[Infinity,0.0]]}])json",
                 {"invalid constraints JSON"}, "non-finite: Infinity literal is rejected");
    expect_error(R"json([{"type":"root2d","frame_indices":[0],"smooth_root_2d":[[0.0,0.0]],"global_root_heading":[[-Infinity,0.0]]}])json",
                 {"invalid constraints JSON"}, "non-finite: -Infinity literal is rejected");
    expect_error(
        R"json([{"type":"fullbody","frame_indices":[0],"local_joints_rot":[[[0,0,0]]],"root_positions":[[NaN,1.0,0.0]]}])json",
        {"invalid constraints JSON"}, "non-finite: NaN literal in root_positions is rejected");

    // ---- finite axis-angle values that overflow inside Rodrigues math ----
    json huge_axis_angle = json::array({{
        {"type", "fullbody"},
        {"frame_indices", json::array({0})},
        {"local_joints_rot", axis_angle_block(1, joints)},
        {"root_positions", root_positions_block({{0.0, 0.9, 0.0}})},
    }});
    huge_axis_angle[0]["local_joints_rot"][0][0][0] = 1e30;
    expect_error(huge_axis_angle.dump(),
                 {"constraint[0]", "local_joints_rot", "frame 0", "joint 0", "not finite"},
                 "non-finite: finite 1e30 axis-angle overflow is rejected before FK");

    // ---- public constraint_set API: hand-built / mutated non-finite fields ----
    auto resolve_error = [&](json document) -> std::string {
        std::expected<std::vector<constraint_set>, std::string> parsed =
            kimodo::detail::parse_constraints_json(document.dump());
        if (!parsed || parsed->empty()) {
            return "<parse failed>";
        }
        std::expected<void, std::string> resolved = kimodo::detail::resolve_constraints(soma30, *parsed);
        return resolved ? std::string{} : resolved.error();
    };

    {
        json document = json::array({{
            {"type", "fullbody"},
            {"frame_indices", json::array({0, 1})},
            {"local_joints_rot", axis_angle_block(2, joints)},
            {"root_positions", root_positions_block({{0.0, 0.9, 0.0}, {0.1, 1.0, 0.2}})},
        }});
        std::expected<std::vector<constraint_set>, std::string> parsed =
            kimodo::detail::parse_constraints_json(document.dump());
        if (parsed && parsed->size() == 1) {
            (*parsed)[0].local_joints_rot[joints * 3 + 2] = std::numeric_limits<float>::infinity();
            std::expected<void, std::string> resolved = kimodo::detail::resolve_constraints(soma30, *parsed);
            reporter.check(!resolved && contains(resolved.error(), "constraint[0]") &&
                               contains(resolved.error(), "local_joints_rot") &&
                               contains(resolved.error(), "frame 1") &&
                               contains(resolved.error(), "component 2") &&
                               contains(resolved.error(), "not finite"),
                           "public API: non-finite local_joints_rot is rejected by resolve_constraints");
        } else {
            reporter.check(false, "public API: setup parse failed for local_joints_rot mutation");
        }
    }
    {
        json document = json::array({{
            {"type", "fullbody"},
            {"frame_indices", json::array({0, 1})},
            {"local_joints_rot", axis_angle_block(2, joints)},
            {"root_positions", root_positions_block({{0.0, 0.9, 0.0}, {0.1, 1.0, 0.2}})},
        }});
        std::expected<std::vector<constraint_set>, std::string> parsed =
            kimodo::detail::parse_constraints_json(document.dump());
        if (parsed && parsed->size() == 1) {
            (*parsed)[0].root_positions[3 + 0] = std::numeric_limits<float>::quiet_NaN();
            std::expected<void, std::string> resolved = kimodo::detail::resolve_constraints(soma30, *parsed);
            reporter.check(!resolved && contains(resolved.error(), "constraint[0]") &&
                               contains(resolved.error(), "root_positions") &&
                               contains(resolved.error(), "frame 1") && contains(resolved.error(), "not finite"),
                           "public API: NaN root_positions is rejected by resolve_constraints");
        } else {
            reporter.check(false, "public API: setup parse failed for root_positions mutation");
        }
    }
    {
        json document = json::array({{
            {"type", "root2d"},
            {"frame_indices", json::array({0, 1})},
            {"smooth_root_2d", smooth_block({{0.0, 0.0}, {0.0, 0.0}})},
            {"global_root_heading", json::array({json::array({1.0, 0.0}), json::array({0.0, 1.0})})},
        }});
        std::expected<std::vector<constraint_set>, std::string> parsed =
            kimodo::detail::parse_constraints_json(document.dump());
        if (parsed && parsed->size() == 1) {
            (*parsed)[0].smooth_root_2d[2 + 0] = std::numeric_limits<float>::infinity();
            std::expected<void, std::string> resolved = kimodo::detail::resolve_constraints(soma30, *parsed);
            reporter.check(!resolved && contains(resolved.error(), "constraint[0]") &&
                               contains(resolved.error(), "smooth_root_2d") &&
                               contains(resolved.error(), "frame 1") && contains(resolved.error(), "not finite"),
                           "public API: non-finite root2d smooth_root_2d is rejected");
        } else {
            reporter.check(false, "public API: setup parse failed for smooth_root mutation");
        }
        if (parsed && parsed->size() == 1) {
            std::expected<std::vector<constraint_set>, std::string> parsed_heading =
                kimodo::detail::parse_constraints_json(document.dump());
            if (parsed_heading && parsed_heading->size() == 1) {
                (*parsed_heading)[0].json_global_root_heading[1] = std::numeric_limits<float>::quiet_NaN();
                std::expected<void, std::string> resolved =
                    kimodo::detail::resolve_constraints(soma30, *parsed_heading);
                reporter.check(!resolved && contains(resolved.error(), "constraint[0]") &&
                                   contains(resolved.error(), "global_root_heading") &&
                                   contains(resolved.error(), "frame 0") && contains(resolved.error(), "not finite"),
                               "public API: NaN root2d global_root_heading is rejected");
            }
        }
    }
    reporter.check(resolve_error(json::array({{
                      {"type", "root2d"},
                      {"frame_indices", json::array({0})},
                      {"smooth_root_2d", smooth_block({{0.0, 0.0}})},
                  }}))
                       .empty(),
                   "public API: valid root2d still resolves");

    // ---- legitimate large finite values remain accepted ----
    {
        json document = json::array({{
            {"type", "root2d"},
            {"frame_indices", json::array({0})},
            {"smooth_root_2d", json::array({json::array({3.0e38, -3.0e38})})},
        }});
        std::expected<std::vector<constraint_set>, std::string> loaded =
            kimodo::detail::load_constraints_lst(soma30, document.dump());
        reporter.check(loaded.has_value() && loaded->size() == 1,
                       "large finite: root2d smooth_root_2d near FLT_MAX still loads");
        if (loaded) {
            const std::expected<kimodo::detail::condition_tensors, std::string> raw =
                kimodo::detail::create_conditions(soma30, *loaded, 1, false, {}, {});
            bool finite = raw.has_value();
            if (finite) {
                for (const float value : raw->observed) {
                    finite = finite && std::isfinite(value);
                }
            }
            reporter.check(finite, "large finite: raw conditioning of finite values produces finite observed");
        }
    }
    {
        json document = json::array({{
            {"type", "fullbody"},
            {"frame_indices", json::array({0})},
            {"local_joints_rot", axis_angle_block(1, joints)},
            {"root_positions", json::array({json::array({3.0e38, 0.9, -3.0e38})})},
        }});
        std::expected<std::vector<constraint_set>, std::string> loaded =
            kimodo::detail::load_constraints_lst(soma30, document.dump());
        reporter.check(loaded.has_value() && loaded->size() == 1 && loaded->at(0).resolved,
                       "large finite: fullbody root_positions near FLT_MAX still resolves");
        if (loaded) {
            const std::expected<kimodo::detail::condition_tensors, std::string> raw =
                kimodo::detail::create_conditions(soma30, *loaded, 1, false, {}, {});
            bool finite = raw.has_value();
            if (finite) {
                for (const float value : raw->observed) {
                    finite = finite && std::isfinite(value);
                }
            }
            reporter.check(finite, "large finite: fullbody near-FLT_MAX conditioning stays finite");
        }
    }
    // A huge finite *rotation* angle (1e30) is not a legitimate value: its
    // Rodrigues conversion overflows float32 and was rejected above.  A more
    // ordinary large angle (1e3 rad) remains accepted.
    {
        json document = json::array({{
            {"type", "fullbody"},
            {"frame_indices", json::array({0})},
            {"local_joints_rot", axis_angle_block(1, joints, 1.0e3)},
            {"root_positions", root_positions_block({{0.0, 0.9, 0.0}})},
        }});
        reporter.check(load_ok(soma30, document).size() == 1,
                       "large finite: 1000-radian axis-angle remains accepted");
    }
}

void test_type_helpers(test_reporter& reporter) {
    using kimodo::detail::constraint_type_name;
    using kimodo::detail::is_end_effector_type;
    using kimodo::detail::parse_constraint_type;
    bool round_trip = true;
    for (std::size_t index = 0; index < kimodo::detail::constraint_type_names.size(); ++index) {
        const std::string_view name = kimodo::detail::constraint_type_names[index];
        const std::optional<constraint_type> parsed = parse_constraint_type(name);
        if (!parsed || constraint_type_name(*parsed) != name ||
            static_cast<std::size_t>(*parsed) != index) {
            round_trip = false;
        }
    }
    reporter.check(round_trip, "constraint type names round-trip");
    reporter.check(!is_end_effector_type(constraint_type::root2d) &&
                       !is_end_effector_type(constraint_type::fullbody) &&
                       is_end_effector_type(constraint_type::left_hand) &&
                       is_end_effector_type(constraint_type::end_effector),
                   "is_end_effector_type covers exactly the EE family");
    reporter.check(find_skeleton_data("soma30") == find_skeleton_data("somaskel30") &&
                       find_skeleton_data("soma77") == find_skeleton_data("somaskel77") &&
                       find_skeleton_data("g1") == find_skeleton_data("g1skel34"),
                   "skeleton aliases resolve to the canonical skeletons");
}

} // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    test_reporter reporter;
    try {
        test_root2d(reporter);
        test_fullbody(reporter);
        test_soma_conversion(reporter);
        test_end_effectors(reporter);
        test_crop_move(reporter);
        test_parse_errors(reporter);
        test_json_hardening(reporter);
        test_non_finite_payloads(reporter);
        test_public_api_validation(reporter);
        test_float_indices_and_broadcast(reporter);
        test_resolve_reuse_rollback_and_enum(reporter);
        test_type_helpers(reporter);
    } catch (const std::exception& exception) {
        std::printf("[FAIL] unexpected exception: %s\n", exception.what());
        return 1;
    }
    return reporter.finish("kimodo-constraint-json-test");
}