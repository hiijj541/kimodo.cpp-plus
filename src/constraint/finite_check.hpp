// SPDX-FileCopyrightText: Copyright (c) 2026 LocalAI authors.
// SPDX-FileCopyrightText: Portions derived from NVIDIA Kimodo, Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Shared finiteness validation for constraint payloads.
//
// JSON accepts finite doubles such as 1e39 that overflow binary32 to +inf;
// upstream torch then propagates inf/NaN through FK and writes them into the
// observed buffer with mask=1.  The constraint module validates every numeric
// payload before FK/conditioning and returns a structured error naming the
// field and frame index (plus joint/component when applicable).
//
// This header is internal to src/constraint (no GGML, no JSON dependency).

#pragma once

#include <cmath>
#include <cstddef>
#include <expected>
#include <span>
#include <string>
#include <string_view>

namespace kimodo::detail::finite_check {

// Human-readable location of one element in a frame-major array.
//   frame_width: elements per frame (e.g. 3 for root_positions, J*3 for joints)
//   joint_width: elements per joint when the frame is joint-major, 0 otherwise
[[nodiscard]] inline std::string describe_location(std::size_t index, std::size_t frame_width,
                                                   std::size_t joint_width) {
    if (frame_width == 0) {
        return "element " + std::to_string(index);
    }
    const std::size_t frame = index / frame_width;
    const std::size_t within = index % frame_width;
    std::string location = "frame " + std::to_string(frame);
    if (joint_width != 0) {
        location += " joint " + std::to_string(within / joint_width);
        if (joint_width > 1) {
            location += " component " + std::to_string(within % joint_width);
        }
        return location;
    }
    if (frame_width > 1) {
        location += " component " + std::to_string(within);
    }
    return location;
}

// Returns an error for the first non-finite value.  `prefix` is the caller's
// structured context ("constraint[<i>] (<type>): ", or the type prefix used by
// resolve_constraint).  `reason` completes the message.
[[nodiscard]] inline std::expected<void, std::string>
validate_span(std::span<const float> values, std::string_view field, const std::string& prefix,
              std::size_t frame_width, std::size_t joint_width = 0,
              std::string_view reason = "float32 overflow or non-finite input") {
    for (std::size_t index = 0; index < values.size(); ++index) {
        if (std::isfinite(values[index])) {
            continue;
        }
        return std::unexpected(prefix + "field '" + std::string(field) + "' " +
                               describe_location(index, frame_width, joint_width) + " is not finite (" +
                               std::string(reason) + ")");
    }
    return {};
}

} // namespace kimodo::detail::finite_check
