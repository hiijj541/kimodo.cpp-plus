// SPDX-FileCopyrightText: Copyright (c) 2026 LocalAI authors.
// SPDX-FileCopyrightText: Portions derived from NVIDIA Kimodo, Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Small helpers shared by kmd-constraint-dump (constraint_dump.cpp) and its
// integration test. Kept in a header so the defensive conversions can be unit
// tested directly without invoking the CLI process.

#pragma once

#include <cstdint>
#include <expected>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace kimodo::constraint_dump {

// Converts resolved constraint frame indices (int64) to the int32 layout of the
// --fk-dump frame_indices.i32 files. Returns a structured error instead of
// silently truncating when a value does not fit (defensive: frame indices are
// validated against T elsewhere, but the writer must never wrap).
[[nodiscard]] inline std::expected<std::vector<std::int32_t>, std::string>
frame_indices_to_i32(std::span<const std::int64_t> frame_indices) {
    std::vector<std::int32_t> converted(frame_indices.size());
    for (std::size_t index = 0; index < frame_indices.size(); ++index) {
        const std::int64_t value = frame_indices[index];
        if (value < 0 || value > std::numeric_limits<std::int32_t>::max()) {
            return std::unexpected("cannot dump frame index " + std::to_string(value) +
                                   " as a non-negative int32 (out of range)");
        }
        converted[index] = static_cast<std::int32_t>(value);
    }
    return converted;
}

} // namespace kimodo::constraint_dump