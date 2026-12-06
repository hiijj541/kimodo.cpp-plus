// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// T9 parity probe: exercise the library-level "global positions without smooth
// root" guard directly, because it cannot be triggered through constraints.json
// (all seven upstream JSON constraint types write the smooth root together with
// the global positions; only externally built index_dict/data_dict buffers hit
// the guard).  The expected message is upstream's exact ValueError text.
//
// compile (done by tests/parity/compare.py):
//   g++ -std=c++23 -O2 -I src/constraint -I third_party conditioning_error_probe.cpp
//       -L <build>/src/constraint -lkimodo_constraint -o <build>/conditioning_error_probe

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "conditioning.hpp"

int main() {
    // T = 2 frames, motion_dim = 10 (contents are irrelevant); global positions
    // for frame 0 are gathered but the smooth-root x/z cells (columns 0 and 2)
    // were never masked.
    constexpr std::size_t frames = 2;
    constexpr std::size_t motion_dim = 10;
    const std::vector<std::int64_t> position_frames{0};
    std::vector<float> mask(frames * motion_dim, 0.0F);

    const std::expected<void, std::string> result =
        kimodo::detail::validate_global_positions_have_smooth_root(position_frames, mask, frames, motion_dim);
    if (result.has_value()) {
        std::printf("UNEXPECTED_OK: guard accepted global positions without smooth root\n");
        return 1;
    }
    std::printf("%s\n", result.error().c_str());
    return 0;
}
