// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdio>
#include <string>
#include <string_view>

namespace kimodo::detail {

// Minimal JSON string-content escaper shared by the meta.json writers (model
// features meta and the CLI --condition-out meta).  Paths are embedded as JSON
// strings, so a Windows path backslash or a quote must be escaped; writing the
// raw text produces an unparsable document.
[[nodiscard]] inline std::string json_escape(std::string_view text) {
    std::string escaped;
    escaped.reserve(text.size() + 2);
    char buffer[8];
    for (const unsigned char character : text) {
        switch (character) {
            case '"': escaped += "\\\""; break;
            case '\\': escaped += "\\\\"; break;
            case '\n': escaped += "\\n"; break;
            case '\r': escaped += "\\r"; break;
            case '\t': escaped += "\\t"; break;
            default:
                if (character < 0x20) {
                    std::snprintf(buffer, sizeof(buffer), "\\u%04x", static_cast<unsigned>(character));
                    escaped += buffer;
                } else {
                    escaped.push_back(static_cast<char>(character));
                }
                break;
        }
    }
    return escaped;
}

} // namespace kimodo::detail
