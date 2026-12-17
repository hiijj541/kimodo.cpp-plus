// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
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
    const auto append_scalar = [&](std::size_t index, unsigned length) {
        for (std::size_t offset = 0; offset < length; ++offset)
            escaped.push_back(text[index + offset]);
    };
    for (std::size_t index = 0; index < text.size();) {
        const unsigned char character = static_cast<unsigned char>(text[index]);
        if (character < 0x80) {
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
            ++index;
            continue;
        }
        // Validate one UTF-8 sequence.  Invalid bytes would produce a JSON
        // string that is not valid UTF-8; substitute U+FFFD instead so
        // meta.json stays parseable for arbitrary prompt/path bytes.
        unsigned length = 0;
        if (character >= 0xc2 && character <= 0xdf) length = 2;
        else if (character >= 0xe0 && character <= 0xef) length = 3;
        else if (character >= 0xf0 && character <= 0xf4) length = 4;
        bool valid = length != 0 && index + length <= text.size();
        if (valid) {
            for (unsigned offset = 1; offset < length; ++offset) {
                if ((static_cast<unsigned char>(text[index + offset]) & 0xc0) != 0x80) {
                    valid = false;
                    break;
                }
            }
        }
        if (valid) {
            const unsigned char second = static_cast<unsigned char>(text[index + 1]);
            if ((character == 0xe0 && second < 0xa0) ||
                (character == 0xed && second >= 0xa0) ||
                (character == 0xf0 && second < 0x90) ||
                (character == 0xf4 && second >= 0x90))
                valid = false;
        }
        if (valid) {
            append_scalar(index, length);
            index += length;
        } else {
            escaped += "\\ufffd";
            ++index;
        }
    }
    return escaped;
}

} // namespace kimodo::detail
