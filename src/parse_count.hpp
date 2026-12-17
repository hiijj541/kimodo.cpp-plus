// SPDX-License-Identifier: Apache-2.0
// Strict unsigned-integer parsing shared by the CLI and developer tools.
//
// std::stoul / std::stoull silently wrap or truncate on overflow and accept a
// leading sign, so every count flag uses from_chars with full-consumption and
// an explicit optional upper bound (M-11).
#pragma once

#include <charconv>
#include <expected>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>

namespace kimodo::detail {

template <typename T>
[[nodiscard]] inline std::expected<T, std::string> parse_count(
    std::string_view text, std::string_view name,
    T maximum = std::numeric_limits<T>::max()) {
    static_assert(std::is_integral_v<T> && std::is_unsigned_v<T>,
                  "parse_count requires an unsigned integral type");
    if (text.empty())
        return std::unexpected("invalid " + std::string(name) + ": empty value");
    if (text.front() == '+' || text.front() == '-')
        return std::unexpected("invalid " + std::string(name) + ": " +
                               std::string(text));
    T value{};
    const char *begin = text.data();
    const char *end = begin + text.size();
    const auto [pointer, error] = std::from_chars(begin, end, value, 10);
    if (error != std::errc() || pointer != end)
        return std::unexpected("invalid " + std::string(name) + ": " +
                               std::string(text));
    if (value > maximum)
        return std::unexpected(std::string(name) + " exceeds maximum " +
                               std::to_string(maximum) + ": " + std::string(text));
    return value;
}

template <typename T>
[[nodiscard]] inline T parse_count_or_throw(
    std::string_view text, std::string_view name,
    T maximum = std::numeric_limits<T>::max()) {
    const auto parsed = parse_count<T>(text, name, maximum);
    if (!parsed) throw std::runtime_error(parsed.error());
    return *parsed;
}

} // namespace kimodo::detail
