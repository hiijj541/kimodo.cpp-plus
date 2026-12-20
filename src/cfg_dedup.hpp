#pragma once

#include "diffusion.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <unordered_map>
#include <vector>

namespace kimodo::detail {

// A batch row feeds the two-stage denoiser through exactly these per-row
// inputs.  Two rows with byte-identical values produce bit-identical
// predictions (GGML batch elements are independent), so identical rows can be
// collapsed before the expensive transformer pass and expanded back
// afterwards.  Byte comparison preserves signed zero and NaN payloads.
struct cfg_row_view {
    std::span<const float> motion_and_mask;
    std::span<const float> text;
    float heading;
    std::span<const float> pad_mask;
    float timestep;
};

struct cfg_row_dedup {
    std::vector<std::size_t> unique_rows;    // first occurrence of each unique row
    std::vector<std::size_t> row_to_unique;  // original row -> unique row index
};

inline void cfg_row_hash_bytes(std::uint64_t &state, const void *data,
                               std::size_t bytes) noexcept {
    const auto *bytes_ptr = static_cast<const unsigned char *>(data);
    state = (state ^ static_cast<std::uint64_t>(bytes)) * 0x100000001b3ULL;
    while (bytes >= sizeof(std::uint64_t)) {
        std::uint64_t word = 0;
        std::memcpy(&word, bytes_ptr, sizeof(word));
        state = (state ^ word) * 0x9e3779b185ebca87ULL;
        state ^= state >> 29;
        bytes_ptr += sizeof(word);
        bytes -= sizeof(word);
    }
    if (bytes != 0) {
        std::uint64_t tail = 0;
        std::memcpy(&tail, bytes_ptr, bytes);
        state = (state ^ tail) * 0x9e3779b185ebca87ULL;
        state ^= state >> 29;
    }
}

inline std::uint64_t cfg_row_hash(const cfg_row_view &row) noexcept {
    std::uint64_t state = 0xcbf29ce484222325ULL;
    cfg_row_hash_bytes(state, row.motion_and_mask.data(),
                       row.motion_and_mask.size() * sizeof(float));
    cfg_row_hash_bytes(state, row.text.data(), row.text.size() * sizeof(float));
    cfg_row_hash_bytes(state, &row.heading, sizeof(row.heading));
    cfg_row_hash_bytes(state, row.pad_mask.data(),
                       row.pad_mask.size() * sizeof(float));
    cfg_row_hash_bytes(state, &row.timestep, sizeof(row.timestep));
    state ^= state >> 30;
    state *= 0xbf58476d1ce4e5b9ULL;
    state ^= state >> 27;
    state *= 0x94d049bb133111ebULL;
    return state ^ (state >> 31);
}

inline bool cfg_rows_identical(const cfg_row_view &a, const cfg_row_view &b) noexcept {
    return std::memcmp(a.motion_and_mask.data(), b.motion_and_mask.data(),
                       a.motion_and_mask.size() * sizeof(float)) == 0 &&
           std::memcmp(a.text.data(), b.text.data(),
                       a.text.size() * sizeof(float)) == 0 &&
           std::memcmp(&a.heading, &b.heading, sizeof(float)) == 0 &&
           std::memcmp(a.pad_mask.data(), b.pad_mask.data(),
                       a.pad_mask.size() * sizeof(float)) == 0 &&
           std::memcmp(&a.timestep, &b.timestep, sizeof(float)) == 0;
}

inline cfg_row_dedup deduplicate_cfg_rows(const cfg_batch &prepared,
                                          std::span<const float> timesteps,
                                          std::size_t rows, std::size_t frames,
                                          std::size_t dim) {
    const std::size_t motion_stride = frames * 2 * dim;
    constexpr std::size_t text_stride = 4096;
    const std::size_t pad_stride = frames;
    const auto row_at = [&](std::size_t row) {
        return cfg_row_view{
            std::span<const float>(prepared.motion_and_mask.data() + row * motion_stride,
                                   motion_stride),
            std::span<const float>(prepared.text.data() + row * text_stride, text_stride),
            prepared.headings[row],
            std::span<const float>(prepared.pad_mask.data() + row * pad_stride, pad_stride),
            timesteps[row],
        };
    };
    cfg_row_dedup result;
    result.unique_rows.reserve(rows);
    result.row_to_unique.resize(rows);
    if (rows == 1) {
        result.unique_rows.push_back(0);
        result.row_to_unique[0] = 0;
        return result;
    }
    std::unordered_map<std::uint64_t, std::vector<std::size_t>> buckets;
    for (std::size_t row = 0; row < rows; ++row) {
        const cfg_row_view view = row_at(row);
        auto &bucket = buckets[cfg_row_hash(view)];
        std::size_t match = result.unique_rows.size();
        for (const std::size_t candidate : bucket) {
            if (cfg_rows_identical(view, row_at(result.unique_rows[candidate]))) {
                match = candidate;
                break;
            }
        }
        if (match == result.unique_rows.size()) {
            match = result.unique_rows.size();
            result.unique_rows.push_back(row);
            bucket.push_back(match);
        }
        result.row_to_unique[row] = match;
    }
    return result;
}

} // namespace kimodo::detail
