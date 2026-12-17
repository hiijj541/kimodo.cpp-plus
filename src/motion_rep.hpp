#pragma once

#include <cstddef>
#include <expected>
#include <span>
#include <string>
#include <vector>

namespace kimodo::detail {

// Exact SMPL-X RP global-root -> local-root conditioning boundary.  Inputs and
// output are row-major [batch, frames, feature], with feature widths 5 and 4.
// The motion_mask argument is the per-frame x_pad_mask [batch, frames]; each
// sample's valid length is the number of frames > 0.5, matching upstream
// lengths = x_pad_mask.sum(-1).
std::expected<std::vector<float>, std::string> global_root_to_local_root(
    std::span<const float> normalized_global_root,
    std::span<const float> motion_mask,
    std::size_t batch, std::size_t frames,
    std::span<const float> global_mean, std::span<const float> global_std,
    std::span<const float> local_mean, std::span<const float> local_std,
    float fps = 30.f);

// Per-sample valid frame counts from a row-major [batch, frames] 0/1 mask.
// Values > 0.5 count as valid; the mask must be a contiguous prefix per sample.
std::expected<std::vector<std::size_t>, std::string> pad_mask_lengths(
    std::span<const float> pad_mask, std::size_t batch, std::size_t frames);

// kimodo/motion_rep/stats.py Stats.normalize / unnormalize, f32:
//   normalize(x)   = (x - mean) / sqrt(std^2 + eps)
//   unnormalize(x) = x * sqrt(std^2 + eps) + mean
// The values tensor is row-major [rows, width] and mean/std have exactly
// width entries.
std::expected<std::vector<float>, std::string> normalize_features(
    std::span<const float> values, std::size_t rows,
    std::span<const float> mean, std::span<const float> stddevs, float eps = 1.e-5f);
std::expected<std::vector<float>, std::string> unnormalize_features(
    std::span<const float> values, std::size_t rows,
    std::span<const float> mean, std::span<const float> stddevs, float eps = 1.e-5f);
// In-place forms shared by sequence.cpp and the allocating wrappers above.
// They validate dimensions, finite statistics and finite values, and compute
// sqrt(std^2 + eps) without FMA contraction so the result matches torch's
// separate mul/add operations bit-for-bit on aarch64.
std::expected<void, std::string> normalize_features_in_place(
    std::span<float> values, std::size_t rows,
    std::span<const float> mean, std::span<const float> stddevs, float eps = 1.e-5f);
std::expected<void, std::string> unnormalize_features_in_place(
    std::span<float> values, std::size_t rows,
    std::span<const float> mean, std::span<const float> stddevs, float eps = 1.e-5f);

} // namespace kimodo::detail
