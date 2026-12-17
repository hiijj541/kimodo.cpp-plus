// Unit tests for variable-length padding math:
//  - per-sample lengths from an x_pad_mask (upstream lengths = sum(mask)),
//  - global_root_to_local_root using those lengths (valid frames match the
//    upstream compute_vel_angle / compute_vel_xyz formulas; padded frames are
//    irrelevant and only valid frames are checked),
//  - the additive attention padding bias built for ggml_soft_max_ext,
//  - Stats.normalize / unnormalize with sqrt(std^2 + 1e-5) (feature
//    denormalization formula used for the raw feature output).

#include "diffusion.hpp"
#include "motion_rep.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {
using kimodo::detail::global_root_to_local_root;
using kimodo::detail::normalize_features;
using kimodo::detail::pad_mask_lengths;
using kimodo::detail::unnormalize_features;

float from_bits(std::uint32_t value) {
    float result = 0.f;
    std::memcpy(&result, &value, sizeof(result));
    return result;
}

// Golden F32 values generated with numpy float32 from the exact formulas in
// kimodo/motion_rep/stats.py and feature_utils.py (see the T8 report).
void test_normalization() {
    const float mean[]{0.1f, -0.2f, 0.3f, 0.f, 0.05f};
    const float stddev[]{1.0f, 0.5f, 2.0f, 0.25f, 3.0f};
    const float normalized[]{1.5f, -0.5f, 0.f, 2.0f, -1.0f};
    const std::uint32_t raw_bits[]{
        0x3fcccd0cu, 0xbee6670eu, 0x3e99999au, 0x3f00029fu, 0xc03cccd4u};
    const std::uint32_t roundtrip_bits[]{
        0x3fc00000u, 0xbf000000u, 0x00000000u, 0x40000000u, 0xbf800000u};
    auto raw = unnormalize_features(normalized, 1, mean, stddev);
    assert(raw && raw->size() == 5);
    for (std::size_t i = 0; i < 5; ++i) {
        const float expected = from_bits(raw_bits[i]);
        // Allow one ULP-ish difference from FMA contraction in the compile of
        // the library; the formula itself must match.
        assert(std::abs((*raw)[i] - expected) <= 1e-6f * (1.f + std::abs(expected)));
    }
    auto roundtrip = normalize_features(*raw, 1, mean, stddev);
    assert(roundtrip && roundtrip->size() == 5);
    for (std::size_t i = 0; i < 5; ++i) {
        const float expected = from_bits(roundtrip_bits[i]);
        assert(std::abs((*roundtrip)[i] - expected) <= 1e-6f * (1.f + std::abs(expected)));
    }
    // Row-major batch handling: two rows, width 3.
    const float mean3[]{1.f, -2.f, 0.5f};
    const float std3[]{0.1f, 2.f, 0.f};
    const float values[]{1.f, 2.f, 3.f, -1.f, 0.f, 0.25f};
    auto unnormalized = unnormalize_features(values, 2, mean3, std3);
    assert(unnormalized && unnormalized->size() == 6);
    const std::uint32_t expected_bits[]{
        0x3f8cce70u, 0x40000014u, 0x3f026dbbu,
        0x3f666320u, 0xc0000000u, 0x3f0033d0u};
    for (std::size_t i = 0; i < 6; ++i) {
        const float expected = from_bits(expected_bits[i]);
        assert(std::abs((*unnormalized)[i] - expected) <= 1e-6f * (1.f + std::abs(expected)));
    }
    // Error cases.
    assert(!unnormalize_features(values, 0, mean3, std3));
    assert(!unnormalize_features(values, 2, mean3, std3, -1.f));
    const float bad_std[]{1.f, std::numeric_limits<float>::quiet_NaN(), 1.f};
    assert(!unnormalize_features(values, 2, mean3, bad_std));
    // L-032: zero standard deviation is valid (sqrt(0^2 + eps) > 0); only
    // non-finite statistics are rejected.
    const float zero_std[]{1.f, 0.f, 2.f};
    auto zero_std_values = unnormalize_features(values, 2, mean3, zero_std);
    assert(zero_std_values && zero_std_values->size() == 6);
    for (const float value : *zero_std_values) assert(std::isfinite(value));
}

void test_root_local_lengths() {
    // Root input golden (row-major [2, 4, 5]); sample 0 is full length 4,
    // sample 1 is length 2 with two padded frames.
    const std::uint32_t root_bits[]{
        0x3f800000u, 0x3f000000u, 0x40000000u, 0x3f800000u, 0x00000000u,
        0x3f8ccccdu, 0x3f000000u, 0x40000000u, 0x3f7eb898u, 0x3dcc7576u,
        0x3f99999au, 0x3f19999au, 0x40066666u, 0x3f7ae5a5u, 0xbe4b6ff9u,
        0x3faccccdu, 0x3f333333u, 0x400ccccdu, 0x3f7490efu, 0x3e974e6du,
        0xbf800000u, 0x3e800000u, 0x3f000000u, 0x3f60a940u, 0x3ef57744u,
        0xbf666666u, 0x3e800000u, 0x3f19999au, 0x3f6bcaa7u, 0xbec761d7u,
        0x00000000u, 0x00000000u, 0x00000000u, 0x3f800000u, 0x00000000u,
        0x00000000u, 0x00000000u, 0x00000000u, 0x3f800000u, 0x00000000u};
    std::vector<float> root(40);
    for (std::size_t i = 0; i < root.size(); ++i) root[i] = from_bits(root_bits[i]);
    const std::vector<float> mask{1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 0.f, 0.f};
    const float global_mean[]{0.1f, -0.2f, 0.3f, 0.25f, -0.05f};
    const float global_std[]{1.f, 0.5f, 2.f, 0.25f, 3.f};
    const float local_mean[]{0.01f, -0.02f, 0.03f, 0.04f};
    const float local_std[]{1.f, 2.f, 0.5f, 4.f};
    auto local = global_root_to_local_root(root, mask, 2, 4, global_mean, global_std,
                                           local_mean, local_std);
    assert(local && local->size() == 32);
    const std::uint32_t expected_bits[]{
        0x41872895u, 0x3fc147deu, 0xbd75c14cu, 0x3b23ec05u,
        0xc225bb7bu, 0x3fc147deu, 0x413f0936u, 0x3b23ec05u,
        0x426b06e2u, 0x4010a3ffu, 0x413f0972u, 0x3c75c8deu,
        0x426b06e2u, 0x4010a3ffu, 0x413f0972u, 0x3ce14b55u,
        0xc2926b68u, 0x3fc147deu, 0x413f0954u, 0xbceb83cbu,
        0xc2926b68u, 0x3fc147deu, 0x413f0954u, 0xbceb83cbu,
        0xbc23d6d4u, 0x3c23d6fdu, 0xbd75c14cu, 0xbd75c28cu,
        0xbc23d6d4u, 0x3c23d6fdu, 0xbd75c14cu, 0xbd75c28cu,
        0xbc23d6d4u, 0x3c23d6fdu, 0xbd75c14cu, 0xbd75c28cu};
    // L-028: padded frames keep the upstream raw differences (the trailing
    // zero-pad frame has zero velocity and each padded frame t uses
    // positions[t+1] - positions[t]); the golden covers all 32 rows.
    for (std::size_t i = 0; i < 32; ++i) {
        const float expected = from_bits(expected_bits[i]);
        const float difference = std::abs((*local)[i] - expected);
        if (difference > 1e-5f * (1.f + std::abs(expected)))
            std::fprintf(stderr, "root local row %zu: got %.9g expected %.9g\n",
                         i, static_cast<double>((*local)[i]), static_cast<double>(expected));
        assert(difference <= 1e-5f * (1.f + std::abs(expected)));
    }
    // L-029: a one-frame sample is valid upstream (compute_vel_xyz and
    // compute_vel_angle replace frame 0 with zero velocity via velocity_prev).
    std::vector<float> short_mask{1.f, 1.f, 1.f, 1.f, 1.f, 0.f, 0.f, 0.f};
    auto short_local = global_root_to_local_root(root, short_mask, 2, 4, global_mean, global_std,
                                                 local_mean, local_std);
    assert(short_local && short_local->size() == 32);
    {
        const float local_epsilon = 1.e-5f;
        const float local_scale[4] = {
            std::sqrt(local_std[0] * local_std[0] + local_epsilon),
            std::sqrt(local_std[1] * local_std[1] + local_epsilon),
            std::sqrt(local_std[2] * local_std[2] + local_epsilon),
            std::sqrt(local_std[3] * local_std[3] + local_epsilon),
        };
        const float y = root[4 * 5 + 1] * std::sqrt(global_std[1] * global_std[1] + local_epsilon) +
                        global_mean[1];
        const float expected_first[4] = {
            (0.f - local_mean[0]) / local_scale[0],
            (0.f - local_mean[1]) / local_scale[1],
            (0.f - local_mean[2]) / local_scale[2],
            (y - local_mean[3]) / local_scale[3],
        };
        for (std::size_t d = 0; d < 4; ++d)
            assert(std::abs((*short_local)[4 * 4 + d] - expected_first[d]) <=
                   1.e-5f * (1.f + std::abs(expected_first[d])));
    }
}

void test_pad_mask_helpers() {
    using kimodo::detail::build_attention_padding_bias;
    using kimodo::detail::pad_mask_all_valid;
    using kimodo::detail::validate_pad_mask;
    const std::vector<float> mask{1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 0.f, 0.f};
    auto lengths = pad_mask_lengths(mask, 2, 4);
    assert(lengths && (*lengths)[0] == 4 && (*lengths)[1] == 2);
    std::vector<std::size_t> validated;
    assert(validate_pad_mask(mask, 2, 4, &validated));
    assert(validated == *lengths);
    assert(!pad_mask_all_valid(mask, 2, 4));
    assert(pad_mask_all_valid({}, 2, 4));
    const std::vector<float> all_valid(8, 1.f);
    assert(pad_mask_all_valid(all_valid, 2, 4));
    const std::vector<float> non_contiguous{1.f, 0.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f};
    assert(!pad_mask_lengths(non_contiguous, 2, 4));
    const std::vector<float> empty_sample{1.f, 1.f, 1.f, 1.f, 0.f, 0.f, 0.f, 0.f};
    assert(!pad_mask_lengths(empty_sample, 2, 4));
    assert(!pad_mask_lengths(mask, 2, 3));
    // Attention bias: additive 0 / -inf, row = query, column = key, layout
    // index = (b * seq + query) * seq + key, seq = prefix + frames.
    const std::size_t prefix = 3, frames = 4, batch = 2;
    const std::size_t sequence = prefix + frames;
    const auto built = build_attention_padding_bias(mask, batch, frames, prefix);
    assert(built);
    const std::vector<float> &bias = *built;
    assert(bias.size() == batch * sequence * sequence);
    for (std::size_t b = 0; b < batch; ++b) {
        for (std::size_t query = 0; query < sequence; ++query) {
            for (std::size_t key = 0; key < sequence; ++key) {
                const float value = bias[(b * sequence + query) * sequence + key];
                if (key < prefix) {
                    assert(value == 0.f);
                } else {
                    const float valid = mask[b * frames + (key - prefix)];
                    if (valid > 0.5f) assert(value == 0.f);
                    else assert(std::isinf(value) && value < 0.f);
                }
            }
        }
    }
    // Rows are identical for every query (bidirectional attention).
    for (std::size_t b = 0; b < batch; ++b)
        for (std::size_t query = 1; query < sequence; ++query)
            for (std::size_t key = 0; key < sequence; ++key)
                assert(bias[(b * sequence) * sequence + key] ==
                       bias[(b * sequence + query) * sequence + key]);
    // Per-key bias (P-10): the denoiser broadcasts this [batch, seq] buffer to
    // the full mask inside the ggml graph instead of materializing it on the
    // host.  Expanding it here must reproduce the reference matrix exactly.
    const auto built_keys = kimodo::detail::build_attention_padding_key_bias(
        mask, batch, frames, prefix);
    assert(built_keys);
    assert(built_keys->size() == batch * sequence);
    for (std::size_t b = 0; b < batch; ++b) {
        for (std::size_t key = 0; key < sequence; ++key) {
            const float key_value = (*built_keys)[b * sequence + key];
            if (key < prefix) {
                assert(key_value == 0.f);
            } else {
                const float valid = mask[b * frames + (key - prefix)];
                if (valid > 0.5f) assert(key_value == 0.f);
                else assert(std::isinf(key_value) && key_value < 0.f);
            }
            // key bias is identical for every query row of the reference matrix.
            assert(bias[(b * sequence) * sequence + key] == key_value);
        }
    }
    assert(!kimodo::detail::build_attention_padding_key_bias(mask, 2, 3, prefix));
    assert(!kimodo::detail::build_attention_padding_key_bias(mask, 0, 4, prefix));
    assert(!kimodo::detail::build_attention_padding_key_bias({}, 2, 4, prefix));

    // L-027 numeric masked-attention oracle: softmax(scores + additive bias)
    // must equal softmax over valid keys only for the non-uniform mask above.
    {
        const std::vector<float> key_scores = {0.2f, -0.3f, 0.5f, 0.1f, 0.4f, -0.2f, 0.7f};
        assert(key_scores.size() == sequence);
        for (std::size_t b = 0; b < batch; ++b) {
            std::vector<bool> is_valid_key(sequence, true);
            for (std::size_t key = prefix; key < sequence; ++key)
                is_valid_key[key] = mask[b * frames + (key - prefix)] > 0.5f;
            float maximum = -std::numeric_limits<float>::infinity();
            for (std::size_t key = 0; key < sequence; ++key)
                if (is_valid_key[key]) maximum = std::max(maximum, key_scores[key]);
            float reference_sum = 0.f;
            for (std::size_t key = 0; key < sequence; ++key) {
                if (!is_valid_key[key]) continue;
                reference_sum += std::exp(key_scores[key] - maximum);
            }
            for (std::size_t query = 0; query < sequence; ++query) {
                const std::size_t row = (b * sequence + query) * sequence;
                float biased_maximum = -std::numeric_limits<float>::infinity();
                for (std::size_t key = 0; key < sequence; ++key)
                    biased_maximum = std::max(biased_maximum, key_scores[key] + bias[row + key]);
                assert(std::isfinite(biased_maximum));
                float biased_sum = 0.f;
                for (std::size_t key = 0; key < sequence; ++key)
                    biased_sum += std::exp(key_scores[key] + bias[row + key] - biased_maximum);
                for (std::size_t key = 0; key < sequence; ++key) {
                    const float actual =
                        std::exp(key_scores[key] + bias[row + key] - biased_maximum) / biased_sum;
                    const float expected = is_valid_key[key]
                        ? std::exp(key_scores[key] - maximum) / reference_sum
                        : 0.f;
                    assert(std::abs(actual - expected) <= 1e-6f);
                    if (!is_valid_key[key]) assert(actual == 0.f);
                }
            }
        }
    }
    // m8: the builder validates the [batch, frames] mask extent itself, so a
    // direct caller can never read outside the mask.  An absent/empty mask is
    // rejected (only validate_pad_mask/pad_mask_all_valid give it "no
    // padding" semantics).
    assert(!build_attention_padding_bias(mask, 2, 3, prefix));   // size mismatch
    assert(!build_attention_padding_bias(mask, 3, 4, prefix));   // size mismatch
    assert(!build_attention_padding_bias(mask, 0, 4, prefix));   // zero batch
    assert(!build_attention_padding_bias(mask, 2, 0, prefix));   // zero frames
    assert(!build_attention_padding_bias({}, 2, 4, prefix));     // no mask span
    // pad_mask_all_valid: absent mask means all-valid; a supplied mask with a
    // zero batch/frames extent or the wrong size is invalid.
    assert(pad_mask_all_valid({}, 0, 0));
    assert(!pad_mask_all_valid(mask, 0, 4));
    assert(!pad_mask_all_valid(mask, 2, 0));
    assert(!pad_mask_all_valid(mask, 2, 3));
    assert(!pad_mask_all_valid(all_valid, 2, 3));
}
} // namespace

int main() {
    test_normalization();
    test_root_local_lengths();
    test_pad_mask_helpers();
    std::printf("padding tests passed\n");
    return 0;
}
