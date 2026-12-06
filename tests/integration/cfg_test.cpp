// Unit tests for the exact upstream CFG batch construction / reduction.
//
// Reference: kimodo/model/cfg.py (nocfg = single pass; regular = [cond, uncond];
// separated = [text, constraint, uncond], observed repeated into every branch,
// feature mask only on the constraint branch).  No GGML or weights needed: the
// "denoiser" is replaced by constant per-branch predictions to verify the
// reduction formula.

#include "diffusion.hpp"

#include <kimodo/kimodo.hpp>

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

namespace {
using kimodo::detail::cfg_type;

// n2: the public API enum (<kimodo/cfg_type.h>), the internal diffusion-helper
// alias and the stable C ABI enum must all describe the same type/values.
static_assert(std::is_same_v<kimodo::cfg_type, kimodo::detail::cfg_type>);
static_assert(static_cast<int>(kimodo::cfg_type::nocfg) == KIMODO_CFG_NOCFG);
static_assert(static_cast<int>(kimodo::cfg_type::regular) == KIMODO_CFG_REGULAR);
static_assert(static_cast<int>(kimodo::cfg_type::separated) == KIMODO_CFG_SEPARATED);

void test_types() {
    using kimodo::detail::cfg_batch_multiplier;
    // The shared enum's numeric values are the upstream CFG_TYPES order.
    static_assert(static_cast<int>(cfg_type::nocfg) == 0);
    static_assert(static_cast<int>(cfg_type::regular) == 1);
    static_assert(static_cast<int>(cfg_type::separated) == 2);
    // n2: the enum type is shared, so the public kimodo:: helpers and the
    // internal kimodo::detail:: helpers now take the same type; qualify the
    // calls to test the detail:: implementations unambiguously.
    assert(cfg_batch_multiplier(cfg_type::nocfg) == 1);
    assert(cfg_batch_multiplier(cfg_type::regular) == 2);
    assert(cfg_batch_multiplier(cfg_type::separated) == 3);
    assert(std::strcmp(kimodo::detail::cfg_type_name(cfg_type::nocfg), "nocfg") == 0);
    assert(std::strcmp(kimodo::detail::cfg_type_name(cfg_type::regular), "regular") == 0);
    assert(std::strcmp(kimodo::detail::cfg_type_name(cfg_type::separated), "separated") == 0);
    assert(kimodo::detail::parse_cfg_type("nocfg") &&
           *kimodo::detail::parse_cfg_type("nocfg") == cfg_type::nocfg);
    assert(kimodo::detail::parse_cfg_type("regular") &&
           *kimodo::detail::parse_cfg_type("regular") == cfg_type::regular);
    assert(kimodo::detail::parse_cfg_type("separated") &&
           *kimodo::detail::parse_cfg_type("separated") == cfg_type::separated);
    assert(!kimodo::detail::parse_cfg_type(""));
    assert(!kimodo::detail::parse_cfg_type("Separated"));
    // The public aliases must agree with the internal ones (single enum type).
    assert(kimodo::parse_cfg_type("separated") &&
           *kimodo::parse_cfg_type("separated") == cfg_type::separated);
    assert(std::strcmp(kimodo::cfg_type_name(cfg_type::nocfg),
                       kimodo::detail::cfg_type_name(cfg_type::nocfg)) == 0);
}

struct fixture {
    static constexpr std::size_t batch = 2, frames = 3, dim = 2;
    std::vector<float> motion, embeddings, observed, observed_mask, headings, pad_mask;
    fixture() {
        motion.resize(batch * frames * dim);
        observed.resize(batch * frames * dim);
        observed_mask.resize(batch * frames * dim);
        embeddings.resize(batch * 4096);
        headings = {0.5f, -0.25f};
        pad_mask.assign(batch * frames, 1.f);
        for (std::size_t i = 0; i < motion.size(); ++i) {
            motion[i] = 0.25f * static_cast<float>(i) - 0.5f;
            observed[i] = 100.f + static_cast<float>(i);
            observed_mask[i] = (i % 3 == 0) ? 1.f : 0.f;
        }
        for (std::size_t i = 0; i < embeddings.size(); ++i)
            embeddings[i] = 0.001f * static_cast<float>(i % 97) - 0.05f;
        // Second sample is shorter: frames 0,1 valid, frame 2 padded.
        pad_mask[1 * frames + 2] = 0.f;
    }
};

float blend(const fixture &f, std::size_t index, float mask_value) {
    return f.motion[index] * (1.f - mask_value) + f.observed[index] * mask_value;
}

void check_branch(const kimodo::detail::cfg_batch &batch, const fixture &f,
                  std::size_t branch, bool has_mask, bool has_text) {
    const std::size_t d = fixture::dim, t_count = fixture::frames;
    const std::size_t b = 0;
    const std::size_t row = branch * fixture::batch + b;
    for (std::size_t t = 0; t < t_count; ++t) {
        for (std::size_t k = 0; k < d; ++k) {
            const std::size_t source = (b * t_count + t) * d + k;
            const std::size_t destination = (row * t_count + t) * 2 * d + k;
            const float mask_value = has_mask ? f.observed_mask[source] : 0.f;
            const float expected_motion = blend(f, source, mask_value);
            assert(std::abs(batch.motion_and_mask[destination] - expected_motion) < 1e-6f);
            assert(batch.motion_and_mask[destination + d] == mask_value);
        }
    }
    for (std::size_t k = 0; k < 4096; ++k) {
        const float expected = has_text ? f.embeddings[b * 4096 + k] : 0.f;
        assert(batch.text[row * 4096 + k] == expected);
    }
}

void test_separated_batch() {
    const fixture f;
    auto batch = kimodo::detail::build_cfg_batch(
        cfg_type::separated, f.motion, f.embeddings, f.observed, f.observed_mask,
        f.headings, f.pad_mask, fixture::batch, fixture::frames, fixture::dim);
    assert(batch);
    assert(batch->multiplier == 3 && batch->batch == fixture::batch &&
           batch->frames == fixture::frames && batch->dim == fixture::dim);
    const std::size_t rows = 3 * fixture::batch;
    assert(batch->motion_and_mask.size() == rows * fixture::frames * 2 * fixture::dim);
    assert(batch->text.size() == rows * 4096);
    assert(batch->headings.size() == rows);
    assert(batch->pad_mask.size() == rows * fixture::frames);
    // Branch order is exactly [text, constraint, unconditional].
    check_branch(*batch, f, 0, false, true);
    check_branch(*batch, f, 1, true, false);
    check_branch(*batch, f, 2, false, false);
    for (std::size_t b = 0; b < fixture::batch; ++b) {
        for (std::size_t branch = 0; branch < 3; ++branch) {
            const std::size_t row = branch * fixture::batch + b;
            assert(batch->headings[row] == f.headings[b]);
            for (std::size_t t = 0; t < fixture::frames; ++t)
                assert(batch->pad_mask[row * fixture::frames + t] ==
                       f.pad_mask[b * fixture::frames + t]);
        }
    }
}

void test_regular_batch() {
    const fixture f;
    auto batch = kimodo::detail::build_cfg_batch(
        cfg_type::regular, f.motion, f.embeddings, f.observed, f.observed_mask,
        f.headings, f.pad_mask, fixture::batch, fixture::frames, fixture::dim);
    assert(batch && batch->multiplier == 2);
    // Branch 0 is text+constraint (real mask and text), branch 1 unconditional.
    check_branch(*batch, f, 0, true, true);
    check_branch(*batch, f, 1, false, false);
}

void test_nocfg_batch() {
    const fixture f;
    auto batch = kimodo::detail::build_cfg_batch(
        cfg_type::nocfg, f.motion, f.embeddings, f.observed, f.observed_mask,
        f.headings, f.pad_mask, fixture::batch, fixture::frames, fixture::dim);
    assert(batch && batch->multiplier == 1);
    check_branch(*batch, f, 0, true, true);
}

void test_reduction() {
    constexpr std::size_t batch = 1, frames = 2, dim = 2;
    const std::size_t values = batch * frames * dim;
    // Separated: predictions text=1, constraint=2, uncond=3.
    std::vector<float> separated(3 * values);
    for (std::size_t i = 0; i < values; ++i) {
        separated[i] = 1.f;
        separated[values + i] = 2.f;
        separated[2 * values + i] = 3.f;
    }
    auto reduced = kimodo::detail::reduce_cfg(cfg_type::separated, separated, 2.f, 0.5f,
                                              batch, frames, dim);
    assert(reduced);
    for (std::size_t i = 0; i < values; ++i) {
        // 3 + 2*(1-3) + 0.5*(2-3) = -1.5
        assert(std::abs((*reduced)[i] - (-1.5f)) < 1e-6f);
    }
    // Regular: predictions cond=1, uncond=3, weight 2 -> 3 + 2*(1-3) = -1.
    std::vector<float> regular(2 * values);
    for (std::size_t i = 0; i < values; ++i) { regular[i] = 1.f; regular[values + i] = 3.f; }
    auto regular_reduced = kimodo::detail::reduce_cfg(cfg_type::regular, regular, 2.f, 2.f,
                                                      batch, frames, dim);
    assert(regular_reduced);
    for (std::size_t i = 0; i < values; ++i)
        assert(std::abs((*regular_reduced)[i] - (-1.f)) < 1e-6f);
    // nocfg: identity.
    std::vector<float> single(values);
    for (std::size_t i = 0; i < values; ++i) single[i] = 0.125f * static_cast<float>(i);
    auto identity = kimodo::detail::reduce_cfg(cfg_type::nocfg, single, 2.f, 2.f, batch, frames, dim);
    assert(identity && *identity == single);
    // Legacy separated_cfg helper agrees with the reduction.
    float text[]{3.f, 5.f}, constraint[]{2.f, 9.f}, uncond[]{1.f, 1.f}, legacy[2]{};
    assert(kimodo::detail::separated_cfg(text, constraint, uncond, 2.f, .5f, legacy, 2));
    assert(legacy[0] == 5.5f && legacy[1] == 13.f);
    // Regular helper.
    float cond[]{1.f, 5.f}, uncond2[]{3.f, 1.f}, regular_out[2]{};
    assert(kimodo::detail::regular_cfg(cond, uncond2, 2.f, regular_out, 2));
    assert(regular_out[0] == -1.f && regular_out[1] == 9.f);
    // Non-finite predictions are rejected.
    separated[0] = std::numeric_limits<float>::quiet_NaN();
    assert(!kimodo::detail::reduce_cfg(cfg_type::separated, separated, 2.f, 2.f, batch, frames, dim));
}

void test_errors() {
    const fixture f;
    // Wrong motion size.
    std::vector<float> truncated(f.motion.begin(), f.motion.end() - 1);
    assert(!kimodo::detail::build_cfg_batch(cfg_type::separated, truncated, f.embeddings,
                                            f.observed, f.observed_mask, f.headings, f.pad_mask,
                                            fixture::batch, fixture::frames, fixture::dim));
    // Wrong observed size.
    std::vector<float> bad_observed(f.observed.begin(), f.observed.end() - 1);
    assert(!kimodo::detail::build_cfg_batch(cfg_type::separated, f.motion, f.embeddings,
                                            bad_observed, f.observed_mask, f.headings, f.pad_mask,
                                            fixture::batch, fixture::frames, fixture::dim));
    // Non-contiguous pad mask.
    std::vector<float> bad_pad = f.pad_mask;
    bad_pad[0] = 0.f;
    assert(!kimodo::detail::build_cfg_batch(cfg_type::separated, f.motion, f.embeddings,
                                            f.observed, f.observed_mask, f.headings, bad_pad,
                                            fixture::batch, fixture::frames, fixture::dim));
    // Prediction shape mismatch.
    std::vector<float> short_prediction(3);
    assert(!kimodo::detail::reduce_cfg(cfg_type::separated, short_prediction, 2.f, 2.f,
                                       fixture::batch, fixture::frames, fixture::dim));
}
} // namespace

int main() {
    test_types();
    test_separated_batch();
    test_regular_batch();
    test_nocfg_batch();
    test_reduction();
    test_errors();
    std::printf("cfg tests passed\n");
    return 0;
}
