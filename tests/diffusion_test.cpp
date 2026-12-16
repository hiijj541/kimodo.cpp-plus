#include "diffusion.hpp"
#include <cassert>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

int main() {
    using namespace kimodo::detail;
    auto schedule = make_cosine_schedule(1000, 100);
    assert(schedule && schedule->use_timesteps.front() == 0 && schedule->use_timesteps.back() == 999);
    // L-020: alpha == 1 must be rejected instead of dividing by zero, the
    // previous-alpha vector must match, and non-finite outputs must fail.
    {
        float x0{0.4f}, pred0{0.1f}, out0{0.f};
        auto invalid_alpha = *schedule;
        invalid_alpha.alpha_cumprod = {1.f};
        invalid_alpha.alpha_cumprod_prev = {1.f};
        assert(!ddim_step(invalid_alpha, 0, &x0, &pred0, &out0, 1));
        auto short_previous = *schedule;
        short_previous.alpha_cumprod = {0.5f};
        short_previous.alpha_cumprod_prev.clear();
        assert(!ddim_step(short_previous, 0, &x0, &pred0, &out0, 1));
        auto overflow_input = *schedule;
        overflow_input.alpha_cumprod = {0.5f};
        overflow_input.alpha_cumprod_prev = {0.5f};
        const float maximum = std::numeric_limits<float>::max();
        x0 = maximum;
        pred0 = -maximum;
        assert(!ddim_step(overflow_input, 0, &x0, &pred0, &out0, 1));
    }
    // L-021: a sample with zero valid frames is accepted by the pad-mask validator.
    {
        const float empty_mask[4] = {0.f, 0.f, 0.f, 0.f};
        std::vector<std::size_t> lengths;
        assert(validate_pad_mask(empty_mask, 1, 4, &lengths));
        assert(lengths.size() == 1 && lengths[0] == 0);
    }
    // L-022: an observed-mask without an observed tensor is treated as an all-zero
    // mask, matching upstream's both-zero behavior.
    {
        const std::vector<float> motion_values(2, 1.f);
        const std::vector<float> embedding_values(4096, 0.f);
        const std::vector<float> mask_only(2, 1.f);
        const std::vector<float> headings(1, 0.f);
        auto built = build_cfg_batch(cfg_type::nocfg, motion_values, embedding_values, {},
                                     mask_only, headings, {}, 1, 1, 2);
        assert(built);
        assert(built->motion_and_mask[0] == 1.f && built->motion_and_mask[1] == 1.f);
        assert(built->motion_and_mask[2] == 0.f && built->motion_and_mask[3] == 0.f);
    }
    // L-023: nocfg reduction is the identity, including non-finite inputs.
    {
        std::vector<float> single_values(2, 0.5f);
        single_values[0] = std::numeric_limits<float>::quiet_NaN();
        auto identity = reduce_cfg(cfg_type::nocfg, single_values, 2.f, 2.f, 1, 1, 2);
        assert(identity && identity->size() == 2);
        assert(std::isnan((*identity)[0]) && (*identity)[1] == 0.5f);
    }
    // L-024: oversized dimensions are rejected before any allocation.
    {
        assert(!build_cfg_batch(cfg_type::separated, {}, {}, {}, {}, {}, {},
                                std::size_t{1} << 20, std::size_t{1} << 20, 2));
        assert(!build_attention_padding_bias({}, 20000, 20000, 0));
        assert(!build_attention_padding_key_bias({}, 20000, 20000, 0));
    }
    float text[]{3.f, 5.f}, constraint[]{2.f, 9.f}, uncond[]{1.f, 1.f}, result[2]{};
    assert(separated_cfg(text, constraint, uncond, 2.f, .5f, result, 2));
    assert(result[0] == 5.5f && result[1] == 13.f);
    float x[]{.4f}, pred[]{.1f}, next[1]{};
    assert(ddim_step(*schedule, 1, x, pred, next, 1));
    assert(std::isfinite(next[0]));
}
