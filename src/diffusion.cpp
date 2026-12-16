#include "diffusion.hpp"

#include <cmath>
#include <cstring>
#include <limits>

namespace kimodo::detail {
namespace {
constexpr float negative_infinity = -std::numeric_limits<float>::infinity();

bool finite_span(std::span<const float> values) noexcept {
    for (float value : values)
        if (!std::isfinite(value)) return false;
    return true;
}

constexpr std::size_t maximum_diffusion_allocation_elements = std::size_t{1} << 28;

std::expected<std::size_t, std::string> checked_allocation_count(
    const char *label, std::initializer_list<std::size_t> factors) {
    std::size_t product = 1;
    for (const std::size_t factor : factors) {
        if (factor != 0 && product > maximum_diffusion_allocation_elements / factor)
            return std::unexpected(std::string(label) + " exceed the supported allocation limit");
        product *= factor;
    }
    return product;
}

// Every branch of the upstream CFG batch sees the same observed tensor; only
// the mask differs.  `masked` selects the real feature mask (constraint
// branch) versus zeros (text / unconditional branches).
bool branch_has_mask(cfg_type type, std::size_t branch) noexcept {
    switch (type) {
        case cfg_type::nocfg: return true;
        case cfg_type::regular: return branch == 0;
        case cfg_type::separated: return branch == 1;
    }
    return false;
}

bool branch_has_text(cfg_type type, std::size_t branch) noexcept {
    switch (type) {
        case cfg_type::nocfg: return true;
        case cfg_type::regular: return branch == 0;
        case cfg_type::separated: return branch == 0;
    }
    return false;
}
} // namespace

const char *cfg_type_name(cfg_type type) noexcept {
    switch (type) {
        case cfg_type::nocfg: return "nocfg";
        case cfg_type::regular: return "regular";
        case cfg_type::separated: return "separated";
    }
    return "separated";
}

std::expected<cfg_type, std::string> parse_cfg_type(std::string_view name) {
    if (name == "nocfg") return cfg_type::nocfg;
    if (name == "regular") return cfg_type::regular;
    if (name == "separated") return cfg_type::separated;
    return std::unexpected("invalid cfg type \"" + std::string(name) +
                           "\" (expected nocfg, regular or separated)");
}

std::size_t cfg_batch_multiplier(cfg_type type) noexcept {
    switch (type) {
        case cfg_type::nocfg: return 1;
        case cfg_type::regular: return 2;
        case cfg_type::separated: return 3;
    }
    return 3;
}

float round_half_to_even(float value) noexcept {
    if (!std::isfinite(value)) return value;
    const double widened = static_cast<double>(value);
    const double floored = std::floor(widened);
    const double fraction = widened - floored;
    double result = floored;
    if (fraction > 0.5 || (fraction == 0.5 && std::fmod(floored, 2.0) != 0.0))
        result += 1.0;
    return static_cast<float>(result);
}

std::expected<diffusion_schedule, std::string> make_cosine_schedule(
    std::uint32_t base_steps, std::uint32_t sample_steps) {
    if (base_steps < 2 || base_steps > 100000 || sample_steps < 1 || sample_steps > base_steps)
        return std::unexpected("invalid diffusion schedule step count");
    std::vector<float> base_alpha(base_steps);
    auto alpha_bar = [](double t) { return std::pow(std::cos((t + .008) / 1.008 * std::acos(-1.) / 2.), 2.); };
    // kimodo/model/diffusion.py:12-26 get_beta_schedule(): the Python doubles
    // are reduced with min(..., 0.999) and torch.tensor(..., dtype=float)
    // casts them to F32; diffusion.py:38 then takes torch.cumprod(1 - betas)
    // over that F32 tensor.
    //
    // Upstream PyTorch CPU does NOT accumulate that cumprod in F32: the CPU
    // cumprod kernel keeps the running product in a double accumulator and
    // rounds every stored element to float
    //   (aten/src/ATen/native/cpu/ReduceOpsKernel.cpp cumprod_cpu_kernel with
    //    auto cum_number = (at::acc_type<scalar_t, false>)init_val, and
    //    aten/AccumulateType.h CPU_ACC_TYPE(float, double)).
    // Reproduce the cast beta, the F32 (1 - beta) and the double accumulation
    // with a per-element F32 store, which is bit-identical to the torch CPU
    // reference (verified against torch 2.2.0: every element equal).
    double cumulative = 1.;
    for (std::uint32_t i = 0; i < base_steps; ++i) {
        const float beta = static_cast<float>(std::min(1. - alpha_bar(static_cast<double>(i + 1) / base_steps) /
                                                           alpha_bar(static_cast<double>(i) / base_steps), .999));
        const float alpha = 1.f - beta;
        cumulative *= static_cast<double>(alpha);
        base_alpha[i] = static_cast<float>(cumulative);
    }
    diffusion_schedule result;
    result.use_timesteps.reserve(sample_steps);
    result.alpha_cumprod.reserve(sample_steps);
    result.alpha_cumprod_prev.reserve(sample_steps);
    // kimodo/model/diffusion.py:54-56:
    //   frac_stride = (num_base_steps - 1) / max(1, steps - 1)
    //   use_timesteps = clamp(torch.round(arange(num_base_steps) * frac_stride), max=N-1)
    // PyTorch promotes the Python float scalar to float32 for an integer
    // arange, so the product is a float32 multiply and torch.round is
    // round-half-to-even.  Reproduce both exactly.
    const double stride = static_cast<double>(base_steps - 1) /
                          static_cast<double>(std::max<std::uint32_t>(1, sample_steps - 1));
    const float stride_f32 = static_cast<float>(stride);
    result.alpha_cumprod.assign(sample_steps, 0.f);
    result.alpha_cumprod_prev.assign(sample_steps, 0.f);
    for (std::uint32_t i = 0; i < sample_steps; ++i) {
        const float product = static_cast<float>(i) * stride_f32;
        const auto rounded = static_cast<std::uint32_t>(round_half_to_even(product));
        result.use_timesteps.push_back(std::min<std::uint32_t>(rounded, base_steps - 1));
    }
    // DDIMSampler.__call__ -> Diffusion.calc_diffusion_vars (diffusion.py:60-81)
    // does NOT index the base alphas-cumprod directly: it rebuilds betas from
    // consecutive SELECTED alpha-bars, derives alphas = 1 - betas, takes a
    // fresh torch.cumprod and clamps at 1e-9.  Algebraically this equals
    // base_alpha[use_timesteps], but upstream evaluates it as its own chain, so
    // reproduce its rounding: beta/alpha are F32 elementwise ops, while the
    // cumprod is the same CPU double-accumulator-with-F32-store as above.
    // alpha_cumprod_prev is the clamped cascade shifted by one
    // (diffusion.py:74-75).  This matches the torch CPU reference bit-for-bit.
    double cumulative_alpha = 1.;
    float last_alpha = 1.f;
    for (std::uint32_t i = 0; i < sample_steps; ++i) {
        const float selected = base_alpha[result.use_timesteps[i]];
        const float beta = 1.f - selected / last_alpha;
        const float alpha = 1.f - beta;
        cumulative_alpha *= static_cast<double>(alpha);
        const float clamped = std::max(static_cast<float>(cumulative_alpha), 1.e-9f);
        result.alpha_cumprod[i] = clamped;
        result.alpha_cumprod_prev[i] = i == 0 ? 1.f : result.alpha_cumprod[i - 1];
        last_alpha = selected;
    }
    return result;
}

std::expected<void, std::string> ddim_step(const diffusion_schedule &s, std::uint32_t index,
    const float *x_t, const float *pred, float *out, std::size_t values) {
    if (!x_t || !pred || !out || index >= s.alpha_cumprod.size() ||
        s.alpha_cumprod_prev.size() != s.alpha_cumprod.size())
        return std::unexpected("invalid DDIM input");
    const float alpha = s.alpha_cumprod[index], previous = s.alpha_cumprod_prev[index];
    if (!(alpha > 0.f && alpha < 1.f && previous > 0.f && previous <= 1.f))
        return std::unexpected("invalid DDIM alpha");
    // Upstream buffers (kimodo/model/diffusion.py:77-81):
    //   sqrt_recip_alphas_cumprod   = rsqrt(alphas_cumprod)
    //   sqrt_recipm1_alphas_cumprod = rsqrt(alphas_cumprod / (1 - alphas_cumprod))
    // Evaluate the same reciprocals instead of the algebraically equal but
    // 1-2 ulp different sqrt((1-alpha)/alpha).
    const float reciprocal = 1.f / std::sqrt(alpha);
    const float reciprocal_m1 = 1.f / std::sqrt(alpha / (1.f - alpha));
    for (std::size_t i = 0; i < values; ++i) {
        if (!std::isfinite(x_t[i]) || !std::isfinite(pred[i])) return std::unexpected("non-finite DDIM input");
        const float epsilon = (reciprocal * x_t[i] - pred[i]) / reciprocal_m1;
        const float updated = pred[i] * std::sqrt(previous) + std::sqrt(1.f - previous) * epsilon;
        if (!std::isfinite(updated)) return std::unexpected("non-finite DDIM output");
        out[i] = updated;
    }
    return {};
}

std::expected<void, std::string> separated_cfg(const float *text, const float *constraint, const float *uncond,
    float text_weight, float constraint_weight, float *out, std::size_t values) {
    if (!text || !constraint || !uncond || !out || !std::isfinite(text_weight) || !std::isfinite(constraint_weight))
        return std::unexpected("invalid separated CFG input");
    for (std::size_t i = 0; i < values; ++i) {
        if (!std::isfinite(text[i]) || !std::isfinite(constraint[i]) || !std::isfinite(uncond[i]))
            return std::unexpected("non-finite separated CFG input");
        out[i] = uncond[i] + text_weight * (text[i] - uncond[i]) + constraint_weight * (constraint[i] - uncond[i]);
    }
    return {};
}

std::expected<void, std::string> regular_cfg(const float *cond, const float *uncond, float weight,
    float *out, std::size_t values) {
    if (!cond || !uncond || !out || !std::isfinite(weight))
        return std::unexpected("invalid regular CFG input");
    for (std::size_t i = 0; i < values; ++i) {
        if (!std::isfinite(cond[i]) || !std::isfinite(uncond[i]))
            return std::unexpected("non-finite regular CFG input");
        out[i] = uncond[i] + weight * (cond[i] - uncond[i]);
    }
    return {};
}

std::expected<cfg_batch, std::string> build_cfg_batch(
    cfg_type type, std::span<const float> motion,
    std::span<const float> embeddings, std::span<const float> observed,
    std::span<const float> observed_mask, std::span<const float> headings,
    std::span<const float> pad_mask, std::size_t batch, std::size_t frames,
    std::size_t dim) {
    if (batch == 0 || frames == 0 || dim == 0)
        return std::unexpected("invalid CFG batch dimensions");
    const auto motion_count = checked_allocation_count("invalid CFG motion dimensions", {batch, frames, dim});
    if (!motion_count) return std::unexpected(motion_count.error());
    if (motion.size() != *motion_count)
        return std::unexpected("invalid CFG motion dimensions");
    const auto embedding_count = checked_allocation_count("invalid CFG embedding dimensions", {batch, 4096});
    if (!embedding_count) return std::unexpected(embedding_count.error());
    if (!embeddings.empty() && embeddings.size() != *embedding_count)
        return std::unexpected("invalid CFG embedding dimensions");
    if (!observed.empty() && observed.size() != *motion_count)
        return std::unexpected("invalid CFG observed dimensions");
    if (!observed_mask.empty() && observed_mask.size() != *motion_count)
        return std::unexpected("invalid CFG observed mask dimensions");
    if (!headings.empty() && headings.size() != batch)
        return std::unexpected("invalid CFG heading dimensions");
    if (!pad_mask.empty()) {
        if (auto valid = validate_pad_mask(pad_mask, batch, frames); !valid)
            return std::unexpected(valid.error());
    }
    const std::size_t branch_count = cfg_batch_multiplier(type);
    const auto row_count = checked_allocation_count("invalid CFG batch dimensions", {branch_count, batch});
    if (!row_count) return std::unexpected(row_count.error());
    const auto motion_mask_count =
        checked_allocation_count("invalid CFG batch dimensions", {*row_count, frames, 2, dim});
    if (!motion_mask_count) return std::unexpected(motion_mask_count.error());
    const auto text_count =
        checked_allocation_count("invalid CFG batch dimensions", {*row_count, 4096});
    if (!text_count) return std::unexpected(text_count.error());
    const auto pad_mask_count =
        checked_allocation_count("invalid CFG batch dimensions", {*row_count, frames});
    if (!pad_mask_count) return std::unexpected(pad_mask_count.error());
    cfg_batch result;
    result.type = type;
    result.multiplier = branch_count;
    result.batch = batch;
    result.frames = frames;
    result.dim = dim;
    const std::size_t rows = *row_count;
    result.motion_and_mask.assign(*motion_mask_count, 0.f);
    result.text.assign(*text_count, 0.f);
    result.headings.assign(rows, 0.f);
    result.pad_mask.assign(*pad_mask_count, 1.f);
    for (std::size_t branch = 0; branch < branch_count; ++branch) {
        const bool with_mask = branch_has_mask(type, branch);
        const bool with_text = branch_has_text(type, branch);
        for (std::size_t b = 0; b < batch; ++b) {
            const std::size_t row = branch * batch + b;
            if (!headings.empty()) result.headings[row] = headings[b];
            if (!pad_mask.empty())
                std::memcpy(result.pad_mask.data() + row * frames,
                            pad_mask.data() + b * frames, frames * sizeof(float));
            if (with_text && !embeddings.empty())
                std::memcpy(result.text.data() + row * 4096,
                            embeddings.data() + b * 4096, 4096 * sizeof(float));
            for (std::size_t t = 0; t < frames; ++t) {
                const std::size_t source = (b * frames + t) * dim;
                const std::size_t destination = (row * frames + t) * 2 * dim;
                for (std::size_t d = 0; d < dim; ++d) {
                    const bool has_observed = !observed.empty();
                    const float mask_value =
                        with_mask && has_observed && !observed_mask.empty() ? observed_mask[source + d] : 0.f;
                    const float observed_value =
                        has_observed ? observed[source + d] : 0.f;
                    // Exact upstream concat-mode blend; the observed tensor is
                    // passed to every branch even where the mask is zero.
                    result.motion_and_mask[destination + d] =
                        motion[source + d] * (1.f - mask_value) + observed_value * mask_value;
                    result.motion_and_mask[destination + dim + d] = mask_value;
                }
            }
        }
    }
    return result;
}

std::expected<std::vector<float>, std::string> reduce_cfg(
    cfg_type type, std::span<const float> prediction, float text_weight,
    float constraint_weight, std::size_t batch, std::size_t frames,
    std::size_t dim) {
    if (batch == 0 || frames == 0 || dim == 0)
        return std::unexpected("invalid CFG reduction dimensions");
    const std::size_t branch_count = cfg_batch_multiplier(type);
    const auto value_count = checked_allocation_count("invalid CFG prediction dimensions", {batch, frames, dim});
    if (!value_count) return std::unexpected(value_count.error());
    const auto prediction_count =
        checked_allocation_count("invalid CFG prediction dimensions", {branch_count, *value_count});
    if (!prediction_count) return std::unexpected(prediction_count.error());
    const std::size_t values = *value_count;
    if (prediction.size() != *prediction_count)
        return std::unexpected("invalid CFG prediction dimensions");
    std::vector<float> result(values);
    if (type == cfg_type::nocfg) {
        std::memcpy(result.data(), prediction.data(), values * sizeof(float));
        return result;
    }
    if (!finite_span(prediction))
        return std::unexpected("non-finite CFG prediction");
    if (!std::isfinite(text_weight) || !std::isfinite(constraint_weight))
        return std::unexpected("invalid CFG guidance weights");
    if (type == cfg_type::regular) {
        const float *cond = prediction.data();
        const float *uncond = prediction.data() + values;
        std::vector<float> reduced(values);
        if (auto ok = regular_cfg(cond, uncond, text_weight, reduced.data(), values); !ok)
            return std::unexpected(ok.error());
        return reduced;
    }
    const float *text = prediction.data();
    const float *constraint = prediction.data() + values;
    const float *uncond = prediction.data() + 2 * values;
    if (auto ok = separated_cfg(text, constraint, uncond, text_weight, constraint_weight,
                                result.data(), values); !ok)
        return std::unexpected(ok.error());
    return result;
}

std::expected<void, std::string> validate_pad_mask(
    std::span<const float> pad_mask, std::size_t batch, std::size_t frames,
    std::vector<std::size_t> *lengths) {
    if (batch == 0 || frames == 0)
        return std::unexpected("invalid attention padding mask dimensions");
    const auto mask_count = checked_allocation_count("invalid attention padding mask dimensions", {batch, frames});
    if (!mask_count || pad_mask.size() != *mask_count)
        return std::unexpected(mask_count ? "invalid attention padding mask dimensions" : mask_count.error());
    if (lengths) lengths->assign(batch, 0);
    for (std::size_t b = 0; b < batch; ++b) {
        bool ended = false;
        std::size_t length = 0;
        for (std::size_t t = 0; t < frames; ++t) {
            const float value = pad_mask[b * frames + t];
            if (!std::isfinite(value))
                return std::unexpected("attention padding mask contains a non-finite value");
            const bool valid = value > 0.5f;
            if (valid && ended)
                return std::unexpected("attention padding mask must be a contiguous prefix "
                                       "(sample " + std::to_string(b) + ")");
            if (valid) ++length;
            else ended = true;
        }
        if (lengths) (*lengths)[b] = length;
    }
    return {};
}

bool pad_mask_all_valid(std::span<const float> pad_mask, std::size_t batch,
                        std::size_t frames) noexcept {
    // An absent mask means all frames are valid; any supplied mask must have
    // the exact [batch, frames] extent (a zero batch/frames extent can never
    // describe a non-empty mask).
    if (pad_mask.empty()) return true;
    if (batch == 0 || frames == 0) return false;
    if (batch > std::numeric_limits<std::size_t>::max() / frames) return false;
    if (pad_mask.size() != batch * frames) return false;
    for (float value : pad_mask)
        if (!(value > 0.5f)) return false;
    return true;
}

std::expected<std::vector<float>, std::string> build_attention_padding_bias(
    std::span<const float> pad_mask, std::size_t batch, std::size_t frames,
    std::size_t prefix_tokens) {
    // Reject every shape that would make the [batch, frames] indexing below
    // read outside the caller's mask instead of trusting the caller.
    if (batch == 0 || frames == 0)
        return std::unexpected("invalid attention padding mask dimensions");
    const auto mask_count = checked_allocation_count("invalid attention padding mask dimensions", {batch, frames});
    if (!mask_count || pad_mask.size() != *mask_count)
        return std::unexpected(mask_count ? "invalid attention padding mask dimensions" : mask_count.error());
    if (prefix_tokens > std::numeric_limits<std::size_t>::max() - frames)
        return std::unexpected("invalid attention padding mask dimensions");
    const std::size_t sequence = prefix_tokens + frames;
    const auto bias_count = checked_allocation_count(
        "invalid attention padding mask dimensions", {batch, sequence, sequence});
    if (!bias_count) return std::unexpected(bias_count.error());
    std::vector<float> bias(*bias_count, 0.f);
    for (std::size_t b = 0; b < batch; ++b) {
        for (std::size_t query = 0; query < sequence; ++query) {
            float *row = bias.data() + (b * sequence + query) * sequence;
            for (std::size_t key = prefix_tokens; key < sequence; ++key) {
                const float valid = pad_mask[b * frames + (key - prefix_tokens)];
                row[key] = valid > 0.5f ? 0.f : negative_infinity;
            }
        }
    }
    return bias;
}

std::expected<std::vector<float>, std::string> build_attention_padding_key_bias(
    std::span<const float> pad_mask, std::size_t batch, std::size_t frames,
    std::size_t prefix_tokens) {
    if (batch == 0 || frames == 0)
        return std::unexpected("invalid attention padding mask dimensions");
    const auto mask_count = checked_allocation_count("invalid attention padding mask dimensions", {batch, frames});
    if (!mask_count || pad_mask.size() != *mask_count)
        return std::unexpected(mask_count ? "invalid attention padding mask dimensions" : mask_count.error());
    if (prefix_tokens > std::numeric_limits<std::size_t>::max() - frames)
        return std::unexpected("invalid attention padding mask dimensions");
    const std::size_t sequence = prefix_tokens + frames;
    const auto bias_count = checked_allocation_count(
        "invalid attention padding mask dimensions", {batch, sequence});
    if (!bias_count) return std::unexpected(bias_count.error());
    std::vector<float> bias(*bias_count, 0.0F);
    for (std::size_t b = 0; b < batch; ++b) {
        float *row = bias.data() + b * sequence;
        for (std::size_t key = 0; key < frames; ++key) {
            const float valid = pad_mask[b * frames + key];
            row[prefix_tokens + key] = valid > 0.5f ? 0.0F : negative_infinity;
        }
    }
    return bias;
}

} // namespace kimodo::detail
