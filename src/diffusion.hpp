#pragma once

#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <vector>

// The GGML-only helper targets compile diffusion.cpp/denoiser.cpp without the
// public include directory on their include path, so the shared enum header is
// referenced relative to this file instead of as <kimodo/cfg_type.h>.
#include "../include/kimodo/cfg_type.h"

namespace kimodo::detail {

// One definition only: <kimodo/cfg_type.h> owns kimodo::cfg_type and this
// alias keeps every existing kimodo::detail::cfg_type use working unchanged.
using cfg_type = kimodo::cfg_type;

const char *cfg_type_name(cfg_type type) noexcept;

// Parse one of "nocfg" / "regular" / "separated" (exact upstream strings).
std::expected<cfg_type, std::string> parse_cfg_type(std::string_view name);

// 1 (nocfg), 2 (regular) or 3 (separated): number of denoiser forward passes
// the upstream ClassifierFreeGuidedModel batches together.
std::size_t cfg_batch_multiplier(cfg_type type) noexcept;

struct diffusion_schedule {
    std::vector<std::uint32_t> use_timesteps;
    std::vector<float> alpha_cumprod;
    std::vector<float> alpha_cumprod_prev;
};

// Cosine beta schedule + space_timesteps subsampling, exact upstream semantics:
// the int64 arange * Python-float stride product is evaluated in FLOAT32 by
// PyTorch and rounded with torch.round (round-half-to-even).  A float64
// product with round-half-up differs for 230 of the step counts 1..500.
// base alpha_cumprod is torch.cumprod(1 - f32(betas)) from diffusion.py:38 and
// alpha_cumprod/alpha_cumprod_prev reproduce the Diffusion.calc_diffusion_vars
// chain over the SELECTED timesteps (diffusion.py:60-81), not a direct lookup
// of the base tensor.  Both cumulative products use the CPU PyTorch kernel
// semantics: betas/alphas are F32 elementwise values, the running product is
// kept in a double accumulator and each stored element is rounded to F32
// (aten AccumulateType: CPU float acc_type is double).
std::expected<diffusion_schedule, std::string> make_cosine_schedule(
    std::uint32_t base_steps, std::uint32_t sample_steps);

// Exact torch.round for a finite float32 value: round-to-nearest, ties-to-even.
float round_half_to_even(float value) noexcept;

// In-place DDIM eta=0 update for a contiguous [B,T,D] F32 tensor.
std::expected<void, std::string> ddim_step(
    const diffusion_schedule &schedule, std::uint32_t index,
    const float *x_t, const float *pred_xstart, float *output,
    std::size_t values);

// Exact separated CFG chunk order from upstream: text, constraint, uncond.
std::expected<void, std::string> separated_cfg(
    const float *text, const float *constraint, const float *uncond,
    float text_weight, float constraint_weight, float *output,
    std::size_t values);

// Exact regular CFG reduction from upstream: uncond + w * (cond - uncond).
std::expected<void, std::string> regular_cfg(
    const float *cond, const float *uncond, float weight, float *output,
    std::size_t values);

// Exact upstream CFG batch construction (kimodo/model/cfg.py forward).
//
// Inputs are the single-pass tensors: motion [B,T,D], embeddings [B,4096],
// observed [B,T,D] (empty means zeros), observed_mask [B,T,D] (empty means
// zeros; when observed is empty the mask is also treated as zero, matching
// upstream's both-zero behavior), headings [B] and the per-frame x_pad_mask
// [B,T] (empty means all valid).  The denoiser input is the upstream concat-mode tensor
// cat([x*(1-motion_mask)+observed*motion_mask, motion_mask], -1), so the
// stored motion_and_mask is row-major [Branches*B, T, 2D].
//
// Branch order per cfg_type (cfg.py:59-129):
//   nocfg      [conditional]                        (single pass)
//   regular    [text+constraint, unconditional]
//   separated  [text, constraint, unconditional]
// Text branches carry the embedding; only the constraint branch carries the
// observed-feature mask.  Every branch receives the observed tensor and the
// x_pad_mask (upstream concatenates the same tensors into all branches).
struct cfg_batch {
    cfg_type type = cfg_type::separated;
    std::size_t multiplier = 1;
    std::size_t batch = 0;
    std::size_t frames = 0;
    std::size_t dim = 0;
    std::vector<float> motion_and_mask;  // [multiplier*batch, frames, 2*dim]
    std::vector<float> text;             // [multiplier*batch, 4096]
    std::vector<float> headings;         // [multiplier*batch]
    std::vector<float> pad_mask;         // [multiplier*batch, frames]
};

std::expected<cfg_batch, std::string> build_cfg_batch(
    cfg_type type, std::span<const float> motion,
    std::span<const float> embeddings, std::span<const float> observed,
    std::span<const float> observed_mask, std::span<const float> headings,
    std::span<const float> pad_mask, std::size_t batch, std::size_t frames,
    std::size_t dim);

// Exact CFG reduction: input prediction [multiplier*batch, frames, dim],
// output [batch, frames, dim].  regular/separated use the upstream formulas.
std::expected<std::vector<float>, std::string> reduce_cfg(
    cfg_type type, std::span<const float> prediction, float text_weight,
    float constraint_weight, std::size_t batch, std::size_t frames,
    std::size_t dim);

// Validate an x_pad_mask [batch, frames]: finite, values interpreted as valid
// when > 0.5, and each sample's valid frames must be a contiguous prefix
// (upstream length_to_mask semantics).  A sample with zero valid frames is
// accepted and reported with length 0, matching upstream length_to_mask.  When
// lengths is not null it receives the per-sample valid frame counts.
std::expected<void, std::string> validate_pad_mask(
    std::span<const float> pad_mask, std::size_t batch, std::size_t frames,
    std::vector<std::size_t> *lengths = nullptr);

// True when the mask is absent (empty span => all frames valid, the documented
// "no padding" convention), has exactly batch*frames entries and every frame is
// valid.  A supplied mask with batch==0 or frames==0 is invalid (false).
bool pad_mask_all_valid(std::span<const float> pad_mask, std::size_t batch,
                        std::size_t frames) noexcept;

// Additive attention bias for ggml_soft_max_ext, row-major [batch, seq, seq]
// with index (b*seq + query)*seq + key.  Allowed keys are 0.0f, padded motion
// keys are -INFINITY, matching torch's src_key_padding_mask (=~mask) with the
// always-valid text/time/heading prefix.  seq = prefix_tokens + frames.
//
// Validates its input so an out-of-range call can never read past the mask:
// batch==0, frames==0 or pad_mask.size()!=batch*frames is rejected with
// "invalid attention padding mask dimensions".  Non-finite values and the
// contiguous-prefix rule are checked separately by validate_pad_mask.
std::expected<std::vector<float>, std::string> build_attention_padding_bias(
    std::span<const float> pad_mask, std::size_t batch, std::size_t frames,
    std::size_t prefix_tokens);

// Per-key form of the same bias: row-major [batch, seq] with seq =
// prefix_tokens + frames.  Prefix tokens are always valid (0.0) and motion keys
// are 0.0 (valid) or -inf (padded).  The denoiser broadcasts this tiny buffer to
// the [keys, queries, 1, batch] shape inside the ggml graph (ggml_repeat).  This
// keeps the old batch*seq*seq host allocation and its per-layer upload out of
// the DDIM loop; with B=8, T=2000 the old buffer was ~135 MB per call.
//
// Validation is identical to build_attention_padding_bias (the full matrix form
// remains the reference for the parity probes).
std::expected<std::vector<float>, std::string> build_attention_padding_key_bias(
    std::span<const float> pad_mask, std::size_t batch, std::size_t frames,
    std::size_t prefix_tokens);

} // namespace kimodo::detail
