#pragma once

#include "diffusion.hpp"

#include <cstddef>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace kimodo::detail {
class ggml_motion_weights;
class progress_reporter;
struct diffusion_perturbation_plan;

// One sequence segment with an already-encoded text condition and caller-
// supplied initial noise. Continuation noise includes its transition prefix.
//
// observed/observed_mask optionally carry the segment user-constraint
// condition in RAW (unnormalized) feature space, [frames*motion_dim] row-major,
// shared by every sample (upstream create_conditions(..., to_normalize=false)).
// Empty spans mean "this segment has no user constraint".
struct sampled_sequence_segment {
    std::span<const float> embedding;
    std::span<const float> initial_noise;
    std::size_t frames;
    std::span<const float> observed = {};
    std::span<const float> observed_mask = {};
};

// Upstream multi-prompt transition blend weight: _multiprompt computes
//   alpha = torch.linspace(1, 0, num_transition_frames)
// and blends new_transition = previous_frames*alpha + (1-alpha)*predicted.
// So nb == 1 keeps the previous frames (alpha == 1); nb == 2 is [1, 0];
// nb == 5 is [1, 0.75, 0.5, 0.25, 0].  The pre-T8b C++ code used a
// special-cased 0.5/0.5 blend for nb == 1, which diverged from upstream.
[[nodiscard]] constexpr float sequence_transition_alpha(std::size_t frame,
                                                        std::size_t overlap) noexcept {
    return overlap <= 1 ? 1.f
                        : 1.f - static_cast<float>(frame) / static_cast<float>(overlap - 1);
}

struct sequence_transition {
    std::vector<float> observed;
    std::vector<float> observed_mask;
    float first_heading = 0.F;
    float origin_x = 0.F;
    float origin_z = 0.F;
};

// F32 TransformerEncoderBlock. Inputs/outputs are row-major [B,T,D], while
// the implementation creates GGML [D,T,B] views over the same byte order.
//
// The optional pad_mask is the upstream x_pad_mask [B,T] (empty means all
// frames valid).  Valid frames are a contiguous prefix per sample.  Padded
// motion keys are excluded from attention with the same additive -inf mask
// torch derives from src_key_padding_mask; the always-valid text/time/heading
// prefix is never masked.  When the mask is absent or all-valid the graph is
// identical to the original unmasked implementation (batch = 1 path stays
// bit-identical and the cached graph remains active).
std::expected<std::vector<float>, std::string> run_motion_transformer(
    const ggml_motion_weights &weights, std::string_view prefix,
    std::span<const float> motion, std::size_t motion_dim,
    std::span<const float> text_embedding, std::span<const float> timesteps,
    std::span<const float> headings, std::size_t batch, std::size_t frames,
    std::span<const float> pad_mask = {});

// Exact two-stage Kimodo denoiser for concatenated motion/mask inputs
// [B,T,2*motion_dim]. Returned clean prediction is [B,T,motion_dim].  The
// motion_mask argument is the x_pad_mask [B,T]: it drives both the attention
// padding mask and the per-sample lengths of global_root_to_local_root.
std::expected<std::vector<float>, std::string> run_two_stage_denoiser(
    const ggml_motion_weights &weights, std::span<const float> motion_and_mask,
    std::span<const float> text_embedding, std::span<const float> timesteps,
    std::span<const float> headings, std::span<const float> motion_mask,
    std::size_t batch, std::size_t frames);

// Exact upstream CFG batch construction + denoiser + reduction for one DDIM
// step (kimodo/model/cfg.py).  motion/observed/observed_mask are [B,T,D],
// embeddings [B,4096], timesteps/headings [B], pad_mask [B,T]; observed,
// observed_mask and pad_mask may be empty (zeros / all-valid).  The result is
// the guided clean prediction [B,T,D].  regular CFG uses text_weight as the
// single upstream guidance float.
std::expected<std::vector<float>, std::string> run_cfg_denoiser_conditioned(
    const ggml_motion_weights &weights, cfg_type mode,
    std::span<const float> motion, std::span<const float> embeddings,
    std::span<const float> observed, std::span<const float> observed_mask,
    std::span<const float> timesteps, std::span<const float> headings,
    std::span<const float> pad_mask, std::size_t batch, std::size_t frames,
    float text_weight, float constraint_weight);

// Unconstrained separated CFG wrapper. motion is [T,motion_dim], embedding is
// [4096], and the result is one clean prediction.
std::expected<std::vector<float>, std::string> run_separated_cfg_denoiser(
    const ggml_motion_weights &weights, std::span<const float> motion,
    std::span<const float> embedding, float timestep, float text_weight,
    float constraint_weight, std::size_t frames);

// Legacy single-sample separated-CFG conditioned wrapper (batch = 1).
std::expected<std::vector<float>, std::string> run_separated_cfg_denoiser_conditioned(
    const ggml_motion_weights &weights, std::span<const float> motion,
    std::span<const float> embedding, std::span<const float> observed,
    std::span<const float> observed_mask, float timestep, float heading,
    float text_weight, float constraint_weight, std::size_t frames);

// Deterministic eta=0 DDIM sampling from caller-supplied F32 initial noise.
std::expected<std::vector<float>, std::string> sample_motion_from_noise(
    const ggml_motion_weights &weights, std::span<const float> initial_noise,
    std::span<const float> embedding, std::size_t frames, unsigned steps,
    float text_weight, float constraint_weight, progress_reporter *progress = nullptr);

// Opt-in perturbation/snapshot overload.  `plan` may be null (disabled).  The
// plan is bound to this sampling loop's [1, frames, dim] shape; snapshot_label
// is appended to snapshot file names.
std::expected<std::vector<float>, std::string> sample_motion_from_noise(
    const ggml_motion_weights &weights, std::span<const float> initial_noise,
    std::span<const float> embedding, std::size_t frames, unsigned steps,
    float text_weight, float constraint_weight, progress_reporter *progress,
    const diffusion_perturbation_plan *perturbation_plan,
    std::string_view snapshot_label = {});

// Legacy single-sample conditioned sampler. observed and observed_mask are
// [T,motion_dim] normalized motion-representation values/masks.
std::expected<std::vector<float>, std::string> sample_motion_from_noise_conditioned(
    const ggml_motion_weights &weights, std::span<const float> initial_noise,
    std::span<const float> embedding, std::span<const float> observed,
    std::span<const float> observed_mask, float first_heading, std::size_t frames,
    unsigned steps, float text_weight, float constraint_weight,
    progress_reporter *progress = nullptr);

std::expected<std::vector<float>, std::string> sample_motion_from_noise_conditioned(
    const ggml_motion_weights &weights, std::span<const float> initial_noise,
    std::span<const float> embedding, std::span<const float> observed,
    std::span<const float> observed_mask, float first_heading, std::size_t frames,
    unsigned steps, float text_weight, float constraint_weight,
    progress_reporter *progress, const diffusion_perturbation_plan *perturbation_plan,
    std::string_view snapshot_label = {});

// Batched eta=0 DDIM sampler over per-sample lengths.  Inputs are row-major:
// initial_noise [B,T,D], embeddings [B,4096], observed/observed_mask [B,T,D]
// (empty = no conditioning), headings [B], pad_mask [B,T] (empty = all valid;
// per-sample valid frames must be a contiguous prefix).  Returns the normalized
// [B,T,D] final state.  The CFG mode follows upstream cfg.py exactly.  The
// optional progress reporter is invoked once per executed DDIM step, after the
// state update; when null no progress work is done.
std::expected<std::vector<float>, std::string> sample_motion_from_noise_conditioned_batch(
    const ggml_motion_weights &weights, std::span<const float> initial_noise,
    std::span<const float> embeddings, std::span<const float> observed,
    std::span<const float> observed_mask, std::span<const float> headings,
    std::span<const float> pad_mask, std::size_t batch, std::size_t frames,
    unsigned steps, cfg_type mode, float text_weight, float constraint_weight,
    progress_reporter *progress = nullptr);

// Opt-in perturbation/snapshot overload of the batched sampler.  `plan` may be
// null (disabled).  The plan is bound to this loop's [batch, frames, dim]
// shape; snapshot_label (optional) is appended to snapshot file names.
std::expected<std::vector<float>, std::string> sample_motion_from_noise_conditioned_batch(
    const ggml_motion_weights &weights, std::span<const float> initial_noise,
    std::span<const float> embeddings, std::span<const float> observed,
    std::span<const float> observed_mask, std::span<const float> headings,
    std::span<const float> pad_mask, std::size_t batch, std::size_t frames,
    unsigned steps, cfg_type mode, float text_weight, float constraint_weight,
    progress_reporter *progress, const diffusion_perturbation_plan *perturbation_plan,
    std::string_view snapshot_label = {});

// End-to-end upstream _multiprompt orchestration for one sample (batch = 1;
// callers that need num_samples > 1 run independent sequences and stack them).
// DDIM operates in normalized motion space; the returned joined representation
// is raw ([sum(segment.frames), motion_dim]) so its translated roots and
// blended tail preserve upstream semantics.  mode selects the CFG strategy
// (upstream cfg_weight/cfg_type are global for the whole generation) and
// first_heading_angle is the upstream first_heading_angle of the first segment
// (later segments derive it from the generated previous segment).
std::expected<std::vector<float>, std::string> sample_motion_sequence_from_noise(
    const ggml_motion_weights &weights, std::span<const sampled_sequence_segment> segments,
    unsigned transition_frames, unsigned steps, float text_weight, float constraint_weight,
    cfg_type mode = cfg_type::separated, float first_heading_angle = 0.f,
    progress_reporter *progress = nullptr);

// Opt-in perturbation/snapshot overload of the multi-prompt sequence sampler.
// The plan is applied to every segment's DDIM loop (each bound to that
// segment's own shape); snapshot_label prefixes segment snapshot names.
std::expected<std::vector<float>, std::string> sample_motion_sequence_from_noise(
    const ggml_motion_weights &weights, std::span<const sampled_sequence_segment> segments,
    unsigned transition_frames, unsigned steps, float text_weight, float constraint_weight,
    cfg_type mode, float first_heading_angle, progress_reporter *progress,
    const diffusion_perturbation_plan *perturbation_plan,
    std::string_view snapshot_label = {});

// Build the exact condition consumed by the next _multiprompt DDIM run.
// Exposed for the raw fixture test as well as the runtime orchestrator.
std::expected<sequence_transition, std::string> prepare_sequence_transition(
    const ggml_motion_weights &weights, std::span<const float> previous,
    std::size_t continuation_frames, unsigned transition_frames);
}
