#include <kimodo/kimodo.hpp>
#include "gguf.hpp"
#include "json_util.hpp"
#include "perturbation.hpp"
#include "skeleton.hpp"
#ifdef KIMODO_HAVE_GGML
#include "constraint/conditioning.hpp"
#include "denoiser.hpp"
#include "diffusion.hpp"
#include "ggml_weights.hpp"
#include "llm_text_encoder.hpp"
#include "motion_decode.hpp"
#include "motion_rep.hpp"
#include "profile.hpp"
#include "progress.hpp"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace kimodo {
namespace {

// Canonical skeleton name used by meta.json / the Python bridge.  The GGUF
// metadata stores the short conversion key; the public name is the upstream
// skeleton class name (spec Appendix A).
std::string canonical_skeleton_name(std::string_view key) {
    if (key == "soma30") return "somaskel30";
    if (key == "smplx22") return "smplx22";
    if (key == "g1skel34") return "g1skel34";
    return std::string(key);
}

using detail::json_escape;

// Shortest JSON number that round-trips an F32 value; keeps a fractional form
// so JSON readers keep it as a float.
std::string json_number(float value) {
    // Non-finite statistics have no JSON numeric literal; emit null instead
    // of silently writing 0 (which would look like a valid zero statistic).
    if (!std::isfinite(value)) return "null";
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%.9g", static_cast<double>(value));
    std::string text(buffer);
    if (text.find_first_of(".eE") == std::string::npos) text += ".0";
    return text;
}

std::string json_float_array(std::span<const float> values) {
    std::string out = "[";
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i) out += ", ";
        out += json_number(values[i]);
    }
    out += "]";
    return out;
}

// Validate and expose the motion-GGUF metadata the runtime relies on.  The
// denoiser hardcodes the latent width, layer count, attention head count,
// feed-forward width, text token count and cosine base schedule; a file that
// disagrees must fail loudly instead of silently producing different motion.
std::expected<model_info, std::string> read_model_info(const detail::gguf_file &file) {
    const auto skeleton = file.strings.find("kimodo.skeleton");
    if (skeleton == file.strings.end())
        return std::unexpected("motion GGUF is missing kimodo.skeleton");
    const auto *spec = detail::find_skeleton(skeleton->second);
    if (!spec) return std::unexpected("motion GGUF has an unsupported skeleton");
    model_info info;
    info.gguf_skeleton = skeleton->second;
    info.skeleton = canonical_skeleton_name(skeleton->second);
    info.joints = static_cast<unsigned>(spec->joints());
    info.motion_dim = static_cast<unsigned>(spec->motion_dim());
    info.body_dim = static_cast<unsigned>(spec->body_dim());
    const auto check_uint = [&](const char *key, std::uint64_t expected)
        -> std::expected<void, std::string> {
        const auto found = file.uints.find(key);
        if (found == file.uints.end())
            return std::unexpected("motion GGUF is missing " + std::string(key));
        if (found->second != expected)
            return std::unexpected("motion GGUF " + std::string(key) + "=" +
                                   std::to_string(found->second) +
                                   " is unsupported (the runtime requires " +
                                   std::to_string(expected) + ")");
        return {};
    };
    std::expected<void, std::string> checked;
    if (!(checked = check_uint("kimodo.format_version", 1))) return std::unexpected(checked.error());
    if (!(checked = check_uint("kimodo.motion_dim", info.motion_dim))) return std::unexpected(checked.error());
    if (!(checked = check_uint("kimodo.body_dim", info.body_dim))) return std::unexpected(checked.error());
    if (!(checked = check_uint("kimodo.text_embedding_width", info.text_embedding_width))) return std::unexpected(checked.error());
    if (!(checked = check_uint("kimodo.global_root_dim", info.global_root_dim))) return std::unexpected(checked.error());
    if (!(checked = check_uint("kimodo.local_root_dim", info.local_root_dim))) return std::unexpected(checked.error());
    if (!(checked = check_uint("kimodo.hidden_size", info.hidden_size))) return std::unexpected(checked.error());
    if (!(checked = check_uint("kimodo.layers", info.layers))) return std::unexpected(checked.error());
    if (!(checked = check_uint("kimodo.heads", info.heads))) return std::unexpected(checked.error());
    if (!(checked = check_uint("kimodo.feed_forward_size", info.feed_forward_size))) return std::unexpected(checked.error());
    if (!(checked = check_uint("kimodo.num_text_tokens", info.text_tokens))) return std::unexpected(checked.error());
    if (!(checked = check_uint("kimodo.base_diffusion_steps", info.num_base_steps))) return std::unexpected(checked.error());
    const auto fps = file.uints.find("kimodo.fps");
    if (fps != file.uints.end()) {
        if (fps->second != 30)
            return std::unexpected("motion GGUF kimodo.fps=" + std::to_string(fps->second) +
                                   " is unsupported (the runtime samples at 30 fps)");
        info.fps = 30.f;
    } else {
        std::fprintf(stderr, "kimodo: warning: motion GGUF has no kimodo.fps metadata; assuming 30 fps\n");
    }
    const auto epsilon = file.floats.find("kimodo.normalization_epsilon");
    if (epsilon != file.floats.end()) {
        if (epsilon->second != 1.e-5f)
            return std::unexpected("motion GGUF kimodo.normalization_epsilon is unsupported "
                                   "(the runtime requires 1e-05)");
        info.normalization_epsilon = 1.e-5f;
    } else {
        std::fprintf(stderr, "kimodo: warning: motion GGUF has no "
                             "kimodo.normalization_epsilon metadata; assuming 1e-05\n");
    }
    return info;
}

} // namespace

namespace detail {

// Resolve the per-sample frame counts exactly like upstream Kimodo.__call__:
// a num_frames list implies num_samples = len(list); otherwise a single
// length is repeated num_samples times.  Every limit is checked before the
// result vector is allocated or copied so an invalid request yields a
// structured error instead of an oversized allocation.
std::expected<std::vector<unsigned>, std::string> resolve_feature_counts(
    const feature_options &options, unsigned &num_samples, unsigned &max_frames) {
    if (!options.frames_per_sample.empty()) {
        if (options.frames_per_sample.size() > maximum_feature_samples)
            return std::unexpected("num_samples must be in 1..256");
        for (const unsigned value : options.frames_per_sample) {
            if (value < 1 || value > maximum_feature_frames)
                return std::unexpected("frames must be in 1..10000");
        }
        max_frames = 0;
        for (const unsigned value : options.frames_per_sample)
            max_frames = std::max(max_frames, value);
        num_samples = static_cast<unsigned>(options.frames_per_sample.size());
        return options.frames_per_sample;
    }
    if (options.frames < 1 || options.frames > maximum_feature_frames)
        return std::unexpected("frames must be in 1..10000");
    if (options.num_samples < 1 || options.num_samples > maximum_feature_samples)
        return std::unexpected("num_samples must be in 1..256");
    max_frames = options.frames;
    num_samples = options.num_samples;
    return std::vector<unsigned>(options.num_samples, options.frames);
}

} // namespace detail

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

std::expected<diffusion_plan_summary, std::string>
validate_diffusion_perturbation_plan(std::string_view plan_json,
                                     unsigned diffusion_steps) {
    if (diffusion_steps == 0 || diffusion_steps > 1000)
        return std::unexpected("diffusion_steps must be in 1..1000");
    auto parsed = detail::parse_diffusion_perturbation_plan(plan_json, diffusion_steps);
    if (!parsed) return std::unexpected(parsed.error());
    diffusion_plan_summary summary;
    summary.has_perturbations = !parsed->operations.empty();
    summary.perturbation_count = parsed->operations.size();
    summary.has_snapshots = parsed->snapshots.enabled;
    summary.snapshot_count = parsed->snapshots.enabled ? parsed->snapshots.steps.size() : 0;
    if (parsed->snapshots.enabled) {
        summary.snapshot_dir = parsed->snapshots.directory;
        summary.snapshot_prefix = parsed->snapshots.prefix;
        summary.snapshot_steps = parsed->snapshots.steps;
        if (parsed->snapshots.stage_state) summary.snapshot_stages.push_back("state");
        if (parsed->snapshots.stage_clean) summary.snapshot_stages.push_back("clean");
        if (parsed->snapshots.stage_state_after) summary.snapshot_stages.push_back("state_after");
    }
    for (const auto &operation : parsed->operations) {
        if (operation.noise_path.empty()) continue;
        if (std::find(summary.noise_files.begin(), summary.noise_files.end(),
                      operation.noise_path) == summary.noise_files.end())
            summary.noise_files.push_back(operation.noise_path);
    }
    return summary;
}

struct model::impl {
    detail::gguf_file motion;
    std::string motion_path;
    model_info info;
    const detail::skeleton_spec *skeleton = nullptr;
#ifdef KIMODO_HAVE_GGML
    mutable std::unique_ptr<detail::ggml_motion_weights> weights;
    std::unique_ptr<detail::llm_text_encoder> text;
    mutable std::mutex inference_mutex;
#endif
};
model::model(std::unique_ptr<impl> state) : impl_(std::move(state)) {}
model::~model() = default;

const model_info &model::info() const noexcept { return impl_->info; }

std::expected<std::unique_ptr<model>, std::string> model::load(std::string_view motion_path, std::string_view text_path) {
    auto file = detail::read_gguf_header(motion_path);
    if (!file) return std::unexpected(file.error());
    if (auto valid = detail::validate_motion_gguf(*file); !valid) return std::unexpected(valid.error());
    auto info = read_model_info(*file);
    if (!info) return std::unexpected(info.error());
    auto state = std::make_unique<impl>();
    state->motion = std::move(*file);
    state->motion_path = std::string(motion_path);
    state->info = std::move(*info);
    state->skeleton = detail::find_skeleton(state->motion.strings.at("kimodo.skeleton"));
#ifdef KIMODO_HAVE_GGML
    // One-time process setup outside inference: GGML's Vulkan backend snapshots
    // its F32-parity switches into the shared device when the first backend is
    // created (including the text encoder below).  Configuring here, before
    // this handle can create a backend (and, on the first load, before any
    // Kimodo backend exists), keeps kernel choice identical for every model
    // handle and load order; later lazy weight loading and inference never
    // touch the process environment.
    detail::configure_backend_environment();
    if (!text_path.empty()) {
        auto text = detail::llm_text_encoder::load(text_path);
        if (!text) return std::unexpected(text.error());
        state->text = std::move(*text);
    }
#else
    if (!text_path.empty()) return std::unexpected("Kimodo was built without GGML support");
#endif
    return std::unique_ptr<model>(new model(std::move(state)));
}

std::expected<motion_data, std::string> model::generate_text(
    std::string_view utf8_prompt, unsigned frames, unsigned steps, std::uint64_t seed,
    float text_cfg, float constraint_cfg) const {
#ifdef KIMODO_HAVE_GGML
    if (!impl_->text) return std::unexpected("model was loaded without a native text bundle");
    auto embedding = impl_->text->encode(utf8_prompt);
    if (!embedding) return std::unexpected(embedding.error());
    return generate_embedding(*embedding, frames, steps, seed, text_cfg, constraint_cfg);
#else
    (void) utf8_prompt; (void) frames; (void) steps; (void) seed; (void) text_cfg; (void) constraint_cfg;
    return std::unexpected("Kimodo was built without GGML support");
#endif
}

std::expected<motion_data, std::string> model::generate_embedding(
    const std::array<float, embedding_width> &embedding, unsigned frames, unsigned steps,
    std::uint64_t seed, float text_cfg, float constraint_cfg) const {
    if (frames == 0 || frames > 10000) return std::unexpected("frames must be in 1..10000");
    if (steps == 0 || steps > 1000) return std::unexpected("diffusion_steps must be in 1..1000");
    if (!std::isfinite(text_cfg) || !std::isfinite(constraint_cfg)) return std::unexpected("CFG weights must be finite");
    for (float value : embedding) if (!std::isfinite(value)) return std::unexpected("embedding contains a non-finite value");
#ifdef KIMODO_HAVE_GGML
    const std::lock_guard inference_lock(impl_->inference_mutex);
    const auto generate_started = std::chrono::steady_clock::now();
    // Weight residency is deferred until inference so model-load stays a
    // bounded metadata operation.  The graph integration consumes this exact
    // session; no separate unchecked tensor loader exists in the runtime.
    if (!impl_->weights) {
        const auto weights_started = std::chrono::steady_clock::now();
        auto loaded = detail::ggml_motion_weights::load(impl_->motion_path);
        if (!loaded) return std::unexpected(loaded.error());
        impl_->weights = std::move(*loaded);
        if (detail::profile_enabled())
            std::fprintf(stderr, "profile motion.weights_ready_ms=%.3f\n", detail::profile_elapsed_ms(weights_started));
    }
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> normal(0.f, 1.f);
    const size_t motion_dim=impl_->skeleton->motion_dim();
    std::vector<float> noise(static_cast<size_t>(frames)*motion_dim);
    for (float &value : noise) value = normal(rng);
    const auto sampling_started = std::chrono::steady_clock::now();
    detail::progress_reporter *progress = detail::active_progress_reporter();
    if (progress) progress->begin_session(steps, steps, 1, 1, 1, false);
    auto sampled = detail::sample_motion_from_noise(*impl_->weights, noise, embedding, frames, steps, text_cfg, constraint_cfg, progress);
    if (!sampled) {
        if (progress) progress->finish(false);
        return std::unexpected(sampled.error());
    }
    if (progress) progress->finish(true);
    const double sampling_ms = detail::profile_elapsed_ms(sampling_started);
    auto global_mean=impl_->weights->f32_values("stats.global_root.mean"), global_std=impl_->weights->f32_values("stats.global_root.std");
    auto body_mean=impl_->weights->f32_values("stats.body.mean"), body_std=impl_->weights->f32_values("stats.body.std");
    if (!global_mean) return std::unexpected(global_mean.error());
    if (!global_std) return std::unexpected(global_std.error());
    if (!body_mean) return std::unexpected(body_mean.error());
    if (!body_std) return std::unexpected(body_std.error());
    const auto decode_started = std::chrono::steady_clock::now();
    auto decoded=detail::decode_motion(*sampled,frames,*impl_->skeleton,*global_mean,*global_std,*body_mean,*body_std);
    if (!decoded) return std::unexpected(decoded.error());
    motion_data result;
    result.frames=frames; result.joints=static_cast<unsigned>(impl_->skeleton->joints());
    result.local_rotations_xyzw=std::move(decoded->local_xyzw);
    result.root_positions=std::move(decoded->root_positions);
    if (detail::profile_enabled())
        std::fprintf(stderr, "profile motion.generate sampling_ms=%.3f decode_ms=%.3f total_ms=%.3f\n",
                     sampling_ms, detail::profile_elapsed_ms(decode_started),
                     detail::profile_elapsed_ms(generate_started));
    return result;
#else
    (void) embedding; (void) frames; (void) steps; (void) seed; (void) text_cfg; (void) constraint_cfg;
    return std::unexpected("Kimodo was built without GGML support");
#endif
}

std::expected<motion_data, std::string> model::generate_text_sequence(
    std::span<const prompt_segment> segments, unsigned transition_frames,
    unsigned steps, std::uint64_t seed, float text_cfg, float constraint_cfg) const {
#ifdef KIMODO_HAVE_GGML
    if (!impl_->text) return std::unexpected("model was loaded without a native text bundle");
    if (segments.empty() || segments.size() > 16) return std::unexpected("sequence requires 1..16 prompt segments");
    if (steps == 0 || steps > 1000 || transition_frames == 0 || transition_frames > 60)
        return std::unexpected("invalid sequence sampling parameters");
    std::vector<std::array<float, embedding_width>> embeddings;
    embeddings.reserve(segments.size());
    for (size_t index=0; index<segments.size(); ++index) {
        const auto &segment=segments[index];
        if (segment.prompt.empty() || segment.frames < 2 || segment.frames > 300)
            return std::unexpected("each sequence segment must contain a prompt and have 2..300 frames");
        if (index && transition_frames >= segment.frames) return std::unexpected("transition must be shorter than every following segment");
        auto embedding=impl_->text->encode(segment.prompt);
        if (!embedding) return std::unexpected(embedding.error());
        embeddings.push_back(*embedding);
    }
    const std::lock_guard inference_lock(impl_->inference_mutex);
    // The one-time Vulkan parity environment was configured by model::load
    // before any backend was created; lazy weight loading must not alter it.
    if (!impl_->weights) {
        auto loaded = detail::ggml_motion_weights::load(impl_->motion_path);
        if (!loaded) return std::unexpected(loaded.error());
        impl_->weights = std::move(*loaded);
    }
    auto bm=impl_->weights->f32_values("stats.body.mean"), bs=impl_->weights->f32_values("stats.body.std");
    auto gm=impl_->weights->f32_values("stats.global_root.mean"), gs=impl_->weights->f32_values("stats.global_root.std");
    if (!gm || !gs || !bm || !bs) return std::unexpected("motion GGUF lacks normalization statistics");
    std::mt19937_64 rng(seed); std::normal_distribution<float> normal(0.f, 1.f);
    std::vector<std::vector<float>> noise;
    std::vector<detail::sampled_sequence_segment> sampled;
    noise.reserve(segments.size()); sampled.reserve(segments.size());
    for (size_t index=0; index<segments.size(); ++index) {
        const auto &segment=segments[index];
        const auto sampled_frames = static_cast<size_t>(segment.frames) +
            (index == 0 ? 0 : transition_frames);
        noise.emplace_back(sampled_frames*impl_->skeleton->motion_dim());
        for (float &value : noise.back()) value=normal(rng);
        sampled.push_back({embeddings[index], noise.back(), segment.frames});
    }
    detail::progress_reporter *progress = detail::active_progress_reporter();
    if (progress) {
        progress->begin_session(
            static_cast<std::uint64_t>(steps) * static_cast<std::uint64_t>(segments.size()),
            steps, segments.size(), 1, static_cast<unsigned>(segments.size()), true);
        progress->set_sample_position(0, 1);
    }
    auto joined=detail::sample_motion_sequence_from_noise(*impl_->weights,sampled,transition_frames,steps,text_cfg,constraint_cfg,detail::cfg_type::separated,0.f,progress);
    if (!joined) {
        if (progress) progress->finish(false);
        return std::unexpected(joined.error());
    }
    if (progress) progress->finish(true);
    const size_t motion_dim=impl_->skeleton->motion_dim(), body_dim=impl_->skeleton->body_dim();
    const auto frames=static_cast<unsigned>(joined->size()/motion_dim);
    auto normalized=*joined;
    std::vector<float> mean(motion_dim), stddev(motion_dim);
    std::copy_n(gm->begin(), 5, mean.begin());
    std::copy_n(gs->begin(), 5, stddev.begin());
    std::copy_n(bm->begin(), body_dim, mean.begin() + 5);
    std::copy_n(bs->begin(), body_dim, stddev.begin() + 5);
    if (auto applied = detail::normalize_features_in_place(
            normalized, frames, mean, stddev, impl_->info.normalization_epsilon);
        !applied)
        return std::unexpected(applied.error());
    auto decoded=detail::decode_motion(normalized,frames,*impl_->skeleton,*gm,*gs,*bm,*bs);
    if (!decoded) return std::unexpected(decoded.error());
    motion_data result; result.frames=frames; result.joints=static_cast<unsigned>(impl_->skeleton->joints());
    result.local_rotations_xyzw=std::move(decoded->local_xyzw); result.root_positions=std::move(decoded->root_positions);
    return result;
#else
    (void) segments; (void) transition_frames; (void) steps; (void) seed; (void) text_cfg; (void) constraint_cfg;
    return std::unexpected("Kimodo was built without GGML support");
#endif
}

std::expected<motion_features, std::string> model::generate_embedding_features(
    std::span<const std::array<float, embedding_width>> embeddings,
    const feature_options &options, const motion_condition *condition) const {
    unsigned num_samples = 0, max_frames = 0;
    auto frames = detail::resolve_feature_counts(options, num_samples, max_frames);
    if (!frames) return std::unexpected(frames.error());
    if (embeddings.size() != num_samples)
        return std::unexpected("expected " + std::to_string(num_samples) + " embeddings, got " +
                               std::to_string(embeddings.size()));
    const unsigned motion_dim = impl_->info.motion_dim;
    if (options.diffusion_steps == 0 || options.diffusion_steps > 1000)
        return std::unexpected("diffusion_steps must be in 1..1000");
    if (!is_valid_constraint_conflict_policy(options.conflict_policy))
        return std::unexpected("invalid constraint conflict policy");
    if (!std::isfinite(options.text_cfg_weight) || !std::isfinite(options.constraint_cfg_weight))
        return std::unexpected("CFG weights must be finite");
    // has_first_heading_angle is the documented "use this value" switch: a
    // default-constructed feature_options must not inject a stray angle, while
    // the C API can still pass 0.0 explicitly (CLI and library helpers set the
    // flag).  This used to be write-only, so callers could not suppress it.
    // The value must be finite even when the switch is off: a NaN input is a
    // caller bug, and silently ignoring it only hides the mistake.  The switch
    // still decides whether the (finite) value is used or replaced by 0.
    if (!std::isfinite(options.first_heading_angle))
        return std::unexpected("first_heading_angle must be finite");
    const float effective_first_heading_angle =
        options.has_first_heading_angle ? options.first_heading_angle : 0.0F;
    if (options.cfg == cfg_type::regular &&
        options.text_cfg_weight != options.constraint_cfg_weight)
        return std::unexpected("regular CFG requires a single guidance weight "
                               "(text_cfg_weight == constraint_cfg_weight)");
    for (const auto &embedding : embeddings)
        for (float value : embedding)
            if (!std::isfinite(value)) return std::unexpected("embedding contains a non-finite value");
    std::vector<float> headings(num_samples, effective_first_heading_angle);
    std::span<const float> observed{};
    std::span<const float> observed_mask{};
    if (condition) {
        if (!condition->frames.empty() && condition->frames.size() != num_samples)
            return std::unexpected("condition frames do not match the generation batch");
        if (condition->observed.empty() != condition->mask.empty())
            return std::unexpected("condition observed and mask must be supplied together");
        if (!condition->observed.empty()) {
            const std::size_t expected = static_cast<std::size_t>(num_samples) * max_frames * motion_dim;
            if (condition->observed.size() != expected || condition->mask.size() != expected)
                return std::unexpected("condition observed/mask dimensions do not match the generation batch");
            for (float value : condition->observed)
                if (!std::isfinite(value))
                    return std::unexpected("condition observed contains a non-finite value");
            for (float value : condition->mask)
                if (!std::isfinite(value))
                    return std::unexpected("condition mask contains a non-finite value");
            observed = condition->observed;
            observed_mask = condition->mask;
        }
        if (!condition->frames.empty())
            for (unsigned b = 0; b < num_samples; ++b)
                // M-07: build_constraint_condition() builds one shared
                // max_frames condition and records {max_frames,...}; a
                // per-sample condition may instead record its valid length.
                // Accept both, while still rejecting unrelated frame counts.
                if (condition->frames[b] != max_frames && condition->frames[b] != (*frames)[b])
                    return std::unexpected("condition frames do not match the generation frames");
        if (!condition->first_heading.empty()) {
            if (options.has_first_heading_angle)
                return std::unexpected("first_heading and has_first_heading_angle are mutually exclusive");
            if (condition->first_heading.size() != num_samples)
                return std::unexpected("condition first heading dimensions do not match the generation batch");
            for (unsigned b = 0; b < num_samples; ++b) {
                if (!std::isfinite(condition->first_heading[b]))
                    return std::unexpected("condition first heading contains a non-finite value");
                headings[b] = condition->first_heading[b];
            }
        }
    }
#ifdef KIMODO_HAVE_GGML
    auto perturbation = detail::build_diffusion_perturbation_plan(
        options.perturbation_plan_json, options.diffusion_steps, options.snapshot_steps,
        options.snapshot_stage, options.snapshot_dir);
    if (!perturbation) return std::unexpected(perturbation.error());
    if (!perturbation->empty()) {
        auto bound = detail::bind_diffusion_perturbation_plan(
            *perturbation, options.diffusion_steps, num_samples, max_frames, motion_dim);
        if (!bound) return std::unexpected(bound.error());
    }
    std::vector<float> pad_mask(static_cast<std::size_t>(num_samples) * max_frames, 0.f);
    for (unsigned b = 0; b < num_samples; ++b)
        for (unsigned t = 0; t < (*frames)[b]; ++t)
            pad_mask[static_cast<std::size_t>(b) * max_frames + t] = 1.f;
    const std::size_t noise_values = static_cast<std::size_t>(num_samples) * max_frames * motion_dim;
    std::vector<float> noise;
    if (!options.initial_noise.empty()) {
        if (options.initial_noise.size() != noise_values)
            return std::unexpected("initial noise dimensions do not match the generation batch");
        for (float value : options.initial_noise)
            if (!std::isfinite(value))
                return std::unexpected("initial noise contains a non-finite value");
        noise = options.initial_noise;
    }
    const std::lock_guard inference_lock(impl_->inference_mutex);
    if (!impl_->weights) {
        auto loaded = detail::ggml_motion_weights::load(impl_->motion_path);
        if (!loaded) return std::unexpected(loaded.error());
        impl_->weights = std::move(*loaded);
    }
    if (noise.empty()) {
        std::mt19937_64 rng(options.seed);
        std::normal_distribution<float> normal(0.f, 1.f);
        noise.resize(noise_values);
        for (float &value : noise) value = normal(rng);
    }
    auto global_mean = impl_->weights->f32_values("stats.global_root.mean");
    auto global_std = impl_->weights->f32_values("stats.global_root.std");
    auto body_mean = impl_->weights->f32_values("stats.body.mean");
    auto body_std = impl_->weights->f32_values("stats.body.std");
    if (!global_mean) return std::unexpected(global_mean.error());
    if (!global_std) return std::unexpected(global_std.error());
    if (!body_mean) return std::unexpected(body_mean.error());
    if (!body_std) return std::unexpected(body_std.error());
    const std::size_t body_dim = impl_->info.body_dim;
    if (global_mean->size() != 5 || global_std->size() != 5 ||
        body_mean->size() != body_dim || body_std->size() != body_dim)
        return std::unexpected("motion GGUF has incompatible normalization statistics");
    std::vector<float> mean(motion_dim), stddev(motion_dim);
    std::copy_n(global_mean->begin(), 5, mean.begin());
    std::copy_n(global_std->begin(), 5, stddev.begin());
    std::copy_n(body_mean->begin(), body_dim, mean.begin() + 5);
    std::copy_n(body_std->begin(), body_dim, stddev.begin() + 5);
    detail::progress_reporter *progress = detail::active_progress_reporter();
    if (progress)
        progress->begin_session(options.diffusion_steps, options.diffusion_steps, 1,
                                num_samples, 1, false);
    const auto sampled = perturbation->empty()
        ? detail::sample_motion_from_noise_conditioned_batch(
              *impl_->weights, noise,
              std::span<const float>(reinterpret_cast<const float *>(embeddings.data()),
                                     embeddings.size() * embedding_width),
              observed, observed_mask, headings, pad_mask, num_samples, max_frames,
              options.diffusion_steps, static_cast<detail::cfg_type>(static_cast<int>(options.cfg)),
              options.text_cfg_weight, options.constraint_cfg_weight, progress)
        : detail::sample_motion_from_noise_conditioned_batch(
              *impl_->weights, noise,
              std::span<const float>(reinterpret_cast<const float *>(embeddings.data()),
                                     embeddings.size() * embedding_width),
              observed, observed_mask, headings, pad_mask, num_samples, max_frames,
              options.diffusion_steps, static_cast<detail::cfg_type>(static_cast<int>(options.cfg)),
              options.text_cfg_weight, options.constraint_cfg_weight, progress,
              &*perturbation);
    if (!sampled) {
        if (progress) progress->finish(false);
        return std::unexpected(sampled.error());
    }
    if (progress) progress->finish(true);
    auto raw = detail::unnormalize_features(*sampled, static_cast<std::size_t>(num_samples) * max_frames,
                                            mean, stddev, impl_->info.normalization_epsilon);
    if (!raw) return std::unexpected(raw.error());
    motion_features result;
    result.num_samples = num_samples;
    result.max_frames = max_frames;
    result.motion_dim = motion_dim;
    result.joints = impl_->info.joints;
    result.skeleton = impl_->info.skeleton;
    result.fps = impl_->info.fps;
    result.frames = *frames;
    result.data = std::move(*raw);
    if (condition) {
        result.constraint_warnings = condition->warnings;
        result.conflict_policy = condition->conflict_policy;
    } else {
        result.conflict_policy = options.conflict_policy;
    }
    return result;
#else
    (void) embeddings; (void) options; (void) condition; (void) frames; (void) headings;
    return std::unexpected("Kimodo was built without GGML support");
#endif
}

std::expected<motion_features, std::string> model::generate_text_features(
    std::span<const std::string> prompts, const feature_options &options,
    const motion_condition *condition) const {
    unsigned num_samples = 0, max_frames = 0;
    auto frames = detail::resolve_feature_counts(options, num_samples, max_frames);
    if (!frames) return std::unexpected(frames.error());
    if (prompts.empty()) return std::unexpected("at least one prompt is required");
    if (prompts.size() != 1 && prompts.size() != static_cast<std::size_t>(num_samples))
        return std::unexpected("expected one prompt or one prompt per sample");
#ifdef KIMODO_HAVE_GGML
    if (!impl_->text) return std::unexpected("model was loaded without a native text bundle");
    std::vector<std::array<float, embedding_width>> embeddings(num_samples);
    if (prompts.size() == 1) {
        auto encoded = impl_->text->encode(prompts.front());
        if (!encoded) return std::unexpected(encoded.error());
        for (auto &embedding : embeddings) embedding = *encoded;
    } else {
        for (unsigned b = 0; b < num_samples; ++b) {
            auto encoded = impl_->text->encode(prompts[b]);
            if (!encoded) return std::unexpected(encoded.error());
            embeddings[b] = *encoded;
        }
    }
    return generate_embedding_features(embeddings, options, condition);
#else
    (void) condition;
    return std::unexpected("Kimodo was built without GGML support");
#endif
}

std::expected<motion_features, std::string> model::generate_embedding_features_sequence(
    std::span<const std::array<float, embedding_width>> embeddings,
    std::span<const unsigned> segment_frames, unsigned transition_frames,
    const feature_options &options, std::string_view constraints_json) const {
    if (segment_frames.empty() || segment_frames.size() > 16)
        return std::unexpected("sequence requires 1..16 prompt segments");
    if (embeddings.size() != segment_frames.size())
        return std::unexpected("expected one embedding per sequence segment");
    if ((segment_frames.size() > 1 && transition_frames == 0) || transition_frames > 60)
        return std::unexpected(segment_frames.size() > 1
                                   ? "num_transition_frames must be in 1..60"
                                   : "num_transition_frames must be in 0..60");
    if (options.num_samples == 0 || options.num_samples > 256)
        return std::unexpected("num_samples must be in 1..256");
    if (options.diffusion_steps == 0 || options.diffusion_steps > 1000)
        return std::unexpected("diffusion_steps must be in 1..1000");
    if (!is_valid_constraint_conflict_policy(options.conflict_policy))
        return std::unexpected("invalid constraint conflict policy");
    if (!std::isfinite(options.text_cfg_weight) || !std::isfinite(options.constraint_cfg_weight))
        return std::unexpected("CFG weights must be finite");
    if (!std::isfinite(options.first_heading_angle))
        return std::unexpected("first_heading_angle must be finite");
    const float effective_first_heading_angle =
        options.has_first_heading_angle ? options.first_heading_angle : 0.0F;
    if (options.cfg == cfg_type::regular &&
        options.text_cfg_weight != options.constraint_cfg_weight)
        return std::unexpected("regular CFG requires a single guidance weight "
                               "(text_cfg_weight == constraint_cfg_weight)");
    if (!options.initial_noise.empty())
        return std::unexpected("initial noise is not supported for multi-prompt generation");
    unsigned total_frames = 0;
    for (std::size_t index = 0; index < segment_frames.size(); ++index) {
        const unsigned frames = segment_frames[index];
        if (frames < 2 || frames > 10000)
            return std::unexpected("each sequence segment must have 2..10000 frames");
        // L-053: the overlap is taken from every segment (including the first
        // one, whose tail forms the first transition), so validate all of them.
        if (segment_frames.size() > 1 && transition_frames >= frames)
            return std::unexpected("num_transition_frames must be shorter than every "
                                   "sequence segment");
        total_frames += frames;
    }
    if (total_frames == 0 || total_frames > 10000)
        return std::unexpected("total sequence frames must be in 1..10000");
    for (const auto &embedding : embeddings)
        for (float value : embedding)
            if (!std::isfinite(value))
                return std::unexpected("embedding contains a non-finite value");
#ifdef KIMODO_HAVE_GGML
    const std::size_t motion_dim = impl_->info.motion_dim;
    const unsigned num_samples = options.num_samples;
    const std::size_t segment_count = segment_frames.size();
    const std::size_t body_dim = impl_->info.body_dim;
    if (motion_dim != body_dim + 5)
        return std::unexpected("model motion_dim is inconsistent");
    auto perturbation = detail::build_diffusion_perturbation_plan(
        options.perturbation_plan_json, options.diffusion_steps, options.snapshot_steps,
        options.snapshot_stage, options.snapshot_dir);
    if (!perturbation) return std::unexpected(perturbation.error());
    if (!perturbation->empty()) {
        for (std::size_t index = 0; index < segment_count; ++index) {
            const std::size_t sampled_frames =
                static_cast<std::size_t>(segment_frames[index]) +
                (index ? transition_frames : 0);
            auto bound = detail::bind_diffusion_perturbation_plan(
                *perturbation, options.diffusion_steps, 1, sampled_frames, motion_dim);
            if (!bound)
                return std::unexpected("segment " + std::to_string(index) + ": " +
                                       bound.error());
        }
    }
    // -------- per-segment RAW user-constraint conditions (shared by samples) --
    // Upstream _multiprompt crops the full-sequence user constraints to the
    // segment window and builds a T=segment_frames condition with
    // to_normalize=False, because the merged transition+segment buffer is
    // translated and mask-cleared before the sampler normalizes it.
    std::vector<std::vector<float>> segment_observed(segment_count);
    std::vector<std::vector<float>> segment_mask(segment_count);
    std::vector<detail::constraint_warning> sequence_warnings;
    if (!constraints_json.empty()) {
        const detail::skeleton_data *constraint_skeleton =
            detail::find_skeleton_data(impl_->info.gguf_skeleton);
        if (!constraint_skeleton)
            return std::unexpected("motion GGUF has an unsupported sequence skeleton");
        if (constraint_skeleton->motion_dim() != motion_dim)
            return std::unexpected("constraint skeleton motion_dim does not match the motion GGUF");
        auto constraints = detail::load_constraints_lst(*constraint_skeleton, constraints_json);
        if (!constraints) return std::unexpected(constraints.error());
        std::int64_t segment_start = 0;
        for (std::size_t index = 0; index < segment_count; ++index) {
            const auto frames = static_cast<std::int64_t>(segment_frames[index]);
            std::vector<detail::constraint_set> cropped;
            cropped.reserve(constraints->size());
            for (const auto &constraint : *constraints) {
                auto one = detail::crop_move(*constraint_skeleton, constraint,
                                             segment_start, segment_start + frames);
                if (!one)
                    return std::unexpected("segment " + std::to_string(index) + ": " +
                                           one.error());
                cropped.push_back(std::move(*one));
            }
            auto condition = detail::create_conditions(*constraint_skeleton, cropped,
                                                       segment_frames[index],
                                                       /*to_normalize=*/false, {}, {},
                                                       options.conflict_policy);
            if (!condition)
                return std::unexpected("segment " + std::to_string(index) + ": " +
                                       condition.error());
            if (condition->observed.size() !=
                    static_cast<std::size_t>(segment_frames[index]) * motion_dim ||
                condition->mask.size() != condition->observed.size())
                return std::unexpected("constraint module returned an unexpected condition tensor");
            for (detail::constraint_warning warning : condition->warnings) {
                warning.message = "segment " + std::to_string(index) + ": " + warning.message;
                sequence_warnings.push_back(std::move(warning));
            }
            segment_observed[index] = std::move(condition->observed);
            segment_mask[index] = std::move(condition->mask);
            segment_start += frames;
        }
    }
    // -------- initial noise: upstream torch.randn([B, T_segment, D]) per segment
    std::vector<std::vector<float>> noise(segment_count * num_samples);
    {
        std::mt19937_64 rng(options.seed);
        std::normal_distribution<float> normal(0.f, 1.f);
        for (std::size_t index = 0; index < segment_count; ++index) {
            const std::size_t sampled_frames =
                static_cast<std::size_t>(segment_frames[index]) +
                (index ? transition_frames : 0);
            for (unsigned sample = 0; sample < num_samples; ++sample) {
                auto &values = noise[index * num_samples + sample];
                values.resize(sampled_frames * motion_dim);
                for (float &value : values) value = normal(rng);
            }
        }
    }
    // -------- sampling: one upstream _multiprompt call per independent sample --
    const std::lock_guard inference_lock(impl_->inference_mutex);
    if (!impl_->weights) {
        auto loaded = detail::ggml_motion_weights::load(impl_->motion_path);
        if (!loaded) return std::unexpected(loaded.error());
        impl_->weights = std::move(*loaded);
    }
    const auto cfg_mode = static_cast<detail::cfg_type>(static_cast<int>(options.cfg));
    detail::progress_reporter *progress = detail::active_progress_reporter();
    if (progress) {
        const std::uint64_t tasks = static_cast<std::uint64_t>(segment_count) *
                                    static_cast<std::uint64_t>(num_samples);
        progress->begin_session(tasks * options.diffusion_steps, options.diffusion_steps,
                                tasks, num_samples, static_cast<unsigned>(segment_count),
                                true);
    }
    std::vector<float> joined_all(static_cast<std::size_t>(num_samples) * total_frames * motion_dim);
    for (unsigned sample = 0; sample < num_samples; ++sample) {
        if (progress) progress->set_sample_position(sample, num_samples);
        std::vector<detail::sampled_sequence_segment> segments(segment_count);
        for (std::size_t index = 0; index < segment_count; ++index) {
            auto &segment = segments[index];
            segment.embedding = embeddings[index];
            segment.initial_noise = noise[index * num_samples + sample];
            segment.frames = segment_frames[index];
            if (!segment_observed[index].empty()) {
                segment.observed = segment_observed[index];
                segment.observed_mask = segment_mask[index];
            }
        }
        auto joined = perturbation->empty()
            ? detail::sample_motion_sequence_from_noise(
                  *impl_->weights, segments, transition_frames, options.diffusion_steps,
                  options.text_cfg_weight, options.constraint_cfg_weight, cfg_mode,
                  effective_first_heading_angle, progress)
            : detail::sample_motion_sequence_from_noise(
                  *impl_->weights, segments, transition_frames, options.diffusion_steps,
                  options.text_cfg_weight, options.constraint_cfg_weight, cfg_mode,
                  effective_first_heading_angle, progress, &*perturbation,
                  "sample" + std::to_string(sample));
        if (!joined) {
            if (progress) progress->finish(false);
            return std::unexpected(joined.error());
        }
        if (joined->size() != static_cast<std::size_t>(total_frames) * motion_dim)
            return std::unexpected("sequence sampler returned an unexpected frame count");
        std::copy(joined->begin(), joined->end(),
                  joined_all.begin() + static_cast<std::ptrdiff_t>(
                      static_cast<std::size_t>(sample) * total_frames * motion_dim));
    }
    if (progress) progress->finish(true);
    motion_features result;
    result.num_samples = num_samples;
    result.max_frames = total_frames;
    result.motion_dim = static_cast<unsigned>(motion_dim);
    result.joints = impl_->info.joints;
    result.skeleton = impl_->info.skeleton;
    result.fps = impl_->info.fps;
    result.frames.assign(num_samples, total_frames);
    result.data = std::move(joined_all);
    result.constraint_warnings = std::move(sequence_warnings);
    result.conflict_policy = options.conflict_policy;
    return result;
#else
    (void) options; (void) constraints_json; (void) transition_frames;
    return std::unexpected("Kimodo was built without GGML support");
#endif
}

std::expected<motion_features, std::string> model::generate_text_features_sequence(
    std::span<const prompt_segment> segments, unsigned transition_frames,
    const feature_options &options, std::string_view constraints_json) const {
    if (segments.empty() || segments.size() > 16)
        return std::unexpected("sequence requires 1..16 prompt segments");
    if ((segments.size() > 1 && transition_frames == 0) || transition_frames > 60)
        return std::unexpected(segments.size() > 1
                                   ? "num_transition_frames must be in 1..60"
                                   : "num_transition_frames must be in 0..60");
#ifdef KIMODO_HAVE_GGML
    if (!impl_->text) return std::unexpected("model was loaded without a native text bundle");
    std::vector<std::array<float, embedding_width>> embeddings(segments.size());
    std::vector<unsigned> frames(segments.size());
    for (std::size_t index = 0; index < segments.size(); ++index) {
        const auto &segment = segments[index];
        if (segment.prompt.empty())
            return std::unexpected("each sequence segment must contain a prompt");
        if (segment.frames < 2 || segment.frames > 10000)
            return std::unexpected("each sequence segment must have 2..10000 frames");
        if (segments.size() > 1 && transition_frames >= segment.frames)
            return std::unexpected("num_transition_frames must be shorter than every "
                                   "sequence segment");
        auto encoded = impl_->text->encode(segment.prompt);
        if (!encoded) return std::unexpected(encoded.error());
        embeddings[index] = *encoded;
        frames[index] = segment.frames;
    }
    return generate_embedding_features_sequence(embeddings, frames, transition_frames,
                                                options, constraints_json);
#else
    (void) options; (void) constraints_json;
    return std::unexpected("Kimodo was built without GGML support");
#endif
}

std::expected<motion_stats, std::string> model::motion_statistics() const {
#ifdef KIMODO_HAVE_GGML
    // Read the six small statistics tensors directly from the validated GGUF
    // header directory instead of forcing the full multi-hundred-MB weight
    // set to load (metadata/conditioning callers only need these tensors).
    const auto read_stat = [&](const char *name)
        -> std::expected<std::vector<float>, std::string> {
        return detail::read_gguf_f32_tensor(impl_->motion_path, impl_->motion, name);
    };
    auto global_mean = read_stat("stats.global_root.mean");
    auto global_std = read_stat("stats.global_root.std");
    auto local_mean = read_stat("stats.local_root.mean");
    auto local_std = read_stat("stats.local_root.std");
    auto body_mean = read_stat("stats.body.mean");
    auto body_std = read_stat("stats.body.std");
    if (!global_mean) return std::unexpected(global_mean.error());
    if (!global_std) return std::unexpected(global_std.error());
    if (!local_mean) return std::unexpected(local_mean.error());
    if (!local_std) return std::unexpected(local_std.error());
    if (!body_mean) return std::unexpected(body_mean.error());
    if (!body_std) return std::unexpected(body_std.error());
    if (global_mean->size() != 5 || global_std->size() != 5 ||
        local_mean->size() != 4 || local_std->size() != 4 ||
        body_mean->size() != impl_->info.body_dim || body_std->size() != impl_->info.body_dim)
        return std::unexpected("motion GGUF has incompatible normalization statistics");
    motion_stats result;
    result.global_root_mean = std::move(*global_mean);
    result.global_root_std = std::move(*global_std);
    result.local_root_mean = std::move(*local_mean);
    result.local_root_std = std::move(*local_std);
    result.body_mean = std::move(*body_mean);
    result.body_std = std::move(*body_std);
    return result;
#else
    return std::unexpected("Kimodo was built without GGML support");
#endif
}

std::expected<motion_data, std::string> model::decode_features(
    const motion_features &features, unsigned sample) const {
    if (features.num_samples == 0 || sample >= features.num_samples ||
        features.frames.size() != features.num_samples ||
        features.motion_dim != impl_->info.motion_dim || features.max_frames == 0 ||
        features.data.size() != static_cast<std::size_t>(features.num_samples) *
                                    features.max_frames * features.motion_dim)
        return std::unexpected("invalid motion features batch");
    const unsigned frames = features.frames[sample];
    if (frames == 0 || frames > features.max_frames)
        return std::unexpected("invalid motion features sample length");
#ifdef KIMODO_HAVE_GGML
    auto stats = motion_statistics();
    if (!stats) return std::unexpected(stats.error());
    std::vector<float> mean(features.motion_dim), stddev(features.motion_dim);
    std::copy_n(stats->global_root_mean.begin(), 5, mean.begin());
    std::copy_n(stats->global_root_std.begin(), 5, stddev.begin());
    std::copy_n(stats->body_mean.begin(), impl_->info.body_dim, mean.begin() + 5);
    std::copy_n(stats->body_std.begin(), impl_->info.body_dim, stddev.begin() + 5);
    const float *sample_start = features.data.data() +
        static_cast<std::size_t>(sample) * features.max_frames * features.motion_dim;
    auto normalized = detail::normalize_features(
        std::span<const float>(sample_start, static_cast<std::size_t>(frames) * features.motion_dim),
        frames, mean, stddev, impl_->info.normalization_epsilon);
    if (!normalized) return std::unexpected(normalized.error());
    auto decoded = detail::decode_motion(*normalized, frames, *impl_->skeleton,
                                         stats->global_root_mean, stats->global_root_std,
                                         stats->body_mean, stats->body_std);
    if (!decoded) return std::unexpected(decoded.error());
    motion_data result;
    result.frames = frames;
    result.joints = impl_->info.joints;
    result.local_rotations_xyzw = std::move(decoded->local_xyzw);
    result.root_positions = std::move(decoded->root_positions);
    return result;
#else
    return std::unexpected("Kimodo was built without GGML support");
#endif
}

std::expected<motion_condition, std::string> model::build_constraint_condition(
    std::string_view constraints_json, unsigned frames, unsigned num_samples,
    constraint_conflict_policy conflict_policy) const {
    if (frames == 0 || frames > 10000) return std::unexpected("frames must be in 1..10000");
    if (num_samples == 0 || num_samples > 256)
        return std::unexpected("num_samples must be in 1..256");
#ifdef KIMODO_HAVE_GGML
    auto stats = motion_statistics();
    if (!stats) return std::unexpected(stats.error());
    const std::size_t motion_dim = impl_->info.motion_dim;
    const std::size_t body_dim = impl_->info.body_dim;
    if (stats->global_root_mean.size() != 5 || stats->global_root_std.size() != 5 ||
        stats->body_mean.size() != body_dim || stats->body_std.size() != body_dim)
        return std::unexpected("motion GGUF has incompatible normalization statistics");
    std::vector<float> mean(motion_dim), stddev(motion_dim);
    std::copy_n(stats->global_root_mean.begin(), 5, mean.begin());
    std::copy_n(stats->global_root_std.begin(), 5, stddev.begin());
    std::copy_n(stats->body_mean.begin(), body_dim, mean.begin() + 5);
    std::copy_n(stats->body_std.begin(), body_dim, stddev.begin() + 5);
    // T5 conditioning module: exact upstream create_conditions with
    // to_normalize=true (normalizes the whole buffer, including unwritten
    // cells, exactly like upstream Stats.normalize(0)).  The batched entry
    // point builds one condition tensor of T = max(lengths) and repeats it for
    // each sample, matching upstream
    // create_conditions_from_constraints_batched with a flat constraint list.
    const std::vector<std::uint32_t> lengths(num_samples, frames);
    auto tensors = detail::build_constraint_condition_batched(
        std::string_view(impl_->info.gguf_skeleton), mean, stddev, constraints_json,
        lengths, /*to_normalize=*/true, conflict_policy);
    if (!tensors) return std::unexpected(tensors.error());
    const std::size_t values_per_sample = static_cast<std::size_t>(frames) * motion_dim;
    const std::size_t values = static_cast<std::size_t>(num_samples) * values_per_sample;
    if (!tensors->normalized || tensors->batch != num_samples ||
        tensors->frames != frames || tensors->motion_dim != motion_dim ||
        tensors->observed.size() != values || tensors->mask.size() != values)
        return std::unexpected("constraint module returned an unexpected condition tensor");
    motion_condition condition;
    condition.frames.assign(num_samples, frames);
    condition.observed = std::move(tensors->observed);
    condition.mask = std::move(tensors->mask);
    condition.warnings = tensors->warnings;
    condition.conflict_policy = tensors->conflict_policy;
    return condition;
#else
    (void) constraints_json; (void) num_samples; (void) conflict_policy;
    return std::unexpected("Kimodo was built without GGML support");
#endif
}

std::expected<motion_features, std::string> model::generate_embedding_with_constraints(
    const std::array<float, embedding_width> &embedding, unsigned frames,
    unsigned steps, std::uint64_t seed, float text_cfg, float constraint_cfg,
    cfg_type cfg, std::string_view constraints_json,
    float first_heading_angle, constraint_conflict_policy conflict_policy) const {
    feature_options options;
    options.frames = frames;
    options.num_samples = 1;
    options.diffusion_steps = steps;
    options.seed = seed;
    options.cfg = cfg;
    options.text_cfg_weight = text_cfg;
    options.constraint_cfg_weight = constraint_cfg;
    options.has_first_heading_angle = true;
    options.first_heading_angle = first_heading_angle;
    const std::array<std::array<float, embedding_width>, 1> embeddings{embedding};
    if (constraints_json.empty())
        return generate_embedding_features(embeddings, options, nullptr);
    auto condition = build_constraint_condition(constraints_json, frames, 1, conflict_policy);
    if (!condition) return std::unexpected(condition.error());
    return generate_embedding_features(embeddings, options, &*condition);
}

std::expected<motion_features, std::string> model::generate_text_with_constraints(
    std::string_view utf8_prompt, unsigned frames, unsigned steps,
    std::uint64_t seed, float text_cfg, float constraint_cfg, cfg_type cfg,
    std::string_view constraints_json, float first_heading_angle,
    constraint_conflict_policy conflict_policy) const {
    feature_options options;
    options.frames = frames;
    options.num_samples = 1;
    options.diffusion_steps = steps;
    options.seed = seed;
    options.cfg = cfg;
    options.text_cfg_weight = text_cfg;
    options.constraint_cfg_weight = constraint_cfg;
    options.has_first_heading_angle = true;
    options.first_heading_angle = first_heading_angle;
    const std::string prompts[] = {std::string(utf8_prompt)};
    if (constraints_json.empty())
        return generate_text_features(prompts, options, nullptr);
    auto condition = build_constraint_condition(constraints_json, frames, 1, conflict_policy);
    if (!condition) return std::unexpected(condition.error());
    return generate_text_features(prompts, options, &*condition);
}

std::string motion_stats_json(const motion_stats &stats) {
    std::string out = "{\n";
    const auto append_group = [&](const char *name, std::span<const float> mean,
                                  std::span<const float> stddev, bool last) {
        out += "  \"";
        out += name;
        out += "\": {\"mean\": ";
        out += json_float_array(mean);
        out += ", \"std\": ";
        out += json_float_array(stddev);
        out += last ? "}\n" : "},\n";
    };
    append_group("global_root", stats.global_root_mean, stats.global_root_std, false);
    append_group("local_root", stats.local_root_mean, stats.local_root_std, false);
    append_group("body", stats.body_mean, stats.body_std, true);
    out += "}\n";
    return out;
}

std::string motion_features_meta_json(const motion_features &features,
                                      const motion_features_meta &meta) {
    std::string out = "{\n";
    out += "  \"format\": \"kimodo-motion-features-v1\",\n";
    out += "  \"frames\": " + std::to_string(features.max_frames) + ",\n";
    out += "  \"motion_dim\": " + std::to_string(features.motion_dim) + ",\n";
    out += "  \"joints\": " + std::to_string(features.joints) + ",\n";
    out += "  \"skeleton\": \"" + json_escape(features.skeleton) + "\",\n";
    out += "  \"fps\": " + json_number(features.fps) + ",\n";
    out += "  \"is_normalized\": false,\n";
    out += "  \"prompt\": \"" + json_escape(meta.prompt) + "\",\n";
    out += "  \"seed\": " + std::to_string(meta.seed) + ",\n";
    out += "  \"diffusion_steps\": " + std::to_string(meta.diffusion_steps) + ",\n";
    out += "  \"cfg\": {\"type\": \"" + std::string(cfg_type_name(meta.cfg)) +
           "\", \"text_weight\": " + json_number(meta.text_cfg_weight) +
           ", \"constraint_weight\": " + json_number(meta.constraint_cfg_weight) + "},\n";
    out += "  \"first_heading_angle\": " + json_number(meta.first_heading_angle) + ",\n";
    out += "  \"num_samples\": " + std::to_string(features.num_samples) + ",\n";
    if (features.num_samples > 1) {
        out += "  \"frames_per_sample\": [";
        for (std::size_t i = 0; i < features.frames.size(); ++i) {
            if (i) out += ", ";
            out += std::to_string(features.frames[i]);
        }
        out += "],\n";
    }
    if (!meta.segment_frames.empty()) {
        out += "  \"multi_prompt\": true,\n";
        out += "  \"prompts\": [";
        for (std::size_t i = 0; i < meta.prompts.size(); ++i) {
            if (i) out += ", ";
            out += "\"" + json_escape(meta.prompts[i]) + "\"";
        }
        out += "],\n";
        out += "  \"segment_frames\": [";
        for (std::size_t i = 0; i < meta.segment_frames.size(); ++i) {
            if (i) out += ", ";
            out += std::to_string(meta.segment_frames[i]);
        }
        out += "],\n";
        out += "  \"num_transition_frames\": " +
               std::to_string(meta.num_transition_frames) + ",\n";
    }
    if (meta.include_stats) {
        out += "  \"stats\": {";
        const auto append_group = [&](const char *name, std::span<const float> mean,
                                      std::span<const float> stddev, bool last) {
            out += "\"";
            out += name;
            out += "\": {\"mean\": ";
            out += json_float_array(mean);
            out += ", \"std\": ";
            out += json_float_array(stddev);
            out += last ? "}" : "}, ";
        };
        append_group("global_root", meta.stats.global_root_mean, meta.stats.global_root_std, false);
        append_group("local_root", meta.stats.local_root_mean, meta.stats.local_root_std, false);
        append_group("body", meta.stats.body_mean, meta.stats.body_std, true);
        out += "},\n";
    }
    if (!meta.constraints_path.empty()) {
        out += "  \"constraints\": {\"path\": \"" + json_escape(meta.constraints_path) + "\"";
        if (!meta.constraints_sha256.empty())
            out += ", \"sha256\": \"" + json_escape(meta.constraints_sha256) + "\"";
        out += "},\n";
    }
    if (!meta.conflict_policy.empty()) {
        out += "  \"constraint_conflict_policy\": \"" + json_escape(meta.conflict_policy) + "\",\n";
    }
    if (!out.empty() && out.back() == '\n') out.pop_back();
    // Replace the trailing comma of the last emitted field with a newline.
    if (!out.empty() && out.back() == ',') out.pop_back();
    out += "\n}\n";
    return out;
}

std::expected<motion_features, std::string> motion_features_sample(
    const motion_features &features, unsigned sample) {
    if (features.num_samples == 0 || sample >= features.num_samples ||
        features.frames.size() != features.num_samples || features.motion_dim == 0 ||
        features.max_frames == 0 ||
        features.data.size() != static_cast<std::size_t>(features.num_samples) *
                                    features.max_frames * features.motion_dim)
        return std::unexpected("invalid motion features batch");
    const unsigned frames = features.frames[sample];
    if (frames == 0 || frames > features.max_frames)
        return std::unexpected("invalid motion features sample length");
    motion_features result;
    result.num_samples = 1;
    result.max_frames = frames;
    result.motion_dim = features.motion_dim;
    result.joints = features.joints;
    result.skeleton = features.skeleton;
    result.fps = features.fps;
    result.frames = {frames};
    result.constraint_warnings = features.constraint_warnings;
    result.conflict_policy = features.conflict_policy;
    result.data.resize(static_cast<std::size_t>(frames) * features.motion_dim);
    std::memcpy(result.data.data(),
                features.data.data() + static_cast<std::size_t>(sample) *
                                            features.max_frames * features.motion_dim,
                result.data.size() * sizeof(float));
    return result;
}

} // namespace kimodo
