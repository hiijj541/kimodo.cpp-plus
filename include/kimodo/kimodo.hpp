#pragma once

#include <kimodo/cfg_type.h>
#include <kimodo/constraint_policy.h>
#include <kimodo/constraint_warning.hpp>
#include <kimodo/kimodo_capi.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace kimodo {

inline constexpr unsigned embedding_width = 4096;

// cfg_type is defined once in <kimodo/cfg_type.h> (shared with the internal
// diffusion helpers via a using-alias in src/diffusion.hpp).
KIMODO_API const char *cfg_type_name(cfg_type type) noexcept;

// Parse one of "nocfg" / "regular" / "separated" (exact upstream strings).
KIMODO_API std::expected<cfg_type, std::string> parse_cfg_type(std::string_view name);

struct motion_data {
    unsigned frames = 0;
    unsigned joints = 0;
    std::vector<float> local_rotations_xyzw;
    std::vector<float> root_positions;
};

struct prompt_segment {
    std::string prompt;
    unsigned frames = 0;
};

// Motion-GGUF metadata validated at load time.  Constants the denoiser
// hardcodes are rejected when a file disagrees instead of silently diverging.
struct model_info {
    std::string skeleton;       // canonical: smplx22 / somaskel30 / g1skel34
    std::string gguf_skeleton;  // raw kimodo.skeleton metadata value
    unsigned joints = 0;
    unsigned motion_dim = 0;
    unsigned body_dim = 0;
    unsigned global_root_dim = 5;
    unsigned local_root_dim = 4;
    unsigned text_embedding_width = 4096;
    unsigned text_tokens = 50;
    unsigned hidden_size = 1024;
    unsigned layers = 16;
    unsigned heads = 8;
    unsigned feed_forward_size = 2048;
    unsigned num_base_steps = 1000;
    float fps = 30.f;
    float normalization_epsilon = 1.e-5f;
    bool input_first_heading_angle = true;  // released configs
};

// Normalization statistics read from the motion GGUF stats.* tensors.
struct motion_stats {
    std::vector<float> global_root_mean;  // 5
    std::vector<float> global_root_std;   // 5
    std::vector<float> local_root_mean;   // 4
    std::vector<float> local_root_std;    // 4
    std::vector<float> body_mean;         // motion_dim - 5
    std::vector<float> body_std;          // motion_dim - 5
};

// One generated batch of UNNORMALIZED (raw) motion-representation features.
struct motion_features {
    unsigned num_samples = 0;
    unsigned max_frames = 0;
    unsigned motion_dim = 0;
    unsigned joints = 0;
    std::string skeleton;
    float fps = 30.f;
    std::vector<unsigned> frames;  // [num_samples] valid frames per sample
    std::vector<float> data;       // [num_samples, max_frames, motion_dim] row-major
    // Structured overlap/ambiguity diagnostics from the constraint condition
    // used for generation (empty when no constraints or no warnings).  Also
    // exposed through the C API on kimodo_motion_features.
    std::vector<constraint_warning> constraint_warnings;
    constraint_conflict_policy conflict_policy =
        constraint_conflict_policy::upstream_last_wins;
};

// Externally built conditioning buffers in NORMALIZED feature space (the
// output of upstream create_conditions(..., to_normalize=True)).  Used by the
// CLI --observed/--mask plumbing and by Python-orchestrated multiprompt
// continuation segments; the constraint JSON convenience APIs build it
// internally from the model statistics.
struct motion_condition {
    // [num_samples] condition row count per sample.  Empty means max_frames.
    // build_constraint_condition() records {max_frames,...} (the batch extent);
    // per-sample generation may also record each sample's resolved valid frame
    // count.  generate_*_features accepts either form when the buffer holds
    // max_frames rows per sample.
    std::vector<unsigned> frames;
    std::vector<float> observed;       // [num_samples, max_frames, motion_dim]; empty => none
    std::vector<float> mask;           // [num_samples, max_frames, motion_dim] 0/1
    std::vector<float> first_heading;  // [num_samples] radians; empty => options value
    // Structured warnings produced while building this condition from
    // constraints JSON (empty for externally supplied observed/mask).
    std::vector<constraint_warning> warnings;
    constraint_conflict_policy conflict_policy =
        constraint_conflict_policy::upstream_last_wins;
};

// Generation parameters for the batched feature API.  Frame-count resolution
// mirrors upstream Kimodo.__call__: a frames_per_sample list implies
// num_samples = list size; otherwise num_samples copies of frames are used.
struct feature_options {
    unsigned frames = 0;
    std::vector<unsigned> frames_per_sample;
    unsigned num_samples = 1;
    unsigned diffusion_steps = 100;
    std::uint64_t seed = 42;
    cfg_type cfg = cfg_type::separated;
    float text_cfg_weight = 2.f;
    float constraint_cfg_weight = 2.f;
    bool has_first_heading_angle = false;
    float first_heading_angle = 0.f;
    // Optional deterministic initial noise, row-major [num_samples,
    // max_frames, motion_dim]; empty draws mt19937_64 normal noise from seed
    // exactly like the legacy single-sample API.
    std::vector<float> initial_noise;
    // Conflict resolution policy used when building conditions from
    // constraints_json (feature API / C API / multi-prompt sequence path).
    constraint_conflict_policy conflict_policy =
        constraint_conflict_policy::upstream_last_wins;
    // Opt-in diffusion perturbation/snapshot plan JSON (docs/USAGE.md
    // "Diffusion perturbation and snapshot export").  Empty means disabled and
    // keeps the legacy sampling path bit-identical.
    std::string perturbation_plan_json;
    // Convenience snapshot request for callers that do not want to embed a
    // "snapshots" object in the plan JSON.  snapshot_steps and snapshot_dir
    // must be supplied together; snapshot_stage defaults to "state_after" when
    // empty.  Mutually exclusive with a "snapshots" section in the plan JSON.
    std::vector<unsigned> snapshot_steps;
    std::string snapshot_stage;
    std::string snapshot_dir;
};

// Summary returned by validate_diffusion_perturbation_plan().
// snapshot_count is the number of selected DDIM steps (not the number of
// files: each step writes one file per selected stage).  The snapshot_* fields
// expose the validated snapshot configuration (empty when snapshots are
// disabled); snapshot_stages uses canonical order state, clean, state_after.
// noise_files lists the unique referenced noise_file paths in first-use order.
struct diffusion_plan_summary {
    bool has_perturbations = false;
    std::size_t perturbation_count = 0;
    bool has_snapshots = false;
    std::size_t snapshot_count = 0;
    std::string snapshot_dir;
    std::string snapshot_prefix;
    std::vector<unsigned> snapshot_steps;
    std::vector<std::string> snapshot_stages;
    std::vector<std::string> noise_files;
};

// Parse and validate a diffusion perturbation/snapshot plan JSON document
// without loading a model (structure, step range against diffusion_steps,
// finite parameters, noise file readability/finiteness).  Broadcast lengths
// that depend on the model motion_dim / batch / frames are checked when the
// plan is bound during generation.
KIMODO_API std::expected<diffusion_plan_summary, std::string>
validate_diffusion_perturbation_plan(std::string_view plan_json,
                                     unsigned diffusion_steps);

namespace detail {

inline constexpr unsigned maximum_feature_samples = 256;
inline constexpr unsigned maximum_feature_frames = 10000;

// Validate and resolve the requested per-sample frame counts.  Every bound
// (1..10000 frames per sample, 1..256 samples) is checked before any
// allocation or copy, so an oversized request is a structured error rather
// than an uncaught std::bad_alloc.
std::expected<std::vector<unsigned>, std::string> resolve_feature_counts(
    const feature_options &options, unsigned &num_samples, unsigned &max_frames);

} // namespace detail

// Informational meta.json payload for a motion_features file (format
// kimodo-motion-features-v1, spec section 9.4).
struct motion_features_meta {
    std::string prompt;
    std::uint64_t seed = 42;
    unsigned diffusion_steps = 100;
    cfg_type cfg = cfg_type::separated;
    float text_cfg_weight = 2.f;
    float constraint_cfg_weight = 2.f;
    float first_heading_angle = 0.f;
    std::string constraints_path;
    std::string constraints_sha256;
    bool include_stats = false;
    motion_stats stats;
    // Multi-prompt (segment) generation only: one prompt/frame count per
    // segment and the transition length.  Empty for single-prompt runs, which
    // keeps the single-prompt meta.json byte-identical.
    std::vector<std::string> prompts;
    std::vector<unsigned> segment_frames;
    unsigned num_transition_frames = 0;
    // Empty unless constraints were used (or the caller set it explicitly);
    // emitted in meta.json only when non-empty so baseline metadata stays
    // byte-identical for constraint-free runs.
    std::string conflict_policy;
};

// Deterministic JSON writers for the CLI and the C API: the stats object of
// spec section 9.3 and the motion-features meta.json of section 9.4.
KIMODO_API std::string motion_stats_json(const motion_stats &stats);
KIMODO_API std::string motion_features_meta_json(const motion_features &features,
                                                const motion_features_meta &meta);

// Extract one sample of a batch as a standalone motion_features value
// ([frames[sample], motion_dim]).
KIMODO_API std::expected<motion_features, std::string> motion_features_sample(
    const motion_features &features, unsigned sample);

class KIMODO_API model {
public:
    static std::expected<std::unique_ptr<model>, std::string> load(
        std::string_view motion_gguf, std::string_view text_bundle = {});

    const model_info &info() const noexcept;

    // ---- legacy single-sample API (unchanged behavior) ----
    std::expected<motion_data, std::string> generate_embedding(
        const std::array<float, embedding_width> &embedding,
        unsigned frames, unsigned steps, std::uint64_t seed,
        float text_cfg, float constraint_cfg) const;
    std::expected<motion_data, std::string> generate_text(
        std::string_view utf8_prompt, unsigned frames, unsigned steps, std::uint64_t seed,
        float text_cfg, float constraint_cfg) const;
    std::expected<motion_data, std::string> generate_text_sequence(
        std::span<const prompt_segment> segments, unsigned transition_frames,
        unsigned steps, std::uint64_t seed, float text_cfg, float constraint_cfg) const;

    // ---- batched raw-feature generation (T8) ----
    // embeddings must hold the resolved batch size; prompts may hold one
    // prompt (repeated to the batch size) or one prompt per sample.  The
    // optional condition must match the resolved batch/frames when set.
    std::expected<motion_features, std::string> generate_embedding_features(
        std::span<const std::array<float, embedding_width>> embeddings,
        const feature_options &options,
        const motion_condition *condition = nullptr) const;
    std::expected<motion_features, std::string> generate_text_features(
        std::span<const std::string> prompts, const feature_options &options,
        const motion_condition *condition = nullptr) const;

    // Build the normalized observed/mask condition for one segment from a
    // constraints JSON document (spec sections 7 and 9.4).  The condition is
    // shared across num_samples samples, like upstream
    // create_conditions_from_constraints_batched with a flat constraint list.
    std::expected<motion_condition, std::string> build_constraint_condition(
        std::string_view constraints_json, unsigned frames,
        unsigned num_samples = 1,
        constraint_conflict_policy conflict_policy =
            constraint_conflict_policy::upstream_last_wins) const;



    // Constraint-conditioned single-sample generation (spec 9.4 names).
    std::expected<motion_features, std::string> generate_embedding_with_constraints(
        const std::array<float, embedding_width> &embedding, unsigned frames,
        unsigned steps, std::uint64_t seed, float text_cfg, float constraint_cfg,
        cfg_type cfg, std::string_view constraints_json,
        float first_heading_angle,
        constraint_conflict_policy conflict_policy =
            constraint_conflict_policy::upstream_last_wins) const;
    std::expected<motion_features, std::string> generate_text_with_constraints(
        std::string_view utf8_prompt, unsigned frames, unsigned steps,
        std::uint64_t seed, float text_cfg, float constraint_cfg, cfg_type cfg,
        std::string_view constraints_json, float first_heading_angle,
        constraint_conflict_policy conflict_policy =
            constraint_conflict_policy::upstream_last_wins) const;

    // ---- multi-prompt (segment) feature generation (T8b) ----
    // Upstream Kimodo._multiprompt for one batch of independent samples.  One
    // embedding per segment (embeddings.size() == segment_frames.size()) or one
    // prompt_segment per segment; every sample shares the same prompts and
    // conditions and uses its own seeded noise.  constraints_json is the
    // full-sequence constraint document in absolute frame coordinates over
    // sum(segment_frames); it is cropped per segment with the upstream
    // crop_move(start, start+frames) (segment starts are cumulative sums of the
    // segment frame counts, transitions are synthesized and never consume user
    // frames).  The returned batch is [num_samples, sum(segment_frames), D] of
    // UNNORMALIZED features: joined length is exactly the sum of segment frames
    // (transition frames are blended into the overlap, not appended).
    //
    // Frame counts: segment_frames[i] in 2..300, 1..16 segments,
    // transition_frames in 1..60 and shorter than every following segment.
    // options.num_samples (1..256), diffusion_steps, seed, cfg, CFG weights and
    // first_heading_angle (first segment only, upstream [B] scalar semantics) are
    // honored; options.frames / frames_per_sample are ignored and
    // options.initial_noise is rejected (multi-prompt noise is drawn per
    // segment).  Empty prompts are rejected (upstream zeroes the embedding;
    // the legacy C++ path rejects them too).
    std::expected<motion_features, std::string> generate_embedding_features_sequence(
        std::span<const std::array<float, embedding_width>> embeddings,
        std::span<const unsigned> segment_frames, unsigned transition_frames,
        const feature_options &options, std::string_view constraints_json = {}) const;
    std::expected<motion_features, std::string> generate_text_features_sequence(
        std::span<const prompt_segment> segments, unsigned transition_frames,
        const feature_options &options, std::string_view constraints_json = {}) const;

    // ---- decoding / statistics ----
    std::expected<motion_stats, std::string> motion_statistics() const;
    std::expected<motion_data, std::string> decode_features(
        const motion_features &features, unsigned sample = 0) const;

    ~model();
    model(const model &) = delete;
    model &operator=(const model &) = delete;
private:
    struct impl;
    explicit model(std::unique_ptr<impl> impl);
    std::unique_ptr<impl> impl_;
};

} // namespace kimodo
