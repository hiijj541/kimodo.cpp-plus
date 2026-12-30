#include <kimodo/kimodo_capi.h>
#include <kimodo/kimodo.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

struct kimodo_model {
    std::unique_ptr<kimodo::model> value;
    mutable std::mutex error_mutex;
    std::string last_error;
};
struct kimodo_motion { kimodo::motion_data value; };
// Owned C-layout view of one structured constraint warning: pointers handed to
// C callers remain valid until the owning kimodo_motion_features is freed.
struct kimodo_c_warning_storage {
    std::string code;
    std::string feature;
    std::string field;
    std::string message;
    std::string conflict_policy;
    std::vector<std::int64_t> joints;
    std::vector<std::uint64_t> constraint_indices;
    std::int64_t frame = 0;
    std::int64_t winning_constraint = 0;
    std::int64_t postprocess_winning_constraint = -1;
    bool ambiguous = false;
    bool consistent_with_postprocess = false;
};
struct kimodo_motion_features {
    kimodo::motion_features value;
    std::vector<kimodo_c_warning_storage> warnings;
};

// n2: the stable C ABI enum must mirror the single shared C++ enum
// (<kimodo/cfg_type.h>, also aliased as kimodo::detail::cfg_type) by value.
static_assert(static_cast<int>(kimodo::cfg_type::nocfg) == KIMODO_CFG_NOCFG);
static_assert(static_cast<int>(kimodo::cfg_type::regular) == KIMODO_CFG_REGULAR);
static_assert(static_cast<int>(kimodo::cfg_type::separated) == KIMODO_CFG_SEPARATED);
static_assert(sizeof(kimodo_cfg_type) == sizeof(int));
static_assert(static_cast<int>(kimodo::constraint_conflict_policy::upstream_last_wins) ==
              KIMODO_CONSTRAINT_CONFLICT_UPSTREAM_LAST_WINS);
static_assert(static_cast<int>(kimodo::constraint_conflict_policy::deterministic_priority) ==
              KIMODO_CONSTRAINT_CONFLICT_DETERMINISTIC_PRIORITY);
static_assert(sizeof(kimodo_constraint_conflict_policy) == sizeof(int));
// The _abi_v1_padding field must fill the original v1 trailing padding and
// push conflict_policy past the original size, so old-size callers are
// distinguishable from callers that supply a policy.
static_assert(offsetof(kimodo_feature_options, _abi_v1_padding) >=
              offsetof(kimodo_feature_options, first_heading_count) + sizeof(std::uint32_t));
static_assert(offsetof(kimodo_feature_options, conflict_policy) ==
              offsetof(kimodo_feature_options, _abi_v1_padding) + sizeof(std::uint32_t));
namespace {
void set_error(kimodo_model *model, char *buffer, int length, const std::string &message) noexcept {
    if (model) {
        try {
            const std::lock_guard<std::mutex> guard(model->error_mutex);
            model->last_error = message;
        } catch (...) {
            // Error reporting must never escape through the exception firewall.
        }
    }
    if (!buffer || length <= 0) return;
    const size_t n = std::min(message.size(), static_cast<size_t>(length - 1));
    std::memcpy(buffer, message.data(), n); buffer[n] = '\0';
}
void clear_error(kimodo_model *model) noexcept {
    if (!model) return;
    try {
        const std::lock_guard<std::mutex> guard(model->error_mutex);
        model->last_error.clear();
    } catch (...) {
        // Clearing is best-effort and must not abort the C ABI.
    }
}
bool valid_struct_size(uint32_t actual, size_t required) noexcept { return actual >= required; }
constexpr std::size_t kFeatureOptionsMinimumSize =
    offsetof(kimodo_feature_options, _abi_v1_padding);
constexpr std::size_t kFeatureOptionsPolicyEnd =
    offsetof(kimodo_feature_options, conflict_policy) + sizeof(kimodo_constraint_conflict_policy);
constexpr std::size_t kFeatureOptionsPerturbationEnd =
    offsetof(kimodo_feature_options, perturbation_plan_json) + sizeof(const char *);
static_assert(offsetof(kimodo_feature_options, perturbation_plan_json) >=
              kFeatureOptionsPolicyEnd);

kimodo::constraint_conflict_policy feature_options_conflict_policy(
    const kimodo_feature_options &options) noexcept {
    if (options.size < kFeatureOptionsPolicyEnd) {
        return kimodo::constraint_conflict_policy::upstream_last_wins;
    }
    int policy_kind = 0;
    std::memcpy(&policy_kind, &options.conflict_policy, sizeof(policy_kind));
    if (policy_kind < KIMODO_CONSTRAINT_CONFLICT_UPSTREAM_LAST_WINS ||
        policy_kind > KIMODO_CONSTRAINT_CONFLICT_DETERMINISTIC_PRIORITY) {
        return kimodo::constraint_conflict_policy::upstream_last_wins;
    }
    return static_cast<kimodo::constraint_conflict_policy>(policy_kind);
}

// Mirrors diffusion.cpp's per-allocation element guard.  The C API validates
// every caller-sized buffer and every CFG-expanded buffer against this limit
// before copying the first byte, so an over-budget request can never allocate
// GiB-scale scratch storage before the diffusion layer rejects it.
constexpr std::uint64_t maximum_feature_allocation_elements = std::uint64_t{1} << 28;
// smplx22 (9 + 12 * 22 features) is the smallest supported skeleton.  It gives
// a model-free lower bound for rejecting requests that exceed the allocation
// guard for every possible model handle.
constexpr std::uint64_t minimum_feature_motion_dim = 9 + 12 * 22;

std::uint32_t feature_cfg_branches(int cfg_kind) noexcept {
    switch (cfg_kind) {
        case KIMODO_CFG_NOCFG: return 1;
        case KIMODO_CFG_REGULAR: return 2;
        case KIMODO_CFG_SEPARATED: return 3;
    }
    return 3;
}

bool within_feature_allocation_limit(std::initializer_list<std::uint64_t> factors) noexcept {
    std::uint64_t product = 1;
    for (const std::uint64_t factor : factors) {
        if (factor != 0 && product > maximum_feature_allocation_elements / factor)
            return false;
        product *= factor;
    }
    return true;
}

// Checks the exact element budget of one feature request: each per-buffer
// allocation that the request reaches (including the C API copies and the
// CFG-expanded diffusion batch) and the aggregate request-owned copy budget.
// The factors mirror build_cfg_batch/reduce_cfg in diffusion.cpp.
bool feature_allocation_budget_ok(unsigned num_samples, unsigned max_frames,
                                  unsigned motion_dim, std::uint32_t branch_count,
                                  bool has_initial_noise, bool has_observed,
                                  bool has_constraints) noexcept {
    const std::uint64_t samples = num_samples;
    const std::uint64_t frames = max_frames;
    const std::uint64_t dim = motion_dim;
    const std::uint64_t branches = branch_count;
    if (!within_feature_allocation_limit({samples, frames, dim})) return false;
    // CFG motion_and_mask: [branches, samples, frames, 2, motion_dim].
    if (!within_feature_allocation_limit({2, branches, samples, frames, dim})) return false;
    // CFG prediction / reduce_cfg buffers: [branches, samples, frames, dim].
    if (!within_feature_allocation_limit({branches, samples, frames, dim})) return false;
    // CFG text condition, CFG padding mask and per-sample embeddings/masks.
    if (!within_feature_allocation_limit({branches, samples, 4096})) return false;
    if (!within_feature_allocation_limit({branches, samples, frames})) return false;
    if (!within_feature_allocation_limit({samples, 4096})) return false;
    if (!within_feature_allocation_limit({samples, frames})) return false;
    // Copies held by the request itself: the model-side noise buffer, the
    // optional initial_noise copy, observed/mask copies and the condition
    // observed/mask buffers built from constraints_json.
    std::uint64_t copy_buffers = 1;
    if (has_initial_noise) ++copy_buffers;
    if (has_observed) copy_buffers += 2;
    if (has_constraints) copy_buffers += 2;
    if (!within_feature_allocation_limit({copy_buffers, samples, frames, dim})) return false;
    return true;
}

const char *feature_budget_error() noexcept {
    return "requested feature batch dimensions exceed the supported allocation limit";
}

bool valid_options(const kimodo_generation_options *o, std::string &error) {
    if (!o || !valid_struct_size(o->size, sizeof(*o))) {
        error = "invalid kimodo_generation_options";
        return false;
    }
    if (o->frames < 1 || o->frames > kimodo::detail::maximum_feature_frames) {
        error = "frames must be in 1..10000";
        return false;
    }
    if (o->diffusion_steps < 1 || o->diffusion_steps > 1000) {
        error = "diffusion_steps must be in 1..1000";
        return false;
    }
    if (!std::isfinite(o->text_cfg_weight) || !std::isfinite(o->constraint_cfg_weight)) {
        error = "CFG weights must be finite";
        return false;
    }
    return true;
}
bool valid_feature_options(const kimodo_feature_options *o, std::string &error) {
    if (!o || o->size < kFeatureOptionsMinimumSize) {
        error = "invalid kimodo_feature_options";
        return false;
    }
    int cfg_kind = 0;
    std::memcpy(&cfg_kind, &o->cfg_type, sizeof(cfg_kind));
    if (cfg_kind < KIMODO_CFG_NOCFG || cfg_kind > KIMODO_CFG_SEPARATED) {
        error = "invalid kimodo_feature_options cfg_type";
        return false;
    }
    if (o->size >= kFeatureOptionsPolicyEnd) {
        int policy_kind = 0;
        std::memcpy(&policy_kind, &o->conflict_policy, sizeof(policy_kind));
        if (policy_kind < KIMODO_CONSTRAINT_CONFLICT_UPSTREAM_LAST_WINS ||
            policy_kind > KIMODO_CONSTRAINT_CONFLICT_DETERMINISTIC_PRIORITY) {
            error = "invalid kimodo_feature_options conflict_policy";
            return false;
        }
    }
    if ((o->num_frames == nullptr) != (o->num_frames_count == 0)) {
        error = "num_frames and num_frames_count must be supplied together";
        return false;
    }
    if ((o->observed == nullptr) != (o->observed_mask == nullptr)) {
        error = "observed and observed_mask must be supplied together";
        return false;
    }
    if (o->observed != nullptr && o->condition_values == 0) {
        error = "condition_values must be positive when observed is supplied";
        return false;
    }
    if ((o->first_heading == nullptr) != (o->first_heading_count == 0)) {
        error = "first_heading and first_heading_count must be supplied together";
        return false;
    }
    if ((o->initial_noise == nullptr) != (o->initial_noise_values == 0)) {
        error = "initial_noise and initial_noise_values must be supplied together";
        return false;
    }
    if (o->observed == nullptr && o->condition_values != 0) {
        error = "condition_values requires observed and observed_mask";
        return false;
    }
    if (o->first_heading != nullptr && o->has_first_heading_angle != 0) {
        error = "first_heading and has_first_heading_angle are mutually exclusive";
        return false;
    }
    if (o->constraints_json != nullptr && std::strlen(o->constraints_json) > 16u * 1024u * 1024u) {
        error = "constraints_json exceeds the metadata safety limit";
        return false;
    }
    if (o->size >= kFeatureOptionsPerturbationEnd && o->perturbation_plan_json != nullptr &&
        std::strlen(o->perturbation_plan_json) > 16u * 1024u * 1024u) {
        error = "perturbation_plan_json exceeds the metadata safety limit";
        return false;
    }
    if (o->num_samples > kimodo::detail::maximum_feature_samples) {
        error = "num_samples must be in 1..256";
        return false;
    }
    if (o->num_frames != nullptr) {
        if (o->num_frames_count > kimodo::detail::maximum_feature_samples) {
            error = "num_frames_count must be in 1..256";
            return false;
        }
        for (std::uint32_t index = 0; index < o->num_frames_count; ++index) {
            if (o->num_frames[index] < 1 ||
                o->num_frames[index] > kimodo::detail::maximum_feature_frames) {
                error = "frames must be in 1..10000";
                return false;
            }
        }
    } else if (o->frames < 1 || o->frames > kimodo::detail::maximum_feature_frames) {
        error = "frames must be in 1..10000";
        return false;
    }
    if (o->first_heading != nullptr &&
        o->first_heading_count > kimodo::detail::maximum_feature_samples) {
        error = "first_heading_count must be in 1..256";
        return false;
    }
    // Conservative model-free pre-check: the actual motion_dim is at least
    // smplx22's 273 features, so a request that already exceeds the element
    // guard for that minimum dimension is rejected before looking at the
    // model handle or copying any caller buffer.  translate_feature_options
    // repeats the check with the exact motion_dim once the model is known.
    unsigned samples = 0, max_frames = 0;
    if (o->num_frames != nullptr) {
        samples = o->num_frames_count;
        for (std::uint32_t index = 0; index < o->num_frames_count; ++index)
            max_frames = std::max(max_frames, o->num_frames[index]);
    } else {
        samples = o->num_samples == 0 ? 1u : o->num_samples;
        max_frames = o->frames;
    }
    const bool has_constraints =
        o->constraints_json != nullptr && o->constraints_json[0] != '\0';
    if (!feature_allocation_budget_ok(
            samples, max_frames, static_cast<unsigned>(minimum_feature_motion_dim),
            feature_cfg_branches(cfg_kind), o->initial_noise != nullptr,
            o->observed != nullptr, has_constraints)) {
        error = feature_budget_error();
        return false;
    }
    return true;
}
// Resolve the uniform frame count used by the constraint JSON path (upstream
// shares one condition tensor across the batch).
bool uniform_frames(const kimodo_feature_options &o, std::uint32_t &frames,
                    std::uint32_t &num_samples, std::string &error) {
    if (o.num_frames != nullptr) {
        if (o.num_frames_count == 0) { error = "num_frames is empty"; return false; }
        frames = o.num_frames[0];
        for (std::uint32_t i = 1; i < o.num_frames_count; ++i)
            if (o.num_frames[i] != frames) {
                error = "constraints_json requires one shared frame count per batch "
                        "(resample or split the batch instead)";
                return false;
            }
        num_samples = o.num_frames_count;
        return true;
    }
    frames = o.frames;
    num_samples = o.num_samples == 0 ? 1u : o.num_samples;
    return true;
}
// One shared translation of kimodo_feature_options into the C++ feature
// request (plus the optional externally built condition and the effective
// sample count).  Both generated-batch entry points previously carried their
// own copy of this mapping and had already diverged (the embedding path only
// ever forwarded a single embedding), so the two paths now share it.
struct translated_feature_request {
    kimodo::feature_options options;
    kimodo::motion_condition condition;
    bool has_condition = false;
    bool has_constraints = false;
    std::uint32_t batch = 1;
};

std::expected<translated_feature_request, std::string> translate_feature_options(
    const kimodo_feature_options &o, unsigned motion_dim) {
    translated_feature_request request;
    kimodo::feature_options &options = request.options;
    options.frames = o.frames;
    options.num_samples = o.num_samples == 0 ? 1u : o.num_samples;
    if (o.num_frames != nullptr)
        options.frames_per_sample.assign(o.num_frames, o.num_frames + o.num_frames_count);
    options.diffusion_steps = o.diffusion_steps;
    options.seed = o.seed;
    int cfg_kind = 0;
    std::memcpy(&cfg_kind, &o.cfg_type, sizeof(cfg_kind));
    options.cfg = static_cast<kimodo::cfg_type>(cfg_kind);
    options.text_cfg_weight = o.text_cfg_weight;
    options.constraint_cfg_weight = o.constraint_cfg_weight;
    options.has_first_heading_angle = o.has_first_heading_angle != 0;
    options.first_heading_angle = o.first_heading_angle;
    options.conflict_policy = feature_options_conflict_policy(o);
    if (o.size >= kFeatureOptionsPerturbationEnd && o.perturbation_plan_json != nullptr &&
        o.perturbation_plan_json[0] != '\0')
        options.perturbation_plan_json = o.perturbation_plan_json;

    // Resolve the batch and per-sample frame extents with the shared helper
    // before any caller-sized array is copied, so every optional buffer can be
    // checked against the exact expected element count first.
    unsigned resolved_samples = 0;
    unsigned resolved_max_frames = 0;
    auto counts =
        kimodo::detail::resolve_feature_counts(options, resolved_samples, resolved_max_frames);
    if (!counts) return std::unexpected(counts.error());
    request.batch = resolved_samples;
    const bool has_constraints =
        o.constraints_json != nullptr && o.constraints_json[0] != '\0';
    request.has_constraints = has_constraints;
    // Exact budget validation with the loaded model's motion_dim happens
    // before any caller-sized copy (and before constraints_json is parsed).
    if (!feature_allocation_budget_ok(
            resolved_samples, resolved_max_frames, motion_dim,
            feature_cfg_branches(cfg_kind), o.initial_noise != nullptr,
            o.observed != nullptr, has_constraints))
        return std::unexpected(feature_budget_error());
    const std::uint64_t expected_feature_values =
        static_cast<std::uint64_t>(resolved_samples) * resolved_max_frames * motion_dim;

    // Validate every caller-sized input and option combination before copying
    // any of them, so an invalid request cannot allocate a large buffer first.
    if (o.initial_noise != nullptr && o.initial_noise_values != expected_feature_values)
        return std::unexpected(
            "initial_noise_values must equal num_samples * max_frames * motion_dim (" +
            std::to_string(expected_feature_values) + ")");
    if (o.observed != nullptr) {
        if (has_constraints)
            return std::unexpected("supply either constraints_json or observed/mask, not both");
        if (o.condition_values != expected_feature_values)
            return std::unexpected(
                "condition_values must equal num_samples * max_frames * motion_dim (" +
                std::to_string(expected_feature_values) + ")");
    }
    // Per-sample first heading is independent of observed/mask: the model
    // consumes motion_condition.first_heading on its own.  Always copy it, and
    // merge it into the constraint-built condition in apply_constraint_options;
    // dropping it silently used to train the initial heading on scalar 0.
    if (o.first_heading != nullptr && o.first_heading_count != resolved_samples)
        return std::unexpected("first_heading_count must equal the resolved sample count (" +
                               std::to_string(resolved_samples) + ")");
    if (has_constraints) {
        // Reject a non-uniform per-sample frame list before any large copy;
        // apply_constraint_options would otherwise build the condition only
        // after translate_feature_options had already copied the inputs.
        std::uint32_t uniform_frames_value = 0, uniform_samples = 0;
        std::string uniform_error;
        if (!uniform_frames(o, uniform_frames_value, uniform_samples, uniform_error))
            return std::unexpected(uniform_error);
    }

    if (o.initial_noise != nullptr)
        options.initial_noise.assign(o.initial_noise, o.initial_noise + o.initial_noise_values);
    if (o.observed != nullptr) {
        request.condition.observed.assign(o.observed, o.observed + o.condition_values);
        request.condition.mask.assign(o.observed_mask, o.observed_mask + o.condition_values);
        request.has_condition = true;
    }
    if (o.first_heading != nullptr)
        request.condition.first_heading.assign(o.first_heading, o.first_heading + o.first_heading_count);
    if (o.num_frames != nullptr && !has_constraints)
        request.condition.frames.assign(o.num_frames, o.num_frames + o.num_frames_count);
    if (request.condition.first_heading.size() > 0 || request.condition.frames.size() > 0)
        request.has_condition = true;
    return request;
}

// Build the constraint-JSON condition and rewrite the options to the single
// shared batch/frame pair.  build_constraint_condition repeats one condition
// across the samples, so uniform_frames rejects a per-sample frame list with
// an actionable error.
std::expected<kimodo::motion_condition, std::string> apply_constraint_options(
    kimodo::model &model, const kimodo_feature_options &o,
    translated_feature_request &request) {
    std::uint32_t frames = 0, num_samples = 0;
    std::string error;
    if (!uniform_frames(o, frames, num_samples, error)) return std::unexpected(error);
    auto built = model.build_constraint_condition(o.constraints_json, frames, num_samples,
                                                  request.options.conflict_policy);
    if (!built) return std::unexpected(built.error());
    // The constraint build only fills observed/mask.  A caller-supplied
    // per-sample first heading is an independent conditioning input, so merge
    // it here instead of ignoring it on this path.
    if (o.first_heading != nullptr)
        built->first_heading.assign(o.first_heading, o.first_heading + o.first_heading_count);
    request.options.frames = frames;
    request.options.num_samples = num_samples;
    request.options.frames_per_sample.clear();
    return std::move(*built);
}
kimodo_motion_features *finish_features(
    kimodo_model *m, std::expected<kimodo::motion_features, std::string> generated,
    char *err, int len) {
    if (!generated) { set_error(m, err, len, generated.error()); return nullptr; }
    clear_error(m);
    auto *handle = new kimodo_motion_features{std::move(*generated), {}};
    handle->warnings.reserve(handle->value.constraint_warnings.size());
    for (const kimodo::constraint_warning &warning : handle->value.constraint_warnings) {
        kimodo_c_warning_storage stored;
        stored.code = warning.code;
        stored.feature = warning.feature;
        stored.field = warning.field;
        stored.message = warning.message;
        stored.conflict_policy = warning.conflict_policy;
        stored.joints = warning.joints;
        stored.constraint_indices.assign(warning.constraint_indices.begin(),
                                         warning.constraint_indices.end());
        stored.frame = warning.frame;
        stored.winning_constraint = static_cast<std::int64_t>(warning.winning_constraint);
        stored.postprocess_winning_constraint = warning.postprocess_winning_constraint;
        stored.ambiguous = warning.ambiguous;
        stored.consistent_with_postprocess = warning.consistent_with_postprocess;
        handle->warnings.push_back(std::move(stored));
    }
    return handle;
}
} // namespace
extern "C" {
int kimodo_abi_version(void) { return KIMODO_CAPI_ABI_VERSION; }
kimodo_model *kimodo_model_load(const char *motion, const char *text, const char *adapter, const kimodo_runtime_options *options, char *err, int err_len) {
    try {
        if (!motion || !*motion) { set_error(nullptr, err, err_len, "motion_gguf is required"); return nullptr; }
        if (options && !valid_struct_size(options->size, sizeof(*options))) {
            set_error(nullptr, err, err_len, "invalid kimodo_runtime_options");
            return nullptr;
        }
        if (options) {
            if (options->threads != 0) {
                set_error(nullptr, err, err_len,
                          "kimodo_runtime_options.threads is not implemented in ABI v1 "
                          "(use the KIMODO_THREADS environment variable)");
                return nullptr;
            }
            if (options->device != KIMODO_DEVICE_AUTO) {
                set_error(nullptr, err, err_len,
                          "kimodo_runtime_options.device is not implemented in ABI v1 "
                          "(select a backend with KIMODO_BACKEND=cpu or the build configuration)");
                return nullptr;
            }
            if (options->backend_dir != nullptr && options->backend_dir[0] != '\0') {
                set_error(nullptr, err, err_len,
                          "kimodo_runtime_options.backend_dir is not implemented in ABI v1 "
                          "(backends are registered statically at build time)");
                return nullptr;
            }
        }
        if (adapter && *adapter) { set_error(nullptr, err, err_len, "separate text adapters are unsupported; convert a merged native text bundle"); return nullptr; }
        auto loaded = kimodo::model::load(motion, text ? text : "");
        if (!loaded) { set_error(nullptr, err, err_len, loaded.error()); return nullptr; }
        return new kimodo_model{std::move(*loaded), {}, {}};
    } catch (const std::exception &e) { set_error(nullptr, err, err_len, e.what()); return nullptr; }
    catch (...) { set_error(nullptr, err, err_len, "unknown C++ exception"); return nullptr; }
}
void kimodo_model_free(kimodo_model *m) { delete m; }
const char *kimodo_model_last_error(const kimodo_model *m) {
    if (!m) return "invalid model";
    static thread_local std::string error_copy;
    try {
        const std::lock_guard<std::mutex> guard(m->error_mutex);
        error_copy = m->last_error;
    } catch (...) {
        return "error unavailable";
    }
    return error_copy.c_str();
}
kimodo_motion *kimodo_generate(kimodo_model *m, const char *prompt, const kimodo_generation_options *o, char *err, int len) {
    try {
        std::string error;
        if (!m || !m->value) { set_error(m, err, len, "invalid model"); return nullptr; }
        if (!prompt) { set_error(m, err, len, "UTF-8 prompt is required"); return nullptr; }
        if (!valid_options(o, error)) { set_error(m, err, len, error); return nullptr; }
        auto generated = m->value->generate_text(prompt, o->frames, o->diffusion_steps, o->seed, o->text_cfg_weight, o->constraint_cfg_weight);
        if (!generated) { set_error(m, err, len, generated.error()); return nullptr; }
        clear_error(m); return new kimodo_motion{std::move(*generated)};
    } catch (const std::exception &x) { set_error(m, err, len, x.what()); return nullptr; }
    catch (...) { set_error(m, err, len, "unknown C++ exception"); return nullptr; }
}
kimodo_motion *kimodo_generate_embedding(kimodo_model *m, const kimodo_embedding *e, const kimodo_generation_options *o, char *err, int len) {
    try {
        std::string error;
        if (!m || !m->value) { set_error(m, err, len, "invalid model"); return nullptr; }
        if (!e || !e->data || e->values != kimodo::embedding_width) { set_error(m, err, len, "embedding must contain exactly 4096 values"); return nullptr; }
        if (!valid_options(o, error)) { set_error(m, err, len, error); return nullptr; }
        std::array<float, kimodo::embedding_width> values;
        std::copy_n(e->data, values.size(), values.data());
        auto generated = m->value->generate_embedding(values, o->frames, o->diffusion_steps, o->seed, o->text_cfg_weight, o->constraint_cfg_weight);
        if (!generated) { set_error(m, err, len, generated.error()); return nullptr; }
        clear_error(m); return new kimodo_motion{std::move(*generated)};
    } catch (const std::exception &x) { set_error(m, err, len, x.what()); return nullptr; }
    catch (...) { set_error(m, err, len, "unknown C++ exception"); return nullptr; }
}
void kimodo_motion_free(kimodo_motion *m) { delete m; }
int kimodo_motion_frames(const kimodo_motion *m) { return m ? static_cast<int>(m->value.frames) : 0; }
int kimodo_motion_joints(const kimodo_motion *m) { return m ? static_cast<int>(m->value.joints) : 0; }
const float *kimodo_motion_local_rotations_xyzw(const kimodo_motion *m) { return m && !m->value.local_rotations_xyzw.empty() ? m->value.local_rotations_xyzw.data() : nullptr; }
const float *kimodo_motion_root_positions(const kimodo_motion *m) { return m && !m->value.root_positions.empty() ? m->value.root_positions.data() : nullptr; }

/* ---- T8 additive feature API ---- */
const char *kimodo_cfg_type_name(kimodo_cfg_type type) {
    int cfg_kind = 0;
    std::memcpy(&cfg_kind, &type, sizeof(cfg_kind));
    switch (cfg_kind) {
        case KIMODO_CFG_NOCFG: return kimodo::cfg_type_name(kimodo::cfg_type::nocfg);
        case KIMODO_CFG_REGULAR: return kimodo::cfg_type_name(kimodo::cfg_type::regular);
        case KIMODO_CFG_SEPARATED: return kimodo::cfg_type_name(kimodo::cfg_type::separated);
    }
    return "separated";
}
int kimodo_cfg_type_parse(const char *name) {
    if (!name) return -1;
    try {
        const auto parsed = kimodo::parse_cfg_type(name);
        if (!parsed) return -1;
        return static_cast<int>(*parsed);
    } catch (...) {
        return -1;
    }
}
kimodo_motion_features *kimodo_generate_features(kimodo_model *m, const kimodo_embedding *e, const kimodo_feature_options *o, char *err, int len) {
    try {
        std::string error;
        if (!valid_feature_options(o, error)) { set_error(m, err, len, error); return nullptr; }
        if (!e || !e->data || e->values != kimodo::embedding_width) { set_error(m, err, len, "embedding must contain exactly 4096 values"); return nullptr; }
        if (!m || !m->value) { set_error(m, err, len, "invalid model"); return nullptr; }
        auto request = translate_feature_options(*o, m->value->info().motion_dim);
        if (!request) { set_error(m, err, len, request.error()); return nullptr; }
        // M2: the C struct lends ONE embedding; the documented semantics are
        // "shared by every sample", so replicate it to the resolved batch.
        std::vector<std::array<float, kimodo::embedding_width>> embeddings(
            request->batch, std::array<float, kimodo::embedding_width>{});
        std::copy_n(e->data, kimodo::embedding_width, embeddings.front().data());
        std::fill(embeddings.begin(), embeddings.end(), embeddings.front());
        if (request->has_constraints) {
            auto condition = apply_constraint_options(*m->value, *o, *request);
            if (!condition) { set_error(m, err, len, condition.error()); return nullptr; }
            return finish_features(m, m->value->generate_embedding_features(
                                               embeddings, request->options, &*condition),
                                   err, len);
        }
        return finish_features(m, m->value->generate_embedding_features(
                                           embeddings, request->options,
                                           request->has_condition ? &request->condition : nullptr),
                               err, len);
    } catch (const std::exception &x) { set_error(m, err, len, x.what()); return nullptr; }
    catch (...) { set_error(m, err, len, "unknown C++ exception"); return nullptr; }
}
kimodo_motion_features *kimodo_generate_text_features(kimodo_model *m, const char *prompt, const kimodo_feature_options *o, char *err, int len) {
    try {
        std::string error;
        if (!valid_feature_options(o, error)) { set_error(m, err, len, error); return nullptr; }
        if (!prompt) { set_error(m, err, len, "UTF-8 prompt is required"); return nullptr; }
        if (!m || !m->value) { set_error(m, err, len, "invalid model"); return nullptr; }
        auto request = translate_feature_options(*o, m->value->info().motion_dim);
        if (!request) { set_error(m, err, len, request.error()); return nullptr; }
        const std::string prompts[] = {std::string(prompt)};
        if (request->has_constraints) {
            auto condition = apply_constraint_options(*m->value, *o, *request);
            if (!condition) { set_error(m, err, len, condition.error()); return nullptr; }
            return finish_features(m, m->value->generate_text_features(
                                               prompts, request->options, &*condition),
                                   err, len);
        }
        return finish_features(m, m->value->generate_text_features(
                                           prompts, request->options,
                                           request->has_condition ? &request->condition : nullptr),
                               err, len);
    } catch (const std::exception &x) { set_error(m, err, len, x.what()); return nullptr; }
    catch (...) { set_error(m, err, len, "unknown C++ exception"); return nullptr; }
}
kimodo_motion_features *kimodo_generate_constraints(kimodo_model *m, const kimodo_embedding *e, const kimodo_feature_options *o, char *err, int len) {
    try {
        // m2: validate the caller's struct size before touching any pointer
        // fields (a wrong-size struct must report "invalid
        // kimodo_feature_options", not a bogus constraints_json error or a bad
        // dereference), then require the constraint document.
        std::string error;
        if (!valid_feature_options(o, error)) { set_error(m, err, len, error); return nullptr; }
        if (o->constraints_json == nullptr || o->constraints_json[0] == '\0') {
            set_error(m, err, len, "kimodo_generate_constraints requires options->constraints_json");
            return nullptr;
        }
        return kimodo_generate_features(m, e, o, err, len);
    } catch (const std::exception &x) { set_error(m, err, len, x.what()); return nullptr; }
    catch (...) { set_error(m, err, len, "unknown C++ exception"); return nullptr; }
}
void kimodo_motion_features_free(kimodo_motion_features *features) { delete features; }
int kimodo_motion_features_num_samples(const kimodo_motion_features *f) { return f ? static_cast<int>(f->value.num_samples) : 0; }
int kimodo_motion_features_frames(const kimodo_motion_features *f) {
    // Header contract: frames() is the FIRST sample's valid frame count.
    // max_frames() is the padded batch extent and sample_frames(i) is the
    // per-sample valid count (kimodo_capi.h).
    return f && !f->value.frames.empty() ? static_cast<int>(f->value.frames.front()) : 0;
}
int kimodo_motion_features_max_frames(const kimodo_motion_features *f) { return f ? static_cast<int>(f->value.max_frames) : 0; }
int kimodo_motion_features_motion_dim(const kimodo_motion_features *f) { return f ? static_cast<int>(f->value.motion_dim) : 0; }
int kimodo_motion_features_sample_frames(const kimodo_motion_features *f, int sample) {
    if (!f || sample < 0 || static_cast<unsigned>(sample) >= f->value.frames.size()) return -1;
    return static_cast<int>(f->value.frames[static_cast<unsigned>(sample)]);
}
const float *kimodo_motion_features_data(const kimodo_motion_features *f) { return f && !f->value.data.empty() ? f->value.data.data() : nullptr; }
kimodo_motion *kimodo_motion_from_features(kimodo_model *m, const kimodo_motion_features *f, std::uint32_t sample, char *err, int len) {
    try {
        if (!m || !m->value) { set_error(m, err, len, "invalid model"); return nullptr; }
        if (!f) { set_error(m, err, len, "invalid motion features"); return nullptr; }
        auto decoded = m->value->decode_features(f->value, sample);
        if (!decoded) { set_error(m, err, len, decoded.error()); return nullptr; }
        clear_error(m);
        return new kimodo_motion{std::move(*decoded)};
    } catch (const std::exception &x) { set_error(m, err, len, x.what()); return nullptr; }
    catch (...) { set_error(m, err, len, "unknown C++ exception"); return nullptr; }
}
int kimodo_model_motion_dim(const kimodo_model *m) { return m && m->value ? static_cast<int>(m->value->info().motion_dim) : 0; }
int kimodo_model_joints(const kimodo_model *m) { return m && m->value ? static_cast<int>(m->value->info().joints) : 0; }
const char *kimodo_model_skeleton(const kimodo_model *m) { return m && m->value ? m->value->info().skeleton.c_str() : nullptr; }
const char *kimodo_constraint_conflict_policy_name(kimodo_constraint_conflict_policy policy) {
    int policy_kind = 0;
    std::memcpy(&policy_kind, &policy, sizeof(policy_kind));
    switch (policy_kind) {
        case KIMODO_CONSTRAINT_CONFLICT_UPSTREAM_LAST_WINS:
            return kimodo::constraint_conflict_policy_name(
                kimodo::constraint_conflict_policy::upstream_last_wins);
        case KIMODO_CONSTRAINT_CONFLICT_DETERMINISTIC_PRIORITY:
            return kimodo::constraint_conflict_policy_name(
                kimodo::constraint_conflict_policy::deterministic_priority);
    }
    return "invalid";
}
int kimodo_constraint_conflict_policy_parse(const char *name) {
    if (!name) return -1;
    try {
        const auto parsed = kimodo::parse_constraint_conflict_policy(name);
        if (!parsed) return -1;
        return static_cast<int>(*parsed);
    } catch (...) {
        return -1;
    }
}
int kimodo_motion_features_constraint_warning_count(const kimodo_motion_features *features) {
    return features ? static_cast<int>(features->warnings.size()) : 0;
}
int kimodo_motion_features_constraint_warning(const kimodo_motion_features *features, int index,
                                              kimodo_constraint_warning *warning) {
    if (!features || !warning || index < 0 ||
        static_cast<std::size_t>(index) >= features->warnings.size() ||
        warning->size < sizeof(kimodo_constraint_warning)) {
        return -1;
    }
    const kimodo_c_warning_storage &stored = features->warnings[static_cast<std::size_t>(index)];
    warning->code = stored.code.c_str();
    warning->feature = stored.feature.c_str();
    warning->field = stored.field.c_str();
    warning->frame = stored.frame;
    warning->winning_constraint = stored.winning_constraint;
    warning->postprocess_winning_constraint = stored.postprocess_winning_constraint;
    warning->joints = stored.joints.empty() ? nullptr : stored.joints.data();
    warning->joint_count = static_cast<uint32_t>(stored.joints.size());
    warning->constraint_indices =
        stored.constraint_indices.empty() ? nullptr : stored.constraint_indices.data();
    warning->constraint_count = static_cast<uint32_t>(stored.constraint_indices.size());
    warning->message = stored.message.c_str();
    warning->conflict_policy = stored.conflict_policy.c_str();
    warning->ambiguous = stored.ambiguous ? 1U : 0U;
    warning->consistent_with_postprocess = stored.consistent_with_postprocess ? 1U : 0U;
    return 0;
}
int kimodo_motion_features_conflict_policy(const kimodo_motion_features *features) {
    if (!features) return -1;
    return static_cast<int>(features->value.conflict_policy);
}
}
