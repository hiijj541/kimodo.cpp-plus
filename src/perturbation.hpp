// SPDX-License-Identifier: Apache-2.0
// Internal diffusion perturbation / snapshot plan representation and helpers.
//
// A plan is parsed from JSON (shape independent), bound to one DDIM sampling
// loop shape (batch, frames, motion_dim), and then applied inside the loop in
// src/denoiser.cpp.  All arithmetic is plain IEEE-754 binary32 with separately
// rounded operations (this translation unit is compiled with
// -ffp-contract=off) so the semantics documented in docs/USAGE.md are exact.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <string>
#include <string_view>
#include <vector>

namespace kimodo::detail {

// Hard safety bounds for parsing hostile or accidental plans.  The JSON text
// cap matches the C API metadata limit.  File sizes are checked from metadata
// before any allocation/read, and the total payload across all noise_file
// operations is capped independently so a plan with many references cannot
// exhaust memory.  CLI/model paths that validate and then execute a plan read
// referenced files twice; both reads are bounded by these limits.
inline constexpr std::size_t maximum_perturbation_plan_bytes = 16u * 1024u * 1024u;
inline constexpr std::size_t maximum_noise_file_bytes = 64u * 1024u * 1024u;
inline constexpr std::size_t maximum_total_noise_bytes = 128u * 1024u * 1024u;
inline constexpr std::size_t maximum_perturbation_entries = 100000;
inline constexpr std::size_t maximum_snapshot_steps = 10000;

enum class perturbation_target : std::uint8_t {
    state = 0,        // x_t just before the denoiser call
    clean = 1,        // clean prediction just before ddim_step
    state_after = 2,  // x_{t-1} just after the DDIM update
};

[[nodiscard]] const char *perturbation_target_name(perturbation_target target) noexcept;

enum class perturbation_kind : std::uint8_t {
    noise_file = 0,  // additive raw F32 payload loaded from a file
    gaussian = 1,    // additive deterministic Gaussian noise from seed
    bias = 2,        // additive scalar / broadcast array
    scale = 3,       // multiplicative scalar / broadcast array
    affine = 4,      // x' = scale * x + bias (scalar / broadcast arrays)
};

[[nodiscard]] const char *perturbation_kind_name(perturbation_kind kind) noexcept;

// One parsed operation.  Parameter payloads are stored as-is: a scalar is a
// one-element vector, while an array keeps its authored length (validated by
// bind_diffusion_perturbation_plan against 1, motion_dim or batch*frames*dim).
struct perturbation_operation {
    unsigned step = 0;
    perturbation_target target = perturbation_target::state;
    perturbation_kind kind = perturbation_kind::noise_file;
    std::vector<float> scale;  // empty => absent (kind-specific default)
    std::vector<float> bias;   // empty => absent (kind-specific default)
    std::vector<float> noise;  // noise_file payload (raw F32 values)
    std::string noise_path;    // authored noise_file path (empty for other kinds)
    std::uint64_t seed = 0;    // gaussian seed
    bool has_seed = false;
};

struct perturbation_snapshot_config {
    bool enabled = false;
    std::vector<unsigned> steps;
    bool stage_state = false;
    bool stage_clean = false;
    bool stage_state_after = false;
    std::string directory;
    std::string prefix;
};

struct diffusion_perturbation_plan {
    std::vector<perturbation_operation> operations;
    perturbation_snapshot_config snapshots;

    [[nodiscard]] bool empty() const noexcept {
        return operations.empty() && !snapshots.enabled;
    }
};

// Parse and validate the JSON plan without a tensor shape.  Malformed JSON,
// duplicate object fields, unknown fields, oversized JSON, and every referenced
// noise file (existence, per-file size, aggregate payload budget, size multiple
// of four, non-emptiness and finite values) are rejected before the first large
// allocation; broadcast lengths are checked later by bind.  Plan-supplied
// paths are not sandboxed: callers must treat plans as trusted input.
std::expected<diffusion_perturbation_plan, std::string>
parse_diffusion_perturbation_plan(std::string_view json_text, unsigned steps);

// Build a plan from feature_options-style JSON plus the optional snapshot
// convenience fields (mutually exclusive with a "snapshots" plan section).
std::expected<diffusion_perturbation_plan, std::string>
build_diffusion_perturbation_plan(std::string_view json_text, unsigned steps,
                                  const std::vector<unsigned> &snapshot_steps,
                                  const std::string &snapshot_stage,
                                  const std::string &snapshot_dir);

// One operation resolved against a concrete loop shape.  Payload vectors are
// borrowed from the parsed plan (no per-bind copy): the plan must outlive the
// binding and all apply/write calls.  Broadcast payloads stay compact: length 1
// (scalar), dim (per feature) or total (full tensor).
struct bound_perturbation_operation {
    const perturbation_operation *source = nullptr;  // non-owning
    perturbation_target target = perturbation_target::state;
    perturbation_kind kind = perturbation_kind::noise_file;
    std::uint64_t seed = 0;
    bool has_seed = false;
};

struct diffusion_perturbation_binding {
    std::size_t batch = 0;
    std::size_t frames = 0;
    std::size_t dim = 0;
    std::size_t total = 0;
    // Empty when the plan has no perturbation operations; otherwise exactly
    // `steps` entries, each listing operations for that schedule step in plan
    // order.
    std::vector<std::vector<bound_perturbation_operation>> step_operations;
    perturbation_snapshot_config snapshots;
    std::string snapshot_label;

    [[nodiscard]] bool has_operations() const noexcept { return !step_operations.empty(); }
    [[nodiscard]] bool has_snapshots() const noexcept { return snapshots.enabled; }
    [[nodiscard]] bool active() const noexcept { return has_operations() || has_snapshots(); }
};

std::expected<diffusion_perturbation_binding, std::string>
bind_diffusion_perturbation_plan(const diffusion_perturbation_plan &plan,
                                 unsigned steps, std::size_t batch, std::size_t frames,
                                 std::size_t dim, std::string_view snapshot_label = {});

// Apply all operations for (step, target) to `values` in plan order.  Returns a
// structured error if any intermediate/result is non-finite.
std::expected<void, std::string>
apply_diffusion_perturbations(const diffusion_perturbation_binding &binding,
                              unsigned step, perturbation_target target, float *values,
                              std::size_t count);

// Atomically write a raw-F32 snapshot if (step, stage) is selected.  Does not
// modify `values`; a no-op when snapshots are disabled or not selected.
std::expected<void, std::string>
write_diffusion_snapshots(const diffusion_perturbation_binding &binding,
                          unsigned step, perturbation_target stage, const float *values,
                          std::size_t count);

} // namespace kimodo::detail
