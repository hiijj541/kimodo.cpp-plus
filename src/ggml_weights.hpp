#pragma once

#include <array>
#include <cstddef>
#include <expected>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

struct ggml_context;
struct gguf_context;
struct ggml_backend;
struct ggml_backend_buffer;
struct ggml_gallocr;
struct ggml_tensor;

namespace kimodo::detail {

struct motion_graph_cache;

// Kimodo's reference motion model is F32.  Current GGML Vulkan
// cooperative-matrix/F16 paths down-convert F32 inputs and break parity, so
// these process-wide GGML switches are a policy requirement rather than
// per-model state.  GGML reads them when the shared Vulkan device/pipelines are
// created; the helpers are exposed separately from inference so callers and
// tests can verify the policy without mutating the environment lazily.
struct backend_environment_default {
    const char *name;
    const char *value;
};

inline constexpr std::array<backend_environment_default, 3>
    vulkan_f32_parity_environment_defaults{{
        {"GGML_VK_DISABLE_COOPMAT", "1"},
        {"GGML_VK_DISABLE_COOPMAT2", "1"},
        {"GGML_VK_DISABLE_F16", "1"},
    }};

// Applies the defaults whose names are absent (`lookup` returns null).  Caller
// supplied values (including empty strings) are preserved, matching
// setenv(name, value, 0).  Returns the number of defaults applied.
template <class Lookup, class SetDefault>
std::size_t apply_backend_environment_defaults(Lookup &&lookup,
                                               SetDefault &&set_default) {
    std::size_t applied = 0;
    for (const auto &entry : vulkan_f32_parity_environment_defaults) {
        if (lookup(entry.name) == nullptr) {
            set_default(entry.name, entry.value);
            ++applied;
        }
    }
    return applied;
}

// Applies the F32-parity Vulkan defaults exactly once, before any GGML backend
// is created.  It is thread-safe, idempotent and a no-op when Vulkan is not
// compiled in or KIMODO_BACKEND=cpu.  Inference paths never mutate the
// process environment.
void configure_backend_environment() noexcept;

// Owns a CPU-resident, F32 GGUF tensor set.  Loading is deliberately separate
// from model-header validation so hostile files never reach a backend before
// the checked parser has accepted their Kimodo metadata and tensor directory.
class ggml_motion_weights {
public:
    static std::expected<std::unique_ptr<ggml_motion_weights>, std::string> load(std::string_view path);
    ~ggml_motion_weights();
    ggml_motion_weights(const ggml_motion_weights &) = delete;
    ggml_motion_weights &operator=(const ggml_motion_weights &) = delete;

    ggml_tensor *tensor(std::string_view name) const;
    std::expected<std::vector<float>, std::string> f32_values(std::string_view name) const;
    ggml_backend *backend() const noexcept { return backend_; }
    ggml_gallocr *allocator() const noexcept { return allocator_; }
    motion_graph_cache *graph_cache() const noexcept;
    void graph_cache(std::unique_ptr<motion_graph_cache> cache) const noexcept;
    std::string_view skeleton_key() const noexcept { return skeleton_; }
    std::size_t motion_dim() const noexcept { return motion_dim_; }
    std::size_t body_dim() const noexcept { return body_dim_; }

private:
    ggml_motion_weights() = default;
    ggml_context *context_ = nullptr;
    gguf_context *gguf_ = nullptr;
    ggml_backend *backend_ = nullptr;
    ggml_backend_buffer *buffer_ = nullptr;
    ggml_gallocr *allocator_ = nullptr;
    mutable std::unique_ptr<motion_graph_cache> graph_cache_;
    mutable std::unordered_map<std::string, std::vector<float>> host_f32_cache_;
    std::string skeleton_;
    std::size_t motion_dim_ = 0;
    std::size_t body_dim_ = 0;
};

} // namespace kimodo::detail
