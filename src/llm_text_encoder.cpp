// Attention layout is independently implemented with llama.cpp
// src/llama-graph.cpp at 78ec4c378031811671d1c76a067acbee4f4c56ce as a
// reference. No llama.cpp source is copied.
#include "llm_text_encoder.hpp"
#include "embedding_cache.hpp"
#include "llm_tokenizer.hpp"
#include "profile.hpp"

#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>
#include <ggml-vulkan.h>
#include <gguf.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace kimodo::detail {
namespace {
constexpr int64_t hidden = 4096, heads = 32, kv_heads = 8, head_dim = 128;

bool use_vulkan() {
    const char *choice = std::getenv("KIMODO_BACKEND");
    return !choice || std::string_view(choice) != "cpu";
}

int layer_chunk_size() {
    constexpr int fallback = 8;
    const char *value = std::getenv("KIMODO_TEXT_LAYER_CHUNK");
    if (!value) return fallback;
    int parsed = 0;
    const auto [end, error] = std::from_chars(value, value + std::strlen(value), parsed);
    if (error != std::errc{} || *end != '\0' || parsed < 1 || parsed > 32)
        throw std::runtime_error("KIMODO_TEXT_LAYER_CHUNK must be in 1..32");
    return parsed;
}

uintmax_t resident_limit_bytes() {
    const char *value = std::getenv("KIMODO_TEXT_RESIDENT_LIMIT_MIB");
    if (!value) return std::numeric_limits<uintmax_t>::max();
    uintmax_t parsed = 0;
    const auto [end, error] = std::from_chars(value, value + std::strlen(value), parsed);
    if (error != std::errc{} || *end != '\0' || parsed == 0 ||
        parsed > std::numeric_limits<uintmax_t>::max() / (1024U * 1024U))
        throw std::runtime_error("KIMODO_TEXT_RESIDENT_LIMIT_MIB must be a positive integer");
    return parsed * 1024U * 1024U;
}

bool packed_lora_enabled() noexcept {
    const char *value = std::getenv("KIMODO_TEXT_PACKED_LORA");
    return !value || std::string_view(value) != "0";
}

std::string env_or_unset(const char * name) {
    const char * value = std::getenv(name);
    return value ? std::string(value) : std::string("<unset>");
}

std::string text_encoder_arch_identity() {
#if defined(__aarch64__)
    return "aarch64";
#elif defined(__x86_64__)
    return "x86_64";
#elif defined(__arm__)
    return "arm";
#elif defined(__riscv)
    return "riscv";
#else
    return "unknown";
#endif
}

std::string text_encoder_cpu_feature_identity() {
    std::array<char, 256> buffer{};
    const int written = std::snprintf(buffer.data(), buffer.size(),
        "sse3=%d,ssse3=%d,avx=%d,avx_vnni=%d,avx2=%d,bmi2=%d,f16c=%d,fma=%d,"
        "avx512=%d,avx512_vbmi=%d,avx512_vnni=%d,avx512_bf16=%d,amx_int8=%d,"
        "neon=%d,arm_fma=%d,fp16_va=%d,dotprod=%d,matmul_int8=%d,sve=%d,sve_cnt=%d,"
        "sme=%d,sme2=%d,riscv_v=%d,rvv_vlen=%d,vsx=%d,vxe=%d,wasm=%d,llamafile=%d",
        ggml_cpu_has_sse3(), ggml_cpu_has_ssse3(), ggml_cpu_has_avx(),
        ggml_cpu_has_avx_vnni(), ggml_cpu_has_avx2(), ggml_cpu_has_bmi2(),
        ggml_cpu_has_f16c(), ggml_cpu_has_fma(), ggml_cpu_has_avx512(),
        ggml_cpu_has_avx512_vbmi(), ggml_cpu_has_avx512_vnni(),
        ggml_cpu_has_avx512_bf16(), ggml_cpu_has_amx_int8(),
        ggml_cpu_has_neon(), ggml_cpu_has_arm_fma(), ggml_cpu_has_fp16_va(),
        ggml_cpu_has_dotprod(), ggml_cpu_has_matmul_int8(), ggml_cpu_has_sve(),
        ggml_cpu_get_sve_cnt(), ggml_cpu_has_sme(), ggml_cpu_has_sme2(),
        ggml_cpu_has_riscv_v(), ggml_cpu_get_rvv_vlen(), ggml_cpu_has_vsx(),
        ggml_cpu_has_vxe(), ggml_cpu_has_wasm_simd(), ggml_cpu_has_llamafile());
    if (written <= 0 || static_cast<std::size_t>(written) >= buffer.size())
        return "cpu_features_overflow";
    return buffer.data();
}

#if defined(KIMODO_HAVE_GGML_VULKAN)
std::string text_encoder_vulkan_device_identity() {
    std::array<char, 256> description{};
    ggml_backend_vk_get_device_description(0, description.data(), description.size());
    return std::string(description.data());
}
#endif

int cpu_thread_count() noexcept {
    unsigned threads = std::max(1U, std::thread::hardware_concurrency());
    if (const char *value = std::getenv("KIMODO_THREADS")) {
        char *end = nullptr;
        errno = 0;
        const long requested = std::strtol(value, &end, 10);
        if (errno == 0 && end != value && *end == '\0' && requested > 0 &&
            requested <= std::numeric_limits<int>::max())
            threads = static_cast<unsigned>(requested);
    }
    return static_cast<int>(std::min<unsigned>(threads, std::numeric_limits<int>::max()));
}

struct component {
    ggml_context *ctx = nullptr;
    gguf_context *file = nullptr;
    ggml_backend_buffer_t weights = nullptr;
    ~component() {
        if (weights) ggml_backend_buffer_free(weights);
        if (file) gguf_free(file);
        if (ctx) ggml_free(ctx);
    }
    ggml_tensor *tensor(const char *name) const { return ggml_get_tensor(ctx, name); }
};

bool valid_weight_type(ggml_type type) {
    return type == GGML_TYPE_BF16 || type == GGML_TYPE_F32 ||
           type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q6_K ||
           type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q4_K;
}

void read_exact(std::ifstream &in, std::uint64_t offset, void *destination,
                size_t bytes, const char *error) {
    in.clear();
    in.seekg(static_cast<std::streamoff>(offset));
    if (!in) throw std::runtime_error(error);
    if (bytes == 0) return;
    if (bytes > static_cast<size_t>(std::numeric_limits<std::streamsize>::max()))
        throw std::runtime_error(error);
    in.read(static_cast<char *>(destination), static_cast<std::streamsize>(bytes));
    if (!in || static_cast<size_t>(in.gcount()) != bytes)
        throw std::runtime_error(error);
}

void read_tensor_bytes(std::ifstream &in, std::uint64_t offset, ggml_tensor *tensor,
                       bool direct, std::vector<char> &scratch, const char *error) {
    const size_t bytes = ggml_nbytes(tensor);
    if (direct) {
        if (!tensor->data) throw std::runtime_error("invalid text tensor storage");
        read_exact(in, offset, tensor->data, bytes, error);
        return;
    }
    in.clear();
    in.seekg(static_cast<std::streamoff>(offset));
    if (!in) throw std::runtime_error(error);
    for (size_t done = 0; done < bytes;) {
        const size_t count = std::min(scratch.size(), bytes - done);
        in.read(scratch.data(), static_cast<std::streamsize>(count));
        if (!in) throw std::runtime_error(error);
        ggml_backend_tensor_set(tensor, scratch.data(), done, count);
        done += count;
    }
}

std::unique_ptr<component> open_component(const std::filesystem::path &path, ggml_backend_t backend) {
    const auto started = std::chrono::steady_clock::now();
    auto result = std::make_unique<component>();
    gguf_init_params params{true, &result->ctx};
    result->file = gguf_init_from_file(path.string().c_str(), params);
    if (!result->file || !result->ctx)
        throw std::runtime_error("cannot load text component " + path.string());
    result->weights = ggml_backend_alloc_ctx_tensors(result->ctx, backend);
    if (!result->weights) throw std::runtime_error("cannot allocate text component " + path.string());

    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot reopen text component " + path.string());
    const auto data_offset = gguf_get_data_offset(result->file);
    const bool direct = ggml_backend_buffer_is_host(result->weights);
    std::vector<char> scratch;
    if (!direct) scratch.resize(8U * 1024U * 1024U);
    size_t total_bytes = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(result->file); ++i) {
        auto *tensor = ggml_get_tensor(result->ctx, gguf_get_tensor_name(result->file, i));
        if (!tensor || !valid_weight_type(tensor->type))
            throw std::runtime_error("invalid text tensor");
        const size_t bytes = ggml_nbytes(tensor);
        total_bytes += bytes;
        const size_t offset = gguf_get_tensor_offset(result->file, i);
        const auto file_offset = static_cast<std::uint64_t>(data_offset) +
                                 static_cast<std::uint64_t>(offset);
        read_tensor_bytes(in, file_offset, tensor, direct, scratch, "truncated text tensor");
    }
    if (profile_enabled()) {
        std::fprintf(stderr, "profile text.upload component=%s mib=%.2f ms=%.3f\n",
                     path.filename().string().c_str(),
                     static_cast<double>(total_bytes) / (1024.0 * 1024.0), profile_elapsed_ms(started));
    }
    return result;
}

struct monolithic_bundle {
    std::filesystem::path path;
    gguf_context *file = nullptr;
    ggml_context *catalog = nullptr;
    std::ifstream stream;
    std::unordered_map<std::string, std::int64_t> indices;
    ~monolithic_bundle() {
        if (file) gguf_free(file);
        if (catalog) ggml_free(catalog);
    }
};

std::unique_ptr<monolithic_bundle> open_monolithic(const std::filesystem::path &path) {
    auto result = std::make_unique<monolithic_bundle>();
    result->path = path;
    gguf_init_params params{true, &result->catalog};
    result->file = gguf_init_from_file(path.string().c_str(), params);
    if (!result->file || !result->catalog)
        throw std::runtime_error("cannot load monolithic text model " + path.string());
    for (std::int64_t index = 0; index < gguf_get_n_tensors(result->file); ++index) {
        const char *name = gguf_get_tensor_name(result->file, index);
        auto *tensor = ggml_get_tensor(result->catalog, name);
        if (!tensor || !valid_weight_type(tensor->type) ||
            !result->indices.emplace(name, index).second)
            throw std::runtime_error("invalid monolithic text tensor catalog");
    }
    if (!result->indices.contains("token_embedding.weight") ||
        !result->indices.contains("final_norm.weight"))
        throw std::runtime_error("monolithic text model lacks embedding or final norm");
    for (int layer = 0; layer < 32; ++layer) {
        std::array<char, 32> prefix{};
        std::snprintf(prefix.data(), prefix.size(), "layer.%02d.", layer);
        if (!result->indices.contains(std::string(prefix.data()) + "attn_norm.weight"))
            throw std::runtime_error("monolithic text model lacks layer " + std::to_string(layer));
    }
    result->stream.open(path, std::ios::binary);
    if (!result->stream) throw std::runtime_error("cannot reopen monolithic text model");
    return result;
}

enum class component_kind { embedding, layer, final_norm };

std::unique_ptr<component> open_component(monolithic_bundle &bundle,
                                          ggml_backend_t backend,
                                          component_kind kind, int layer = -1) {
    const auto started = std::chrono::steady_clock::now();
    std::string prefix;
    if (kind == component_kind::layer) {
        std::array<char, 32> value{};
        std::snprintf(value.data(), value.size(), "layer.%02d.", layer);
        prefix = value.data();
    }
    std::vector<std::pair<std::string, std::string>> selected;
    if (kind == component_kind::embedding) {
        selected.emplace_back("token_embedding.weight", "token_embedding.weight");
    } else if (kind == component_kind::final_norm) {
        selected.emplace_back("final_norm.weight", "final_norm.weight");
    } else {
        for (std::int64_t index = 0; index < gguf_get_n_tensors(bundle.file); ++index) {
            const std::string full_name = gguf_get_tensor_name(bundle.file, index);
            if (full_name.starts_with(prefix))
                selected.emplace_back(full_name, full_name.substr(prefix.size()));
        }
    }
    if (selected.empty()) throw std::runtime_error("monolithic text component is empty");

    auto result = std::make_unique<component>();
    result->ctx = ggml_init({4ULL*1024ULL*1024ULL, nullptr, true});
    if (!result->ctx) throw std::runtime_error("cannot allocate text component metadata");
    for (const auto &[full_name, short_name] : selected) {
        auto *source = ggml_get_tensor(bundle.catalog, full_name.c_str());
        if (!source) throw std::runtime_error("missing monolithic tensor " + full_name);
        auto *tensor = ggml_dup_tensor(result->ctx, source);
        ggml_set_name(tensor, short_name.c_str());
    }
    result->weights = ggml_backend_alloc_ctx_tensors(result->ctx, backend);
    if (!result->weights) throw std::runtime_error("cannot allocate monolithic text component");

    const auto data_offset = gguf_get_data_offset(bundle.file);
    const bool direct = ggml_backend_buffer_is_host(result->weights);
    std::vector<char> scratch;
    if (!direct) scratch.resize(8U*1024U*1024U);
    size_t total_bytes = 0;
    for (const auto &[full_name, short_name] : selected) {
        auto *tensor = ggml_get_tensor(result->ctx, short_name.c_str());
        const auto found = bundle.indices.find(full_name);
        if (!tensor || found == bundle.indices.end())
            throw std::runtime_error("invalid selected monolithic tensor");
        const size_t bytes = ggml_nbytes(tensor);
        total_bytes += bytes;
        const auto file_offset = static_cast<std::uint64_t>(data_offset) +
                                 static_cast<std::uint64_t>(
                                     gguf_get_tensor_offset(bundle.file, found->second));
        read_tensor_bytes(bundle.stream, file_offset, tensor, direct, scratch,
                          "truncated monolithic text tensor");
    }
    if (profile_enabled())
        std::fprintf(stderr, "profile text.upload component=%s%s mib=%.2f ms=%.3f\n",
                     kind == component_kind::layer ? "layer-" :
                         kind == component_kind::embedding ? "embedding" : "final-norm",
                     kind == component_kind::layer ? std::to_string(layer).c_str() : "",
                     static_cast<double>(total_bytes)/(1024.0*1024.0),
                     profile_elapsed_ms(started));
    return result;
}

struct embedding_selection {
    std::unique_ptr<component> weights;
    std::vector<int32_t> row_indices;
};

bool embedding_row_layout(const ggml_tensor *tensor, size_t &row_size, size_t &total_bytes) {
    if (!tensor || !valid_weight_type(tensor->type)) return false;
    if (tensor->ne[0] != hidden || tensor->ne[1] <= 0 ||
        tensor->ne[2] != 1 || tensor->ne[3] != 1) return false;
    const int64_t block = ggml_blck_size(tensor->type);
    if (block <= 0 || tensor->ne[0] % block != 0) return false;
    row_size = ggml_row_size(tensor->type, tensor->ne[0]);
    total_bytes = ggml_nbytes(tensor);
    if (row_size == 0 ||
        tensor->nb[0] != ggml_type_size(tensor->type) ||
        tensor->nb[1] != row_size) return false;
    if (static_cast<uint64_t>(tensor->ne[1]) >
        std::numeric_limits<size_t>::max() / row_size) return false;
    return static_cast<size_t>(tensor->ne[1]) * row_size == total_bytes;
}

std::unique_ptr<component> open_sparse_embedding(
        gguf_context *file, int64_t tensor_index, const ggml_tensor *source,
        std::ifstream &in, ggml_backend_t backend, const std::vector<int> &ids,
        std::vector<int32_t> &row_indices, const std::string &profile_component,
        const char *truncated_error, const std::string &allocation_error) {
    size_t row_size = 0, source_bytes = 0;
    if (!embedding_row_layout(source, row_size, source_bytes)) return nullptr;
    const int64_t row_count = source->ne[1];
    std::unordered_map<int64_t, int32_t> compact_index;
    std::vector<int64_t> unique_rows;
    std::vector<int32_t> mapped;
    mapped.reserve(ids.size());
    for (const int token : ids) {
        if (token < 0 || static_cast<int64_t>(token) >= row_count) return nullptr;
        const int64_t row = static_cast<int64_t>(token);
        auto [it, inserted] = compact_index.emplace(
            row, static_cast<int32_t>(unique_rows.size()));
        if (inserted) unique_rows.push_back(row);
        mapped.push_back(it->second);
    }
    for (const int64_t row : unique_rows) {
        const auto row_offset = static_cast<uint64_t>(row) * row_size;
        if (row_offset > source_bytes || row_size > source_bytes - row_offset)
            return nullptr;
    }
    const auto data_offset = gguf_get_data_offset(file);
    const auto tensor_offset = gguf_get_tensor_offset(file, tensor_index);
    if (tensor_offset > std::numeric_limits<uint64_t>::max() - data_offset)
        return nullptr;
    const auto base_offset = static_cast<uint64_t>(data_offset) +
                             static_cast<uint64_t>(tensor_offset);
    in.clear();
    in.seekg(0, std::ios::end);
    const auto file_end = static_cast<std::streamoff>(in.tellg());
    in.clear();
    if (file_end < 0) throw std::runtime_error(truncated_error);
    const auto file_size = static_cast<uint64_t>(file_end);
    if (base_offset > file_size || source_bytes > file_size - base_offset)
        throw std::runtime_error(truncated_error);
    const auto started = std::chrono::steady_clock::now();
    auto result = std::make_unique<component>();
    result->ctx = ggml_init({4ULL * 1024ULL * 1024ULL, nullptr, true});
    if (!result->ctx) throw std::runtime_error(allocation_error);
    auto *compact = ggml_new_tensor_2d(result->ctx, source->type, hidden,
                                       static_cast<int64_t>(unique_rows.size()));
    if (!compact) throw std::runtime_error(allocation_error);
    ggml_set_name(compact, "token_embedding.weight");
    result->weights = ggml_backend_alloc_ctx_tensors(result->ctx, backend);
    if (!result->weights) throw std::runtime_error(allocation_error);
    const bool direct = ggml_backend_buffer_is_host(result->weights);
    std::vector<char> row_buffer;
    if (!direct) row_buffer.resize(row_size);
    size_t total_bytes = 0;
    for (size_t i = 0; i < unique_rows.size(); ++i) {
        const auto row_offset = static_cast<uint64_t>(unique_rows[i]) * row_size;
        if (row_offset > source_bytes || row_size > source_bytes - row_offset)
            throw std::runtime_error("invalid text embedding row");
        if (base_offset > std::numeric_limits<uint64_t>::max() - row_offset)
            throw std::runtime_error("invalid text embedding offset");
        const auto file_offset = base_offset + row_offset;
        total_bytes += row_size;
        if (direct) {
            if (!compact->data) throw std::runtime_error("invalid text tensor storage");
            read_exact(in, file_offset,
                       static_cast<char *>(compact->data) + i * row_size,
                       row_size, truncated_error);
        } else {
            read_exact(in, file_offset, row_buffer.data(), row_size, truncated_error);
            ggml_backend_tensor_set(compact, row_buffer.data(), i * row_size, row_size);
        }
    }
    row_indices = std::move(mapped);
    if (profile_enabled()) {
        std::fprintf(stderr, "profile text.upload component=%s mib=%.2f ms=%.3f\n",
                     profile_component.c_str(),
                     static_cast<double>(total_bytes) / (1024.0 * 1024.0),
                     profile_elapsed_ms(started));
    }
    return result;
}

embedding_selection open_embedding_selection(monolithic_bundle &bundle,
                                             ggml_backend_t backend,
                                             const std::vector<int> &ids) {
    embedding_selection result;
    const auto found = bundle.indices.find("token_embedding.weight");
    if (found != bundle.indices.end()) {
        auto *source = ggml_get_tensor(bundle.catalog, "token_embedding.weight");
        result.weights = open_sparse_embedding(
            bundle.file, found->second, source, bundle.stream, backend, ids,
            result.row_indices, "embedding", "truncated monolithic text tensor",
            "cannot allocate monolithic text component");
        if (result.weights) return result;
    }
    result.weights = open_component(bundle, backend, component_kind::embedding);
    result.row_indices.reserve(ids.size());
    for (const int id : ids) result.row_indices.push_back(static_cast<int32_t>(id));
    return result;
}

embedding_selection open_embedding_selection(const std::filesystem::path &path,
                                             ggml_backend_t backend,
                                             const std::vector<int> &ids) {
    embedding_selection result;
    {
        ggml_context *catalog = nullptr;
        gguf_init_params params{true, &catalog};
        gguf_context *file = gguf_init_from_file(path.string().c_str(), params);
        if (!file || !catalog) {
            if (file) gguf_free(file);
            if (catalog) ggml_free(catalog);
            throw std::runtime_error("cannot load text component " + path.string());
        }
        auto catalog_owner = std::unique_ptr<ggml_context, decltype(&ggml_free)>(catalog, ggml_free);
        auto file_owner = std::unique_ptr<gguf_context, decltype(&gguf_free)>(file, gguf_free);
        if (gguf_get_n_tensors(file) == 1 &&
            std::string_view(gguf_get_tensor_name(file, 0)) == "token_embedding.weight") {
            std::ifstream in(path, std::ios::binary);
            if (!in) throw std::runtime_error("cannot reopen text component " + path.string());
            auto *source = ggml_get_tensor(catalog, "token_embedding.weight");
            result.weights = open_sparse_embedding(
                file, 0, source, in, backend, ids, result.row_indices,
                path.filename().string(), "truncated text tensor",
                "cannot allocate text component " + path.string());
            if (result.weights) return result;
        }
    }
    result.weights = open_component(path, backend);
    result.row_indices.reserve(ids.size());
    for (const int id : ids) result.row_indices.push_back(static_cast<int32_t>(id));
    return result;
}

std::vector<float> read_output(ggml_tensor *tensor) {
    std::vector<float> result(ggml_nelements(tensor));
    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(tensor, result.data(), 0, result.size() * sizeof(float));
        return result;
    }
    if (tensor->type == GGML_TYPE_BF16) {
        std::vector<uint16_t> raw(result.size());
        ggml_backend_tensor_get(tensor, raw.data(), 0, raw.size() * sizeof(uint16_t));
        for (size_t i = 0; i < result.size(); ++i) {
            const uint32_t bits = uint32_t(raw[i]) << 16;
            std::memcpy(&result[i], &bits, sizeof(float));
        }
        return result;
    }
    throw std::runtime_error("unsupported text output type");
}

ggml_tensor *norm(ggml_context *ctx, ggml_tensor *x, ggml_tensor *weight) {
    auto *normalized = ggml_rms_norm(ctx, x->type == GGML_TYPE_F32 ? x : ggml_cast(ctx, x, GGML_TYPE_F32), 1e-5F);
    if (x->type == GGML_TYPE_BF16) {
        normalized = ggml_cast(ctx, normalized, GGML_TYPE_BF16);
        auto *repeated = ggml_repeat(ctx, weight, normalized);
        return ggml_cast(ctx, ggml_mul(ctx, ggml_cast(ctx, normalized, GGML_TYPE_F32),
            ggml_cast(ctx, repeated, GGML_TYPE_F32)), GGML_TYPE_BF16);
    }
    return ggml_mul(ctx, normalized, ggml_repeat(ctx, ggml_cast(ctx, weight, GGML_TYPE_F32), normalized));
}

ggml_tensor *repeat_kv(ggml_context *ctx, ggml_tensor *x, int64_t seq) {
    auto *value = ggml_reshape_4d(ctx, x, head_dim, kv_heads, 1, seq);
    auto *shape = ggml_new_tensor_4d(ctx, x->type, head_dim, kv_heads, heads / kv_heads, seq);
    value = ggml_repeat(ctx, value, shape);
    value = ggml_cont(ctx, ggml_permute(ctx, value, 0, 2, 1, 3));
    return ggml_reshape_3d(ctx, value, head_dim, heads, seq);
}

ggml_tensor *layer_graph(ggml_context *ctx, ggml_tensor *x, ggml_tensor *positions,
                         const component &model, int64_t seq, bool packed_lora) {
    auto base = [&](const char *name, ggml_tensor *value) {
        const std::string prefix(name);
        auto *weight = model.tensor((prefix + "_base.weight").c_str());
        if (!weight || (weight->type != GGML_TYPE_BF16 && weight->type != GGML_TYPE_Q8_0 &&
                        weight->type != GGML_TYPE_Q6_K && weight->type != GGML_TYPE_Q5_K &&
                        weight->type != GGML_TYPE_Q4_K))
            throw std::runtime_error("missing or unsupported base projection");
        // Vulkan's BF16 matrix-vector kernel rejects BF16 right operands. A
        // F32 cast preserves the BF16 values while taking its supported path.
        return ggml_mul_mat(ctx, weight, value->type == GGML_TYPE_F32 ? value : ggml_cast(ctx, value, GGML_TYPE_F32));
    };
    auto project_lora = [&](const char *name, ggml_tensor *value, ggml_tensor *low_rank) {
        const std::string prefix(name);
        auto *b = model.tensor((prefix + "_lora_b.weight").c_str());
        if (!b) throw std::runtime_error("missing LoRA projection");
        auto *lora = ggml_mul_mat(ctx, b, low_rank);
        return ggml_add(ctx, ggml_cast(ctx, base(name, value), GGML_TYPE_F32), ggml_scale(ctx, lora, 2.F));
    };
    auto linear = [&](const char *name, ggml_tensor *value) {
        const std::string prefix(name);
        auto *a = model.tensor((prefix + "_lora_a.weight").c_str());
        if (!a) throw std::runtime_error("missing LoRA projection");
        auto *low_rank = ggml_mul_mat(ctx, a,
            value->type == GGML_TYPE_F32 ? value : ggml_cast(ctx, value, GGML_TYPE_F32));
        return project_lora(name, value, low_rank);
    };
    auto low_rank_view = [&](ggml_tensor *packed, int index) {
        return ggml_view_2d(ctx, packed, 16, seq, packed->nb[1],
                            static_cast<size_t>(index * 16) * sizeof(float));
    };
    auto packed_low_rank = [&](const char *first, const char *second,
                               const char *third, ggml_tensor *value) {
        auto lora_a = [&](const char *name) {
            const std::string prefix(name);
            auto *tensor = model.tensor((prefix + "_lora_a.weight").c_str());
            if (!tensor) throw std::runtime_error("missing LoRA projection");
            return tensor;
        };
        auto *joined = ggml_concat(ctx, lora_a(first), lora_a(second), 1);
        if (third) joined = ggml_concat(ctx, joined, lora_a(third), 1);
        return ggml_mul_mat(ctx, joined,
            value->type == GGML_TYPE_F32 ? value : ggml_cast(ctx, value, GGML_TYPE_F32));
    };
    auto *attn_norm = model.tensor("attn_norm.weight");
    auto *ffn_norm = model.tensor("ffn_norm.weight");
    if (!attn_norm || !ffn_norm) throw std::runtime_error("missing layer norm");
    auto *residual = ggml_cast(ctx, x, GGML_TYPE_BF16);
    // Q, K, and V consume the same normalized state. Building that subgraph
    // once avoids two redundant RMS norms plus their casts and scale ops.
    auto *attn_input = norm(ctx, residual, attn_norm);
    ggml_tensor *q, *k, *v;
    if (packed_lora) {
        auto *low_rank = packed_low_rank("attn_q_proj", "attn_k_proj", "attn_v_proj", attn_input);
        q = project_lora("attn_q_proj", attn_input, low_rank_view(low_rank, 0));
        k = project_lora("attn_k_proj", attn_input, low_rank_view(low_rank, 1));
        v = project_lora("attn_v_proj", attn_input, low_rank_view(low_rank, 2));
    } else {
        q = linear("attn_q_proj", attn_input);
        k = linear("attn_k_proj", attn_input);
        v = linear("attn_v_proj", attn_input);
    }
    q = ggml_reshape_3d(ctx, q, head_dim, heads, seq);
    k = ggml_reshape_3d(ctx, k, head_dim, kv_heads, seq);
    v = ggml_reshape_3d(ctx, v, head_dim, kv_heads, seq);
    q = ggml_rope_ext(ctx, q, positions, nullptr, head_dim, GGML_ROPE_TYPE_NEOX, 8192, 500000.F, 1, 0, 1, 0, 0);
    k = ggml_rope_ext(ctx, k, positions, nullptr, head_dim, GGML_ROPE_TYPE_NEOX, 8192, 500000.F, 1, 0, 1, 0, 0);
    k = repeat_kv(ctx, k, seq);
    v = repeat_kv(ctx, v, seq);
    q = ggml_permute(ctx, q, 0, 2, 1, 3);
    k = ggml_permute(ctx, k, 0, 2, 1, 3);
    v = ggml_permute(ctx, v, 0, 2, 1, 3);
    auto *probability = ggml_soft_max(ctx, ggml_scale(ctx, ggml_mul_mat(ctx, k, q), 1.F / std::sqrt(float(head_dim))));
    v = ggml_cont(ctx, ggml_transpose(ctx, v));
    auto *attention = ggml_cont(ctx, ggml_permute(ctx, ggml_mul_mat(ctx, v, probability), 0, 2, 1, 3));
    auto *output = ggml_add(ctx, ggml_cast(ctx, residual, GGML_TYPE_F32),
        linear("attn_o_proj", ggml_reshape_2d(ctx, attention, hidden, seq)));
    auto *hidden_norm = norm(ctx, output, ffn_norm);
    ggml_tensor *gate, *up;
    if (packed_lora) {
        auto *low_rank = packed_low_rank("ffn_gate_proj", "ffn_up_proj", nullptr, hidden_norm);
        gate = ggml_silu(ctx, project_lora("ffn_gate_proj", hidden_norm, low_rank_view(low_rank, 0)));
        up = project_lora("ffn_up_proj", hidden_norm, low_rank_view(low_rank, 1));
    } else {
        gate = ggml_silu(ctx, linear("ffn_gate_proj", hidden_norm));
        up = linear("ffn_up_proj", hidden_norm);
    }
    output = ggml_add(ctx, output, linear("ffn_down_proj", ggml_mul(ctx, gate, up)));
    return output;
}

std::vector<float> run_layer_chunk(std::span<const std::unique_ptr<component>> layers,
                                   const std::vector<float> &input, ggml_backend_t backend,
                                   bool packed_lora) {
    const int64_t seq = static_cast<int64_t>(input.size() / hidden);
    auto *ctx = ggml_init({128ULL * 1024ULL * 1024ULL, nullptr, true});
    if (!ctx) throw std::runtime_error("layer chunk graph allocation failed");
    auto cleanup = std::unique_ptr<ggml_context, decltype(&ggml_free)>(ctx, ggml_free);
    auto *state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, seq);
    auto *input_state = state;
    auto *positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, seq);
    ggml_set_input(state);
    ggml_set_input(positions);
    for (const auto &layer : layers)
        state = layer_graph(ctx, state, positions, *layer, seq, packed_lora);
    auto *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, state);
    auto *buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) throw std::runtime_error("layer chunk backend allocation failed");
    auto release = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>(buffer, ggml_backend_buffer_free);
    std::vector<int32_t> position_values(static_cast<size_t>(seq));
    for (int32_t i = 0; i < seq; ++i) position_values[static_cast<size_t>(i)] = i;
    ggml_backend_tensor_set(input_state, input.data(), 0, input.size() * sizeof(float));
    ggml_backend_tensor_set(positions, position_values.data(), 0, position_values.size() * sizeof(int32_t));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("layer chunk graph failed");
    return read_output(state);
}

std::string build_text_encoder_cache_identity(
        bool component_bundle, const std::filesystem::path & source,
        const std::filesystem::path & directory, const std::filesystem::path & tokenizer_path,
        const std::string & backend_name, int layer_chunk, uintmax_t resident_limit,
        std::vector<text_embedding_file_identity> & files) {
    auto add_file = [&](const std::filesystem::path & file_path, std::string role,
                        text_embedding_file_fingerprint_kind kind) {
        auto fingerprint = text_embedding_fingerprint_file(file_path, kind);
        if (!fingerprint) throw std::runtime_error(fingerprint.error());
        fingerprint->role = std::move(role);
        files.push_back(std::move(*fingerprint));
    };
    if (component_bundle) {
        add_file(source / "embedding.gguf", "embedding.gguf",
                 text_embedding_file_fingerprint_kind::sampled_gguf);
        for (int i = 0; i < 32; ++i) {
            char name[32];
            std::snprintf(name, sizeof(name), "layer-%02d.gguf", i);
            add_file(source / name, name, text_embedding_file_fingerprint_kind::sampled_gguf);
        }
        add_file(source / "final-norm.gguf", "final-norm.gguf",
                 text_embedding_file_fingerprint_kind::sampled_gguf);
    } else {
        add_file(source, "model.gguf", text_embedding_file_fingerprint_kind::sampled_gguf);
    }
    add_file(tokenizer_path, "tokenizer.gguf",
             text_embedding_file_fingerprint_kind::full_content);

    std::string identity;
    text_embedding_append_field(identity, "cache_key_version",
        std::to_string(text_embedding_cache_key_version));
    // Bump when the text-encoder graph or numeric implementation changes.
    text_embedding_append_field(identity, "encoder_numerics_version", "1");
    text_embedding_append_field(identity, "bundle_shape",
        component_bundle ? "components" : "monolithic");
    if (component_bundle) {
        auto canonical_directory = text_embedding_canonical_path(directory);
        if (!canonical_directory) throw std::runtime_error(canonical_directory.error());
        text_embedding_append_field(identity, "bundle_directory", *canonical_directory);
    }
    text_embedding_append_field(identity, "backend", backend_name);
    text_embedding_append_field(identity, "requested_backend",
                                env_or_unset("KIMODO_BACKEND"));
    if (backend_name == "vulkan") {
        for (const char * name : {"GGML_VK_DISABLE_COOPMAT", "GGML_VK_DISABLE_COOPMAT2",
                                  "GGML_VK_DISABLE_F16", "GGML_VK_VISIBLE_DEVICES"}) {
            text_embedding_append_field(identity, name, env_or_unset(name));
        }
#if defined(KIMODO_HAVE_GGML_VULKAN)
        text_embedding_append_field(identity, "vulkan_device",
                                    text_encoder_vulkan_device_identity());
#endif
    }
    text_embedding_append_field(identity, "layer_chunk", std::to_string(layer_chunk));
    text_embedding_append_field(identity, "resident_limit_bytes",
        resident_limit == std::numeric_limits<uintmax_t>::max()
            ? std::string("max") : std::to_string(resident_limit));
    const char * ggml_version_string = ggml_version();
    const char * ggml_commit_string = ggml_commit();
    text_embedding_append_field(identity, "ggml_version",
                                ggml_version_string ? ggml_version_string : "");
    text_embedding_append_field(identity, "ggml_commit",
                                ggml_commit_string ? ggml_commit_string : "");
    text_embedding_append_field(identity, "arch", text_encoder_arch_identity());
    if (backend_name == "cpu") {
        text_embedding_append_field(identity, "cpu_features",
                                    text_encoder_cpu_feature_identity());
    }
    for (const auto & file : files) {
        text_embedding_append_file_identity(identity, file);
    }
    return identity;
}
} // namespace

struct llm_text_encoder::impl {
    std::filesystem::path directory;
    std::unique_ptr<monolithic_bundle> monolithic;
    std::unique_ptr<llm_tokenizer> tokenizer;
    ggml_backend_t backend = nullptr;
    int layer_chunk = 8;
    uintmax_t resident_limit = std::numeric_limits<uintmax_t>::max();
    std::string backend_name = "cpu";
    text_embedding_cache_config cache_config;
    std::string cache_identity;
    std::vector<text_embedding_file_identity> cache_files;
    bool cache_identity_ready = false;
    std::unique_ptr<component> embedding;
    std::vector<std::unique_ptr<component>> layers;
    std::unique_ptr<component> final_norm;
    mutable std::mutex encode_mutex;
    bool cache_identity_matches_current() const {
        if (!cache_identity_ready) return false;
        for (const auto & file : cache_files) {
            if (!text_embedding_file_stat_matches(file)) return false;
        }
        return true;
    }
    std::unique_ptr<component> load_embedding() {
        if (monolithic)
            return open_component(*monolithic, backend, component_kind::embedding);
        return open_component(directory / "embedding.gguf", backend);
    }
    embedding_selection load_embedding_for_tokens(const std::vector<int> &ids) {
        if (monolithic) return open_embedding_selection(*monolithic, backend, ids);
        return open_embedding_selection(directory / "embedding.gguf", backend, ids);
    }
    std::unique_ptr<component> load_layer(int layer) {
        if (monolithic)
            return open_component(*monolithic, backend, component_kind::layer, layer);
        char name[32];
        std::snprintf(name, sizeof(name), "layer-%02d.gguf", layer);
        return open_component(directory / name, backend);
    }
    std::unique_ptr<component> load_final_norm() {
        if (monolithic)
            return open_component(*monolithic, backend, component_kind::final_norm);
        return open_component(directory / "final-norm.gguf", backend);
    }
    ~impl() {
        final_norm.reset();
        layers.clear();
        embedding.reset();
        if (backend) ggml_backend_free(backend);
    }
};

llm_text_encoder::~llm_text_encoder() = default;

std::expected<std::unique_ptr<llm_text_encoder>, std::string> llm_text_encoder::load(std::string_view source) try {
    const auto path = std::filesystem::path(source);
    const bool component_bundle = std::filesystem::is_directory(path);
    const bool monolithic = std::filesystem::is_regular_file(path) && path.extension() == ".gguf";
    if (!component_bundle && !monolithic)
        return std::unexpected("text model must be a component directory or monolithic GGUF");
    const auto directory = component_bundle ? path :
        (path.parent_path().empty() ? std::filesystem::path(".") : path.parent_path());
    const auto tokenizer_path = directory / "tokenizer.gguf";
    if (!std::filesystem::is_regular_file(tokenizer_path))
        return std::unexpected("text bundle missing tokenizer.gguf");
    if (component_bundle) {
        for (const auto &name : {"embedding.gguf", "final-norm.gguf"})
            if (!std::filesystem::is_regular_file(path / name))
                return std::unexpected("text bundle missing " + std::string(name));
        for (int i = 0; i < 32; ++i) {
            char name[32];
            std::snprintf(name, sizeof(name), "layer-%02d.gguf", i);
            if (!std::filesystem::is_regular_file(path / name))
                return std::unexpected("text bundle missing " + std::string(name));
        }
    }
    auto result = std::unique_ptr<llm_text_encoder>(new llm_text_encoder);
    result->impl_ = std::make_unique<impl>();
#if defined(KIMODO_HAVE_GGML_VULKAN)
    if (use_vulkan() && ggml_backend_vk_get_device_count()) {
        result->impl_->backend = ggml_backend_vk_init(0);
        if (result->impl_->backend) result->impl_->backend_name = "vulkan";
    }
#endif
    if (!result->impl_->backend) {
        result->impl_->backend = ggml_backend_cpu_init();
        if (!result->impl_->backend) return std::unexpected("cannot initialize text backend");
        ggml_backend_cpu_set_n_threads(result->impl_->backend, cpu_thread_count());
        result->impl_->backend_name = "cpu";
    }
    auto tokenizer = llm_tokenizer::load(tokenizer_path.string());
    if (!tokenizer) return std::unexpected(tokenizer.error());
    result->impl_->directory = directory;
    result->impl_->tokenizer = std::move(*tokenizer);
    result->impl_->layer_chunk = layer_chunk_size();
    result->impl_->resident_limit = resident_limit_bytes();
    auto cache_config = text_embedding_cache_config_from_environment();
    if (!cache_config) return std::unexpected(cache_config.error());
    result->impl_->cache_config = *cache_config;
    uintmax_t bundle_bytes = 0;
    if (component_bundle) {
        for (const auto &entry : std::filesystem::directory_iterator(path))
            if (entry.is_regular_file() && entry.path().extension() == ".gguf")
                bundle_bytes += entry.file_size();
    } else {
        result->impl_->monolithic = open_monolithic(path);
        bundle_bytes = std::filesystem::file_size(path) + std::filesystem::file_size(tokenizer_path);
    }
    if (result->impl_->cache_config.mode != text_embedding_cache_mode::off) {
        const auto started = std::chrono::steady_clock::now();
        result->impl_->cache_identity = build_text_encoder_cache_identity(
            component_bundle, path, directory, tokenizer_path,
            result->impl_->backend_name, result->impl_->layer_chunk,
            result->impl_->resident_limit, result->impl_->cache_files);
        result->impl_->cache_identity_ready = true;
        if (profile_enabled()) {
            std::fprintf(stderr, "profile text.cache_identity files=%zu ms=%.3f\n",
                         result->impl_->cache_files.size(),
                         profile_elapsed_ms(started));
        }
    }
    if (result->impl_->layer_chunk == 32 && bundle_bytes <= result->impl_->resident_limit) {
        const auto started = std::chrono::steady_clock::now();
        result->impl_->embedding = result->impl_->load_embedding();
        result->impl_->layers.reserve(32);
        for (int i = 0; i < 32; ++i)
            result->impl_->layers.push_back(result->impl_->load_layer(i));
        result->impl_->final_norm = result->impl_->load_final_norm();
        if (profile_enabled())
            std::fprintf(stderr, "profile text.resident_load layers=32 ms=%.3f\n", profile_elapsed_ms(started));
    } else if (profile_enabled() && result->impl_->layer_chunk == 32) {
        std::fprintf(stderr, "profile text.resident_skipped bundle_mib=%.2f limit_mib=%.2f\n",
                     static_cast<double>(bundle_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(result->impl_->resident_limit) / (1024.0 * 1024.0));
    }
    return result;
} catch (const std::exception &error) { return std::unexpected(error.what()); }

std::expected<std::array<float, 4096>, std::string> llm_text_encoder::encode(std::string_view prompt) const try {
    const std::scoped_lock lock(impl_->encode_mutex);
    const auto encode_started = std::chrono::steady_clock::now();
    auto ids = impl_->tokenizer->encode(prompt);
    if (!ids) return std::unexpected(ids.error());
    if (ids->size() < 2 || ids->size() > 512) return std::unexpected("prompt token count must be in 1..511 excluding BOS");
    const bool packed_lora = packed_lora_enabled();
    const auto &cache_config = impl_->cache_config;
    const bool cache_enabled =
        cache_config.mode != text_embedding_cache_mode::off && impl_->cache_identity_ready;
    const bool identity_matches = cache_enabled && impl_->cache_identity_matches_current();
    text_embedding_cache_digest cache_key{};
    if (identity_matches) {
        cache_key = make_text_embedding_cache_key(
            impl_->cache_identity, prompt, packed_lora ? "1" : "0");
    }
    const char * const miss_label = !cache_enabled ? ""
        : (identity_matches ? "miss" : "stale");

    auto run_encode = [&]() -> std::expected<text_embedding_vector, std::string> {
        std::vector<float> state;
        double embedding_ms = 0.0, layers_ms = 0.0, final_ms = 0.0;
        {
            const auto started = std::chrono::steady_clock::now();
            std::unique_ptr<component> temporary;
            component *embedding = impl_->embedding.get();
            std::vector<int32_t> embedding_indices;
            if (embedding) {
                embedding_indices.reserve(ids->size());
                for (const int id : *ids) embedding_indices.push_back(static_cast<int32_t>(id));
            } else {
                auto selection = impl_->load_embedding_for_tokens(*ids);
                temporary = std::move(selection.weights);
                embedding = temporary.get();
                embedding_indices = std::move(selection.row_indices);
            }
            auto *weight = embedding->tensor("token_embedding.weight");
            if (!weight) throw std::runtime_error("text bundle missing token_embedding.weight");
            if (embedding_indices.size() != ids->size())
                throw std::runtime_error("text embedding index mapping mismatch");
            auto *ctx = ggml_init({2ULL * 1024ULL * 1024ULL, nullptr, true});
            if (!ctx) throw std::runtime_error("embedding graph allocation failed");
            auto cleanup = std::unique_ptr<ggml_context, decltype(&ggml_free)>(ctx, ggml_free);
            auto *indices = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ids->size());
            ggml_set_input(indices);
            auto *rows = ggml_get_rows(ctx, weight, indices);
            auto *graph = ggml_new_graph(ctx); ggml_build_forward_expand(graph, rows);
            auto *buffer = ggml_backend_alloc_ctx_tensors(ctx, impl_->backend);
            if (!buffer) throw std::runtime_error("embedding graph backend allocation failed");
            auto release = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>(buffer, ggml_backend_buffer_free);
            ggml_backend_tensor_set(indices, embedding_indices.data(), 0,
                                    embedding_indices.size() * sizeof(int32_t));
            if (ggml_backend_graph_compute(impl_->backend, graph) != GGML_STATUS_SUCCESS) throw std::runtime_error("embedding graph failed");
            state = read_output(rows);
            embedding_ms = profile_elapsed_ms(started);
        }
        {
            const auto started = std::chrono::steady_clock::now();
            // Eight layers fit comfortably within GGML's default graph capacity.
            // A resident 32-layer model keeps every weight buffer alive while
            // executing four bounded graphs, avoiding both re-upload and the
            // oversized-graph failure of treating residency as graph fusion.
            constexpr int max_graph_layers = 8;
            const int graph_chunk = std::min(impl_->layer_chunk, max_graph_layers);
            for (int first = 0; first < 32; first += graph_chunk) {
                if (!impl_->layers.empty()) {
                    const auto count = static_cast<size_t>(std::min(graph_chunk, 32 - first));
                    state = run_layer_chunk(std::span(impl_->layers).subspan(static_cast<size_t>(first), count),
                                            state, impl_->backend, packed_lora);
                    continue;
                }
                std::vector<std::unique_ptr<component>> layers;
                for (int i = first; i < std::min(first + graph_chunk, 32); ++i)
                    layers.push_back(impl_->load_layer(i));
                state = run_layer_chunk(layers, state, impl_->backend, packed_lora);
            }
            layers_ms = profile_elapsed_ms(started);
        }
        const auto final_started = std::chrono::steady_clock::now();
        std::unique_ptr<component> temporary_final;
        component *final = impl_->final_norm.get();
        if (!final) {
            temporary_final = impl_->load_final_norm();
            final = temporary_final.get();
        }
        auto *weight = final->tensor("final_norm.weight");
        if (!weight) throw std::runtime_error("text bundle missing final_norm.weight");
        auto *ctx = ggml_init({8ULL * 1024ULL * 1024ULL, nullptr, true});
        if (!ctx) throw std::runtime_error("final norm graph allocation failed");
        auto cleanup = std::unique_ptr<ggml_context, decltype(&ggml_free)>(ctx, ggml_free);
        auto *input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, ids->size()); ggml_set_input(input);
        auto *normalized = ggml_rms_norm(ctx, input, 1e-5F);
        auto *output = ggml_mul(ctx, normalized, ggml_repeat(ctx, ggml_cast(ctx, weight, GGML_TYPE_F32), normalized));
        auto *graph = ggml_new_graph(ctx); ggml_build_forward_expand(graph, output);
        auto *buffer = ggml_backend_alloc_ctx_tensors(ctx, impl_->backend);
        if (!buffer) throw std::runtime_error("final norm graph backend allocation failed");
        auto release = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>(buffer, ggml_backend_buffer_free);
        ggml_backend_tensor_set(input, state.data(), 0, state.size() * sizeof(float));
        if (ggml_backend_graph_compute(impl_->backend, graph) != GGML_STATUS_SUCCESS) throw std::runtime_error("final norm graph failed");
        state = read_output(output);
        text_embedding_vector pooled{};
        for (size_t token = 1; token < ids->size(); ++token)
            for (size_t dim = 0; dim < pooled.size(); ++dim) pooled[dim] += state[token * pooled.size() + dim];
        for (float &value : pooled) value /= float(ids->size() - 1);
        final_ms = profile_elapsed_ms(final_started);
        if (profile_enabled()) {
            if (miss_label[0] == '\0') {
                std::fprintf(stderr,
                             "profile text.encode tokens=%zu embedding_ms=%.3f layers_ms=%.3f final_ms=%.3f total_ms=%.3f resident=%d\n",
                             ids->size(), embedding_ms, layers_ms, final_ms, profile_elapsed_ms(encode_started),
                             impl_->layers.empty() ? 0 : 1);
            } else {
                std::fprintf(stderr,
                             "profile text.encode tokens=%zu embedding_ms=%.3f layers_ms=%.3f final_ms=%.3f total_ms=%.3f resident=%d cache=%s\n",
                             ids->size(), embedding_ms, layers_ms, final_ms, profile_elapsed_ms(encode_started),
                             impl_->layers.empty() ? 0 : 1, miss_label);
            }
        }
        return pooled;
    };

    bool hit_memory = false;
    bool hit_disk = false;
    auto cached = text_embedding_cached_encode(
        cache_config, cache_key, identity_matches, run_encode,
        process_text_embedding_memory_cache(), &hit_memory, &hit_disk);
    if (cached && (hit_memory || hit_disk) && profile_enabled()) {
        std::fprintf(stderr,
                     "profile text.encode tokens=%zu embedding_ms=0.000 layers_ms=0.000 final_ms=0.000 total_ms=%.3f resident=%d cache_hit=%s\n",
                     ids->size(), profile_elapsed_ms(encode_started),
                     impl_->layers.empty() ? 0 : 1, hit_memory ? "memory" : "disk");
    }
    return cached;
} catch (const std::exception &error) { return std::unexpected(error.what()); }
} // namespace kimodo::detail
