// Shared synthetic motion-GGUF writer for the integration tests.
//
// The real motion GGUF is ~1 GB of weights; the integration tests only need a
// header that passes validate_motion_gguf() (including the tensor-shape
// whitelist, the required constant metadata and the structural switches) and,
// when statistics are supplied, a model whose motion_statistics() and
// build_constraint_condition() work.  The tests inspect metadata and build
// constraint conditions without running the diffusion graph; non-statistics
// tensor data is left as sparse zero-filled holes so the file has the correct
// GGUF shape/directory validation with almost no disk or memory cost.
//
// This reproduces scripts/convert_motion_to_gguf.py metadata and tensor shapes
// exactly for the T8 metadata-contract tests.

#pragma once

#include <cassert>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kimodo_test {

struct synthetic_metadata {
    std::uint64_t motion_dim = 273;
    std::uint64_t body_dim = 268;
    std::uint64_t global_root_dim = 5;
    std::uint64_t local_root_dim = 4;
    std::uint64_t hidden_size = 1024;
    std::uint64_t layers = 16;
    std::uint64_t heads = 8;
    std::uint64_t feed_forward_size = 2048;
    std::uint64_t text_tokens = 50;
    std::uint64_t base_diffusion_steps = 1000;
    std::uint64_t fps = 30;
    float normalization_epsilon = 1.0e-5f;
    bool include_optional_floats = true;
    const char *skeleton = "smplx22";
    // Structural switches recorded by the converter (M-05/M-06).  Legacy
    // tests may disable them or override a single key to exercise rejection.
    bool include_structural_metadata = true;
    const char *activation = "gelu";
    const char *norm_order = "post";
    const char *motion_mask_mode = "concat";
    bool use_text_mask = false;
    const char *omit_uint_key = nullptr;
    std::string override_tensor_name;
    std::vector<std::uint64_t> override_tensor_dims;
    // Optional hook for tests that need a small number of non-zero tensors
    // without materializing the ~1 GiB model: invoked for every tensor that
    // does not carry explicit `stats` values, with the stream positioned at
    // the tensor's absolute data offset.  The hook may leave holes (zeros).
    std::function<void(std::ofstream &, const std::string &, std::uint64_t, std::uint64_t)>
        write_tensor;
};

inline synthetic_metadata metadata_defaults() { return synthetic_metadata{}; }

struct synthetic_stats {
    std::vector<float> global_mean;
    std::vector<float> global_std;
    std::vector<float> local_mean;
    std::vector<float> local_std;
    std::vector<float> body_mean;
    std::vector<float> body_std;
};

// Deterministic non-trivial statistics (same style as the canonical synthetic
// stats recipe in docs/CONSTRAINT_INPUT_SPEC.md section 7.7).
inline synthetic_stats default_synthetic_stats(std::size_t body_dim = 268) {
    synthetic_stats stats;
    stats.global_mean = {0.1f, -0.2f, 0.3f, 0.25f, -0.05f};
    stats.global_std = {1.f, 0.5f, 2.f, 0.25f, 3.f};
    stats.local_mean = {0.01f, -0.02f, 0.03f, 0.04f};
    stats.local_std = {1.f, 2.f, 0.5f, 4.f};
    std::size_t index = 0;
    for (std::size_t d = 0; d < body_dim; ++d) {
        stats.body_mean.push_back(0.02f * static_cast<float>(static_cast<int>(d % 7) - 3));
        stats.body_std.push_back(0.5f + 0.01f * static_cast<float>(index++ % 11));
    }
    return stats;
}

namespace detail_writer {
template <class T> inline void put(std::ofstream &out, T value) {
    out.write(reinterpret_cast<const char *>(&value), sizeof(value));
}
inline void put_string(std::ofstream &out, const char *value) {
    const auto length = static_cast<std::uint64_t>(std::strlen(value));
    put(out, length);
    out.write(value, static_cast<std::streamsize>(length));
}
inline void put_key_string(std::ofstream &out, const char *key, const char *value) {
    put_string(out, key); put(out, std::uint32_t{8}); put_string(out, value);
}
inline void put_key_uint(std::ofstream &out, const char *key, std::uint64_t value) {
    put_string(out, key); put(out, std::uint32_t{10}); put(out, value);
}
inline void put_key_float(std::ofstream &out, const char *key, float value) {
    put_string(out, key); put(out, std::uint32_t{6}); put(out, value);
}
inline void put_key_bool(std::ofstream &out, const char *key, bool value) {
    put_string(out, key); put(out, std::uint32_t{7});
    put(out, static_cast<std::uint8_t>(value ? 1 : 0));
}
inline void pad_to_alignment(std::ofstream &out) {
    const auto position = static_cast<std::uint64_t>(out.tellp());
    const auto padding = (32u - position % 32u) % 32u;
    for (std::uint64_t i = 0; i < padding; ++i) put(out, std::uint8_t{0});
}
} // namespace detail_writer

// Write the synthetic motion GGUF.  When stats is non-null the six stats.*
// tensors carry those exact values so the model can read normalization
// statistics; every other tensor is a sparse zero hole with the real GGUF
// shape for its name.
inline std::filesystem::path write_synthetic_motion_gguf(
    const char *name, const synthetic_metadata &metadata,
    const synthetic_stats *stats = nullptr) {
    using namespace detail_writer;
    struct tensor_entry {
        std::string name;
        std::vector<std::uint64_t> dims;
        std::uint64_t elements = 1;
        const float *values = nullptr;
    };
    std::vector<tensor_entry> entries;
    entries.reserve(414);
    const std::uint64_t motion_dim = metadata.motion_dim;
    const std::uint64_t body_dim = metadata.body_dim;
    const std::uint64_t hidden = metadata.hidden_size;
    const std::uint64_t feed_forward = metadata.feed_forward_size;
    const auto add_tensor = [&](std::string tensor_name, std::vector<std::uint64_t> dims,
                                const float *values = nullptr) {
        if (tensor_name == metadata.override_tensor_name && !metadata.override_tensor_dims.empty())
            dims = metadata.override_tensor_dims;
        std::uint64_t elements = 1;
        for (const std::uint64_t extent : dims) elements *= extent;
        entries.push_back({std::move(tensor_name), std::move(dims), elements, values});
    };
    if (stats) {
        const auto body_dim_size = static_cast<std::size_t>(metadata.body_dim);
        assert(stats->global_mean.size() == 5 && stats->global_std.size() == 5);
        assert(stats->local_mean.size() == 4 && stats->local_std.size() == 4);
        assert(stats->body_mean.size() == body_dim_size && stats->body_std.size() == body_dim_size);
    }
    for (const char *stage : {"root_model", "body_model"}) {
        const bool is_root = std::string_view(stage) == "root_model";
        const std::string prefix = std::string(stage) + ".";
        const std::uint64_t input_width = is_root ? 2 * motion_dim : 2 * motion_dim - 1;
        const std::uint64_t output_width = is_root ? 5 : body_dim;
        add_tensor(prefix + "embed_text.weight", {4096, hidden});
        add_tensor(prefix + "embed_text.bias", {hidden});
        add_tensor(prefix + "input_linear.weight", {input_width, hidden});
        add_tensor(prefix + "input_linear.bias", {hidden});
        add_tensor(prefix + "output_linear.weight", {hidden, output_width});
        add_tensor(prefix + "output_linear.bias", {output_width});
        add_tensor(prefix + "linear_first_heading_angle.weight", {2, hidden});
        add_tensor(prefix + "linear_first_heading_angle.bias", {hidden});
        add_tensor(prefix + "embed_timestep.time_embed.0.weight", {hidden, hidden});
        add_tensor(prefix + "embed_timestep.time_embed.0.bias", {hidden});
        add_tensor(prefix + "embed_timestep.time_embed.2.weight", {hidden, hidden});
        add_tensor(prefix + "embed_timestep.time_embed.2.bias", {hidden});
        for (std::uint64_t layer = 0; layer < metadata.layers; ++layer) {
            const std::string layer_prefix =
                prefix + "seqTransEncoder.layers." + std::to_string(layer) + ".";
            add_tensor(layer_prefix + "linear1.weight", {hidden, feed_forward});
            add_tensor(layer_prefix + "linear1.bias", {feed_forward});
            add_tensor(layer_prefix + "linear2.weight", {feed_forward, hidden});
            add_tensor(layer_prefix + "linear2.bias", {hidden});
            add_tensor(layer_prefix + "norm1.weight", {hidden});
            add_tensor(layer_prefix + "norm1.bias", {hidden});
            add_tensor(layer_prefix + "norm2.weight", {hidden});
            add_tensor(layer_prefix + "norm2.bias", {hidden});
            add_tensor(layer_prefix + "self_attn.in_proj_weight", {hidden, 3 * hidden});
            add_tensor(layer_prefix + "self_attn.in_proj_bias", {3 * hidden});
            add_tensor(layer_prefix + "self_attn.out_proj.weight", {hidden, hidden});
            add_tensor(layer_prefix + "self_attn.out_proj.bias", {hidden});
        }
    }
    add_tensor("stats.global_root.mean", {5}, stats ? stats->global_mean.data() : nullptr);
    add_tensor("stats.global_root.std", {5}, stats ? stats->global_std.data() : nullptr);
    add_tensor("stats.local_root.mean", {4}, stats ? stats->local_mean.data() : nullptr);
    add_tensor("stats.local_root.std", {4}, stats ? stats->local_std.data() : nullptr);
    add_tensor("stats.body.mean", {body_dim}, stats ? stats->body_mean.data() : nullptr);
    add_tensor("stats.body.std", {body_dim}, stats ? stats->body_std.data() : nullptr);
    assert(entries.size() == 414);

    const auto path = std::filesystem::temp_directory_path() / name;
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    assert(out);

    std::vector<std::function<void(std::ofstream &)>> metadata_entries;
    const auto add_string = [&](const char *key, const char *value) {
        if (metadata.omit_uint_key && std::string(metadata.omit_uint_key) == key) return;
        metadata_entries.emplace_back([=](std::ofstream &stream) { put_key_string(stream, key, value); });
    };
    const auto add_uint = [&](const char *key, std::uint64_t value) {
        if (metadata.omit_uint_key && std::string(metadata.omit_uint_key) == key) return;
        metadata_entries.emplace_back([=](std::ofstream &stream) { put_key_uint(stream, key, value); });
    };
    add_string("general.architecture", "kimodo-motion");
    add_string("general.name", "kimodo-synthetic-test");
    add_string("kimodo.skeleton", metadata.skeleton);
    add_string("kimodo.model_identity", "synthetic@test");
    add_uint("kimodo.format_version", 1);
    add_uint("kimodo.text_embedding_width", 4096);
    add_uint("kimodo.motion_dim", metadata.motion_dim);
    add_uint("kimodo.global_root_dim", metadata.global_root_dim);
    add_uint("kimodo.local_root_dim", metadata.local_root_dim);
    add_uint("kimodo.body_dim", metadata.body_dim);
    add_uint("kimodo.hidden_size", metadata.hidden_size);
    add_uint("kimodo.layers", metadata.layers);
    add_uint("kimodo.heads", metadata.heads);
    add_uint("kimodo.feed_forward_size", metadata.feed_forward_size);
    add_uint("kimodo.num_text_tokens", metadata.text_tokens);
    add_uint("kimodo.base_diffusion_steps", metadata.base_diffusion_steps);
    add_uint("kimodo.fps", metadata.fps);
    if (metadata.include_optional_floats) {
        metadata_entries.emplace_back([=](std::ofstream &stream) {
            put_key_float(stream, "kimodo.normalization_epsilon", metadata.normalization_epsilon);
        });
    }
    if (metadata.include_structural_metadata) {
        add_string("kimodo.activation", metadata.activation);
        add_string("kimodo.norm_order", metadata.norm_order);
        add_string("kimodo.motion_mask_mode", metadata.motion_mask_mode);
        const bool use_text_mask = metadata.use_text_mask;
        metadata_entries.emplace_back([=](std::ofstream &stream) {
            put_key_bool(stream, "kimodo.use_text_mask", use_text_mask);
        });
    }

    put(out, std::uint32_t{0x46554747});
    put(out, std::uint32_t{3});
    put(out, std::uint64_t{entries.size()});
    put(out, std::uint64_t{metadata_entries.size()});
    for (const auto &write_entry : metadata_entries) write_entry(out);
    std::vector<std::uint64_t> offsets(entries.size(), 0);
    std::uint64_t cursor = 0;
    for (std::size_t index = 0; index < entries.size(); ++index) {
        cursor = (cursor + 31u) / 32u * 32u;
        offsets[index] = cursor;
        cursor += entries[index].elements * sizeof(float);
        put_string(out, entries[index].name.c_str());
        put(out, static_cast<std::uint32_t>(entries[index].dims.size()));
        for (const std::uint64_t extent : entries[index].dims) put(out, extent);
        put(out, std::uint32_t{0});  // GGML_TYPE_F32
        put(out, offsets[index]);
    }
    pad_to_alignment(out);
    const auto data_start = static_cast<std::uint64_t>(out.tellp());
    if (metadata.write_tensor) {
        for (std::size_t index = 0; index < entries.size(); ++index) {
            if (entries[index].values) continue;
            const std::uint64_t absolute = data_start + offsets[index];
            out.seekp(static_cast<std::streamoff>(absolute));
            metadata.write_tensor(out, entries[index].name, absolute, entries[index].elements);
            assert(out);
        }
    }
    for (std::size_t index = 0; index < entries.size(); ++index) {
        if (!entries[index].values) continue;
        out.seekp(static_cast<std::streamoff>(data_start + offsets[index]));
        out.write(reinterpret_cast<const char *>(entries[index].values),
                  static_cast<std::streamsize>(entries[index].elements * sizeof(float)));
    }
    const std::uint64_t padded_size = (cursor + 31u) / 32u * 32u;
    // Extend the sparse file to cover the last tensor plus alignment padding.
    out.seekp(static_cast<std::streamoff>(data_start + padded_size));
    put(out, std::uint8_t{0});
    assert(out);
    out.close();
    return path;
}

} // namespace kimodo_test
