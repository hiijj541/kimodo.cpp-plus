// Shared synthetic motion-GGUF writer for the T8 integration tests.
//
// The real motion GGUF is ~1 GB of weights; the integration tests only need a
// header that passes validate_motion_gguf() (and, when stats are supplied, a
// model whose motion_statistics() and build_constraint_condition() work).
// Weights are loaded lazily on the first generation call, so a model created
// from this fixture can be loaded, inspected and constraint-conditioned
// without any real tensors.  Every required tensor is present with the right
// GGUF metadata/directory shape; non-statistics tensors are one element.
//
// This reproduces scripts/convert_motion_to_gguf.py metadata exactly enough for
// the T8 metadata hard checks (integer constants in GGUF UINT64 metadata,
// kimodo.normalization_epsilon in FLOAT32 metadata).

#pragma once

#include <cassert>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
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

inline std::vector<std::string> synthetic_motion_tensor_names() {
    std::vector<std::string> names;
    for (const char *stage : {"root_model.", "body_model."}) {
        for (const char *tensor : {"embed_text.weight", "embed_text.bias",
                                   "input_linear.weight", "input_linear.bias",
                                   "output_linear.weight", "output_linear.bias",
                                   "linear_first_heading_angle.weight",
                                   "linear_first_heading_angle.bias",
                                   "embed_timestep.time_embed.0.weight",
                                   "embed_timestep.time_embed.0.bias",
                                   "embed_timestep.time_embed.2.weight",
                                   "embed_timestep.time_embed.2.bias"})
            names.emplace_back(std::string(stage) + tensor);
        for (unsigned layer = 0; layer < 16; ++layer) {
            const std::string prefix = std::string(stage) + "seqTransEncoder.layers." +
                                       std::to_string(layer) + ".";
            for (const char *tensor : {"linear1.weight", "linear1.bias", "linear2.weight",
                                       "linear2.bias", "norm1.weight", "norm1.bias",
                                       "norm2.weight", "norm2.bias",
                                       "self_attn.in_proj_weight", "self_attn.in_proj_bias",
                                       "self_attn.out_proj.weight", "self_attn.out_proj.bias"})
                names.push_back(prefix + tensor);
        }
    }
    for (const char *group : {"global_root", "local_root", "body"})
        for (const char *stat : {"mean", "std"})
            names.emplace_back(std::string("stats.") + group + "." + stat);
    return names;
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
inline void pad_to_alignment(std::ofstream &out) {
    const auto position = static_cast<std::uint64_t>(out.tellp());
    const auto padding = (32u - position % 32u) % 32u;
    for (std::uint64_t i = 0; i < padding; ++i) put(out, std::uint8_t{0});
}
} // namespace detail_writer

// Write the synthetic motion GGUF.  When stats is non-null the six stats.*
// tensors carry those exact values (shapes 5/5/4/4/body_dim/body_dim) so the
// model can read normalization statistics; every other tensor is a single
// placeholder element.
inline std::filesystem::path write_synthetic_motion_gguf(
    const char *name, const synthetic_metadata &metadata,
    const synthetic_stats *stats = nullptr) {
    using namespace detail_writer;
    const auto tensor_names = synthetic_motion_tensor_names();
    assert(tensor_names.size() == 414);

    struct tensor_entry {
        const std::string *name = nullptr;
        std::uint64_t elements = 1;
        const float *values = nullptr;
    };
    std::vector<tensor_entry> entries;
    entries.reserve(tensor_names.size());
    for (const auto &tensor_name : tensor_names) entries.push_back({&tensor_name, 1, nullptr});
    if (stats) {
        const auto body_dim = static_cast<std::size_t>(metadata.body_dim);
        assert(stats->global_mean.size() == 5 && stats->global_std.size() == 5);
        assert(stats->local_mean.size() == 4 && stats->local_std.size() == 4);
        assert(stats->body_mean.size() == body_dim && stats->body_std.size() == body_dim);
        for (auto &entry : entries) {
            const std::string &tensor_name = *entry.name;
            const auto assign = [&](const std::vector<float> &values) {
                entry.elements = values.size();
                entry.values = values.data();
            };
            if (tensor_name == "stats.global_root.mean") assign(stats->global_mean);
            else if (tensor_name == "stats.global_root.std") assign(stats->global_std);
            else if (tensor_name == "stats.local_root.mean") assign(stats->local_mean);
            else if (tensor_name == "stats.local_root.std") assign(stats->local_std);
            else if (tensor_name == "stats.body.mean") assign(stats->body_mean);
            else if (tensor_name == "stats.body.std") assign(stats->body_std);
            else assert(entry.values == nullptr);
        }
    }

    const auto path = std::filesystem::temp_directory_path() / name;
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    assert(out);
    const std::uint64_t metadata_count = metadata.include_optional_floats ? 18 : 17;
    put(out, std::uint32_t{0x46554747});
    put(out, std::uint32_t{3});
    put(out, std::uint64_t{entries.size()});
    put(out, std::uint64_t{metadata_count});
    put_key_string(out, "general.architecture", "kimodo-motion");
    put_key_string(out, "general.name", "kimodo-synthetic-test");
    put_key_string(out, "kimodo.skeleton", metadata.skeleton);
    put_key_string(out, "kimodo.model_identity", "synthetic@test");
    put_key_uint(out, "kimodo.format_version", 1);
    put_key_uint(out, "kimodo.text_embedding_width", 4096);
    put_key_uint(out, "kimodo.motion_dim", metadata.motion_dim);
    put_key_uint(out, "kimodo.global_root_dim", metadata.global_root_dim);
    put_key_uint(out, "kimodo.local_root_dim", metadata.local_root_dim);
    put_key_uint(out, "kimodo.body_dim", metadata.body_dim);
    put_key_uint(out, "kimodo.hidden_size", metadata.hidden_size);
    put_key_uint(out, "kimodo.layers", metadata.layers);
    put_key_uint(out, "kimodo.heads", metadata.heads);
    put_key_uint(out, "kimodo.feed_forward_size", metadata.feed_forward_size);
    put_key_uint(out, "kimodo.num_text_tokens", metadata.text_tokens);
    put_key_uint(out, "kimodo.base_diffusion_steps", metadata.base_diffusion_steps);
    put_key_uint(out, "kimodo.fps", metadata.fps);
    if (metadata.include_optional_floats)
        put_key_float(out, "kimodo.normalization_epsilon", metadata.normalization_epsilon);
    // Tensor directory.
    std::vector<std::uint64_t> offsets(entries.size(), 0);
    std::uint64_t offset = 0;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        offset = (offset + 31u) / 32u * 32u;
        offsets[i] = offset;
        offset += entries[i].elements * sizeof(float);
        put_string(out, entries[i].name->c_str());
        put(out, std::uint32_t{1});
        put(out, std::uint64_t{entries[i].elements});
        put(out, std::uint32_t{0});  // GGML_TYPE_F32
        put(out, offsets[i]);
    }
    pad_to_alignment(out);
    const auto data_start = static_cast<std::uint64_t>(out.tellp());
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const std::uint64_t position = data_start + offsets[i];
        const auto current = static_cast<std::uint64_t>(out.tellp());
        assert(current <= position);
        for (std::uint64_t pad = current; pad < position; ++pad) put(out, std::uint8_t{0});
        if (entries[i].values) {
            out.write(reinterpret_cast<const char *>(entries[i].values),
                      static_cast<std::streamsize>(entries[i].elements * sizeof(float)));
        } else {
            put(out, std::uint32_t{0});
        }
    }
    const auto end = (static_cast<std::uint64_t>(out.tellp()) + 31u) / 32u * 32u;
    while (static_cast<std::uint64_t>(out.tellp()) < end) put(out, std::uint8_t{0});
    assert(out);
    out.close();
    return path;
}

} // namespace kimodo_test
