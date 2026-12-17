#include "gguf.hpp"
#include "skeleton.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <string>
#include <vector>

namespace kimodo::detail {
namespace {
constexpr std::uint32_t gguf_magic = 0x46554747; // "GGUF", little endian
constexpr std::uint32_t max_metadata = 100000;
constexpr std::uint64_t max_string_bytes = 16 * 1024 * 1024;

template <class T> bool read(std::istream &in, T &value) {
    return static_cast<bool>(in.read(reinterpret_cast<char *>(&value), sizeof(value)));
}
bool read_string(std::istream &in, std::string &out) {
    std::uint64_t size = 0;
    if (!read(in, size) || size > max_string_bytes) return false;
    out.resize(static_cast<size_t>(size));
    return size == 0 || static_cast<bool>(in.read(out.data(), static_cast<std::streamsize>(size)));
}
bool skip(std::istream &in, std::uint32_t type) {
    // GGUF metadata scalar types. Arrays are rejected below: Kimodo metadata
    // never needs them in this small, hostile-input loader.
    static constexpr std::array<unsigned, 12> widths{1, 1, 2, 2, 4, 4, 4, 1, 1, 1, 8, 8};
    if (type >= widths.size()) return false;
    in.seekg(widths[type], std::ios::cur);
    return static_cast<bool>(in);
}
}

std::expected<gguf_file, std::string> read_gguf_header(std::string_view path) {
    std::ifstream in(std::string(path), std::ios::binary);
    if (!in) return std::unexpected("cannot open GGUF file");
    std::uint32_t magic = 0, version = 0;
    std::uint64_t tensor_count = 0, metadata_count = 0;
    if (!read(in, magic) || !read(in, version) || !read(in, tensor_count) || !read(in, metadata_count))
        return std::unexpected("truncated GGUF header");
    if (magic != gguf_magic) return std::unexpected("not a GGUF file");
    if (version < 2 || version > 3) return std::unexpected("unsupported GGUF version");
    if (metadata_count > max_metadata || tensor_count > 10000000)
        return std::unexpected("GGUF count exceeds safety limit");
    gguf_file result;
    for (std::uint64_t i = 0; i < metadata_count; ++i) {
        std::string key;
        std::uint32_t type = 0;
        if (!read_string(in, key) || !read(in, type)) return std::unexpected("truncated GGUF metadata");
        if (key.empty() || key.size() > 4096) return std::unexpected("invalid GGUF metadata key");
        if (type == 8) {
            std::string value;
            if (!read_string(in, value)) return std::unexpected("invalid GGUF string metadata");
            result.strings.emplace(std::move(key), std::move(value));
        } else if (type == 10 || type == 11) {
            std::uint64_t value = 0;
            if (!read(in, value)) return std::unexpected("truncated GGUF integer metadata");
            result.uints.emplace(std::move(key), value);
        } else if (type == 6) {
            // GGUF scalar FLOAT32 (e.g. kimodo.normalization_epsilon).  GGUF is
            // a little-endian format; hosts in scope are little-endian, which
            // is the same assumption the existing integer reads make.
            std::uint32_t bits = 0;
            if (!read(in, bits)) return std::unexpected("truncated GGUF F32 metadata");
            float value = 0.F;
            std::memcpy(&value, &bits, sizeof(value));
            result.floats.emplace(std::move(key), value);
        } else if (type == 7) {
            // GGUF scalar BOOL (1 byte).
            std::uint8_t value = 0;
            if (!read(in, value)) return std::unexpected("truncated GGUF bool metadata");
            result.bools.emplace(std::move(key), value != 0);
        } else if (type == 9) {
            return std::unexpected("GGUF array metadata is not accepted by the minimal loader");
        } else if (!skip(in, type)) {
            return std::unexpected("unsupported or truncated GGUF metadata");
        }
    }
    // Tensor directory is also untrusted. Read every descriptor even though
    // tensor mapping/graph construction is deferred, preventing a truncated
    // or malformed file from being accepted merely because its metadata is
    // well formed.
    std::uint64_t max_tensor_end = 0;
    for (std::uint64_t i = 0; i < tensor_count; ++i) {
        std::string name;
        std::uint32_t dimensions = 0, type = 0;
        if (!read_string(in, name) || !read(in, dimensions) || name.empty() || dimensions == 0 || dimensions > 4)
            return std::unexpected("invalid GGUF tensor descriptor");
        if (!result.tensor_names.emplace(name).second) return std::unexpected("duplicate GGUF tensor name");
        std::uint64_t elements = 1;
        std::vector<std::uint64_t> shapes;
        shapes.reserve(dimensions);
        for (std::uint32_t dim = 0; dim < dimensions; ++dim) {
            std::uint64_t extent = 0;
            if (!read(in, extent) || extent == 0 || extent > 100000000 || elements > std::numeric_limits<std::uint64_t>::max() / extent)
                return std::unexpected("invalid GGUF tensor dimension");
            elements *= extent;
            shapes.push_back(extent);
        }
        std::uint64_t offset = 0;
        if (!read(in, type) || !read(in, offset) || type != 0 || offset % 32 != 0 || elements > std::numeric_limits<std::uint64_t>::max() / 4)
            return std::unexpected("unsupported GGUF tensor type or offset");
        if (offset > std::numeric_limits<std::uint64_t>::max() - elements * 4)
            return std::unexpected("GGUF tensor offset overflows");
        result.tensor_offsets.emplace(name, offset);
        result.tensor_shapes.emplace(name, std::move(shapes));
        max_tensor_end = std::max(max_tensor_end, offset + elements * 4);
    }
    const auto directory_end = static_cast<std::uint64_t>(in.tellg());
    if (directory_end == std::numeric_limits<std::uint64_t>::max()) return std::unexpected("invalid GGUF tensor directory");
    const auto data_start = (directory_end + 31U) & ~std::uint64_t{31U};
    in.seekg(0, std::ios::end);
    const auto file_end = static_cast<std::uint64_t>(in.tellg());
    if (file_end < data_start || max_tensor_end > file_end - data_start)
        return std::unexpected("GGUF tensor data is truncated");
    result.tensor_count = tensor_count;
    result.tensor_data_offset = data_start;
    return result;
}

std::expected<void, std::string> validate_motion_gguf(const gguf_file &file) {
    const auto architecture = file.strings.find("general.architecture");
    if (architecture == file.strings.end() || architecture->second != "kimodo-motion")
        return std::unexpected("GGUF is not a Kimodo motion model");
    const auto format = file.uints.find("kimodo.format_version");
    if (format == file.uints.end() || format->second != 1)
        return std::unexpected("unsupported Kimodo motion GGUF format");
    const auto skeleton = file.strings.find("kimodo.skeleton");
    if (skeleton == file.strings.end() || !find_skeleton(skeleton->second))
        return std::unexpected("motion GGUF has an unsupported skeleton");
    const auto &spec = *find_skeleton(skeleton->second);
    const auto motion_dim = file.uints.find("kimodo.motion_dim");
    const auto body_dim = file.uints.find("kimodo.body_dim");
    if (motion_dim == file.uints.end() || motion_dim->second != spec.motion_dim() ||
        body_dim == file.uints.end() || body_dim->second != spec.body_dim())
        return std::unexpected("motion GGUF dimensions do not match its skeleton");
    const auto width = file.uints.find("kimodo.text_embedding_width");
    if (width == file.uints.end() || width->second != 4096)
        return std::unexpected("motion GGUF has incompatible text embedding width");

    // Required hardcoded runtime constants.  Missing keys are rejected (not
    // silently defaulted) so a truncated or foreign model fails loudly.
    const auto require_uint = [&](const char *key, std::uint64_t expected)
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
    if (!(checked = require_uint("kimodo.global_root_dim", 5))) return std::unexpected(checked.error());
    if (!(checked = require_uint("kimodo.local_root_dim", 4))) return std::unexpected(checked.error());
    if (!(checked = require_uint("kimodo.hidden_size", 1024))) return std::unexpected(checked.error());
    if (!(checked = require_uint("kimodo.layers", 16))) return std::unexpected(checked.error());
    if (!(checked = require_uint("kimodo.heads", 8))) return std::unexpected(checked.error());
    if (!(checked = require_uint("kimodo.feed_forward_size", 2048))) return std::unexpected(checked.error());
    if (!(checked = require_uint("kimodo.num_text_tokens", 50))) return std::unexpected(checked.error());
    if (!(checked = require_uint("kimodo.base_diffusion_steps", 1000))) return std::unexpected(checked.error());

    // Structural switches recorded by the converter.  Missing keys are
    // accepted for legacy GGUFs with a warning (the released configs use the
    // legacy defaults); any present unsupported value is rejected.  The
    // text-mask path is not implemented in this runtime, so use_text_mask=true
    // is always rejected instead of silently changing attention semantics.
    std::string legacy_defaults;
    const auto has_other_type = [&](const char *key) {
        return file.uints.contains(key) || file.floats.contains(key) || file.bools.contains(key);
    };
    const auto activation = file.strings.find("kimodo.activation");
    if (activation == file.strings.end()) {
        if (has_other_type("kimodo.activation"))
            return std::unexpected("motion GGUF kimodo.activation has an unsupported metadata type");
        legacy_defaults += " kimodo.activation=gelu";
    } else if (activation->second != "gelu")
        return std::unexpected("motion GGUF kimodo.activation=" + activation->second +
                               " is unsupported (the runtime requires gelu)");
    const auto norm_order = file.strings.find("kimodo.norm_order");
    if (norm_order == file.strings.end()) {
        if (has_other_type("kimodo.norm_order"))
            return std::unexpected("motion GGUF kimodo.norm_order has an unsupported metadata type");
        legacy_defaults += " kimodo.norm_order=post";
    } else if (norm_order->second != "post")
        return std::unexpected("motion GGUF kimodo.norm_order=" + norm_order->second +
                               " is unsupported (the runtime requires post, i.e. upstream norm_first=false)");
    const auto mask_mode = file.strings.find("kimodo.motion_mask_mode");
    if (mask_mode == file.strings.end()) {
        if (has_other_type("kimodo.motion_mask_mode"))
            return std::unexpected("motion GGUF kimodo.motion_mask_mode has an unsupported metadata type");
        legacy_defaults += " kimodo.motion_mask_mode=concat";
    } else if (mask_mode->second != "concat")
        return std::unexpected("motion GGUF kimodo.motion_mask_mode=" + mask_mode->second +
                               " is unsupported (the runtime requires concat)");
    const auto use_text_mask = file.bools.find("kimodo.use_text_mask");
    if (use_text_mask == file.bools.end()) {
        if (file.strings.contains("kimodo.use_text_mask") ||
            file.uints.contains("kimodo.use_text_mask") ||
            file.floats.contains("kimodo.use_text_mask"))
            return std::unexpected("motion GGUF kimodo.use_text_mask has an unsupported metadata type");
        legacy_defaults += " kimodo.use_text_mask=false";
    } else if (use_text_mask->second)
        return std::unexpected("motion GGUF kimodo.use_text_mask=true is unsupported "
                               "(the runtime only implements the released use_text_mask=false path)");
    if (!legacy_defaults.empty())
        std::fprintf(stderr, "kimodo: warning: motion GGUF has no%s metadata; assuming legacy "
                             "defaults\n", legacy_defaults.c_str());

    if (file.tensor_count != 414)
        return std::unexpected("motion GGUF has an unexpected tensor count");
    const std::uint64_t hidden = 1024, feed_forward = 2048;
    const std::uint64_t joints_dim = spec.motion_dim(), body_width = spec.body_dim();
    const auto expect_shape = [&](const std::string &name,
                                  std::vector<std::uint64_t> expected_shape)
        -> std::expected<void, std::string> {
        const auto found = file.tensor_shapes.find(name);
        if (found == file.tensor_shapes.end() || !file.tensor_names.contains(name))
            return std::unexpected("motion GGUF is missing tensor " + name);
        if (found->second != expected_shape)
            return std::unexpected("motion GGUF tensor " + name + " has an unsupported shape");
        return {};
    };
    for (const char *stage_name : {"root_model", "body_model"}) {
        const std::string stage(stage_name);
        const bool is_root = stage == "root_model";
        const std::uint64_t input_width = is_root ? 2 * joints_dim : 2 * joints_dim - 1;
        const std::uint64_t output_width = is_root ? 5 : body_width;
        if (!(checked = expect_shape(stage + ".embed_text.weight", {4096, hidden}))) return std::unexpected(checked.error());
        if (!(checked = expect_shape(stage + ".embed_text.bias", {hidden}))) return std::unexpected(checked.error());
        if (!(checked = expect_shape(stage + ".input_linear.weight", {input_width, hidden}))) return std::unexpected(checked.error());
        if (!(checked = expect_shape(stage + ".input_linear.bias", {hidden}))) return std::unexpected(checked.error());
        if (!(checked = expect_shape(stage + ".output_linear.weight", {hidden, output_width}))) return std::unexpected(checked.error());
        if (!(checked = expect_shape(stage + ".output_linear.bias", {output_width}))) return std::unexpected(checked.error());
        if (!(checked = expect_shape(stage + ".linear_first_heading_angle.weight", {2, hidden}))) return std::unexpected(checked.error());
        if (!(checked = expect_shape(stage + ".linear_first_heading_angle.bias", {hidden}))) return std::unexpected(checked.error());
        if (!(checked = expect_shape(stage + ".embed_timestep.time_embed.0.weight", {hidden, hidden}))) return std::unexpected(checked.error());
        if (!(checked = expect_shape(stage + ".embed_timestep.time_embed.0.bias", {hidden}))) return std::unexpected(checked.error());
        if (!(checked = expect_shape(stage + ".embed_timestep.time_embed.2.weight", {hidden, hidden}))) return std::unexpected(checked.error());
        if (!(checked = expect_shape(stage + ".embed_timestep.time_embed.2.bias", {hidden}))) return std::unexpected(checked.error());
        for (unsigned layer = 0; layer < 16; ++layer) {
            const std::string prefix = stage + ".seqTransEncoder.layers." +
                                       std::to_string(layer) + ".";
            if (!(checked = expect_shape(prefix + "linear1.weight", {hidden, feed_forward}))) return std::unexpected(checked.error());
            if (!(checked = expect_shape(prefix + "linear1.bias", {feed_forward}))) return std::unexpected(checked.error());
            if (!(checked = expect_shape(prefix + "linear2.weight", {feed_forward, hidden}))) return std::unexpected(checked.error());
            if (!(checked = expect_shape(prefix + "linear2.bias", {hidden}))) return std::unexpected(checked.error());
            if (!(checked = expect_shape(prefix + "norm1.weight", {hidden}))) return std::unexpected(checked.error());
            if (!(checked = expect_shape(prefix + "norm1.bias", {hidden}))) return std::unexpected(checked.error());
            if (!(checked = expect_shape(prefix + "norm2.weight", {hidden}))) return std::unexpected(checked.error());
            if (!(checked = expect_shape(prefix + "norm2.bias", {hidden}))) return std::unexpected(checked.error());
            if (!(checked = expect_shape(prefix + "self_attn.in_proj_weight", {hidden, 3 * hidden}))) return std::unexpected(checked.error());
            if (!(checked = expect_shape(prefix + "self_attn.in_proj_bias", {3 * hidden}))) return std::unexpected(checked.error());
            if (!(checked = expect_shape(prefix + "self_attn.out_proj.weight", {hidden, hidden}))) return std::unexpected(checked.error());
            if (!(checked = expect_shape(prefix + "self_attn.out_proj.bias", {hidden}))) return std::unexpected(checked.error());
        }
    }
    if (!(checked = expect_shape("stats.global_root.mean", {5}))) return std::unexpected(checked.error());
    if (!(checked = expect_shape("stats.global_root.std", {5}))) return std::unexpected(checked.error());
    if (!(checked = expect_shape("stats.local_root.mean", {4}))) return std::unexpected(checked.error());
    if (!(checked = expect_shape("stats.local_root.std", {4}))) return std::unexpected(checked.error());
    if (!(checked = expect_shape("stats.body.mean", {body_width}))) return std::unexpected(checked.error());
    if (!(checked = expect_shape("stats.body.std", {body_width}))) return std::unexpected(checked.error());
    return {};
}

std::expected<std::vector<float>, std::string> read_gguf_f32_tensor(
    std::string_view path, const gguf_file &file, std::string_view name) {
    const std::string key(name);
    const auto shape = file.tensor_shapes.find(key);
    const auto offset = file.tensor_offsets.find(key);
    if (shape == file.tensor_shapes.end() || offset == file.tensor_offsets.end())
        return std::unexpected("GGUF tensor is missing: " + key);
    std::uint64_t elements = 1;
    for (const std::uint64_t extent : shape->second) {
        if (extent == 0 || elements > std::numeric_limits<std::uint64_t>::max() / extent)
            return std::unexpected("invalid GGUF tensor shape: " + key);
        elements *= extent;
    }
    if (elements > (std::uint64_t{1} << 28))
        return std::unexpected("GGUF tensor is too large to read as metadata: " + key);
    if (offset->second > std::numeric_limits<std::uint64_t>::max() - file.tensor_data_offset)
        return std::unexpected("GGUF tensor offset overflows: " + key);
    std::ifstream input(std::string(path), std::ios::binary);
    if (!input) return std::unexpected("cannot open GGUF file");
    input.seekg(static_cast<std::streamoff>(file.tensor_data_offset + offset->second));
    if (!input) return std::unexpected("GGUF tensor offset is invalid: " + key);
    std::vector<float> values(static_cast<std::size_t>(elements));
    if (!values.empty()) {
        input.read(reinterpret_cast<char *>(values.data()),
                   static_cast<std::streamsize>(values.size() * sizeof(float)));
        if (!input) return std::unexpected("short GGUF tensor data: " + key);
    }
    return values;
}

std::expected<void, std::string> validate_text_gguf(const gguf_file &file) {
    const auto architecture = file.strings.find("general.architecture");
    if (architecture == file.strings.end() || architecture->second != "kimodo-llm2vec")
        return std::unexpected("GGUF is not a Kimodo LLM2Vec model");
    const auto width = file.uints.find("kimodo.text_embedding_width");
    if (width == file.uints.end() || width->second != 4096)
        return std::unexpected("text GGUF has incompatible embedding width");
    return {};
}

} // namespace kimodo::detail
