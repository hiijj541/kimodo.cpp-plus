#pragma once

#include <cstdint>
#include <expected>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace kimodo::detail {

struct gguf_file {
    std::unordered_map<std::string, std::string> strings;
    std::unordered_map<std::string, std::uint64_t> uints;
    std::uint64_t tensor_count = 0;
    std::unordered_set<std::string> tensor_names;
    // Additive (kimodo.cpp-plus T8): scalar F32/BOOL metadata.  Both maps are
    // empty for files that do not carry those metadata types, so existing
    // callers that only read strings/uints are unaffected.
    std::unordered_map<std::string, float> floats;
    std::unordered_map<std::string, bool> bools;
    // Tensor directory details recorded by the header parser: GGML dimension
    // extents (ne[0], ne[1], ...; the contiguous dimension first), the relative
    // tensor byte offsets and the aligned start of the tensor data region.
    // validate_motion_gguf checks the whitelist of expected shapes against
    // these, and read_gguf_f32_tensor reads small metadata tensors directly
    // without loading the full weight set.
    std::unordered_map<std::string, std::vector<std::uint64_t>> tensor_shapes;
    std::unordered_map<std::string, std::uint64_t> tensor_offsets;
    std::uint64_t tensor_data_offset = 0;
};

std::expected<gguf_file, std::string> read_gguf_header(std::string_view path);
std::expected<void, std::string> validate_motion_gguf(const gguf_file &file);
std::expected<void, std::string> validate_text_gguf(const gguf_file &file);
std::expected<std::vector<float>, std::string> read_gguf_f32_tensor(
    std::string_view path, const gguf_file &file, std::string_view name);

} // namespace kimodo::detail
