// Model-free bit-exact tests for the text-encoder sparse token-embedding
// selection optimization (HEAD 74d63db: "sparse token_embedding row loading
// for prompt ids" + direct host reads).
//
// The test includes the production translation unit directly so it can call
// the internal `open_embedding_selection()` entry point without modifying the
// encoder source or exposing internals in a public header.  It creates tiny
// synthetic single-tensor GGUF files (F32, Q8_0 and Q4_K token_embedding
// tables), selects duplicate/out-of-order prompt ids, and verifies:
//   * the compact table contains the exact source rows in first-seen order and
//     the row-index mapping is correct;
//   * ggml_get_rows over the compacted sparse table is bit-identical to
//     ggml_get_rows over the full dense table for every dtype;
//   * out-of-range ids decline the sparse path and fall back to the dense
//     loader with the identity mapping.

#include "../src/llm_text_encoder.cpp"

#include <ggml-backend.h>
#include <ggml-cpu.h>
#include <gguf.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int64_t kHidden = 4096;
constexpr int64_t kVocab = 16;

struct gguf_file_owner {
    gguf_context *context = nullptr;
    ~gguf_file_owner() { if (context) gguf_free(context); }
};

struct tensor_context_owner {
    ggml_context *context = nullptr;
    ~tensor_context_owner() { if (context) ggml_free(context); }
};

struct backend_buffer_owner {
    ggml_backend_buffer_t buffer = nullptr;
    ~backend_buffer_owner() { if (buffer) ggml_backend_buffer_free(buffer); }
};

struct backend_owner {
    ggml_backend_t backend = nullptr;
    ~backend_owner() { if (backend) ggml_backend_free(backend); }
};

void require(bool condition, const std::string &message) {
    if (!condition) throw std::runtime_error(message);
}

// A small deterministic table whose rows are distinguishable byte-wise.
std::vector<float> make_table(float scale) {
    std::vector<float> values(static_cast<std::size_t>(kVocab * kHidden));
    for (int64_t row = 0; row < kVocab; ++row) {
        for (int64_t column = 0; column < kHidden; ++column) {
            values[static_cast<std::size_t>(row * kHidden + column)] =
                scale * (static_cast<float>((row * 37 + column * 11) % 251) - 125.f);
        }
    }
    // Include signed zero and a tiny subnormal to make byte-exact transfers
    // observable (finite values keep the graph math deterministic).
    values[3] = -0.0f;
    values[5] = 1.0e-40f;
    return values;
}

std::vector<std::uint8_t> encode_payload(ggml_type type, const std::vector<float> &table) {
    if (type == GGML_TYPE_F32) {
        std::vector<std::uint8_t> bytes(table.size() * sizeof(float));
        std::memcpy(bytes.data(), table.data(), bytes.size());
        return bytes;
    }
    const int64_t rows = kVocab;
    const std::size_t row_size = ggml_row_size(type, kHidden);
    std::vector<std::uint8_t> bytes(row_size * static_cast<std::size_t>(rows));
    const std::size_t written = ggml_quantize_chunk(
        type, table.data(), bytes.data(), 0, rows, kHidden, nullptr);
    require(written == bytes.size(),
            "quantization wrote " + std::to_string(written) + " bytes, expected " +
                std::to_string(bytes.size()));
    return bytes;
}

std::filesystem::path write_embedding_gguf(const char *name, ggml_type type,
                                           const std::vector<std::uint8_t> &payload) {
    tensor_context_owner descriptor;
    descriptor.context = ggml_init({4ULL * 1024ULL * 1024ULL, nullptr, true});
    require(descriptor.context != nullptr, "cannot allocate descriptor context");
    ggml_tensor *tensor = ggml_new_tensor_2d(descriptor.context, type, kHidden, kVocab);
    require(tensor != nullptr, "cannot create descriptor tensor");
    ggml_set_name(tensor, "token_embedding.weight");
    require(static_cast<std::size_t>(ggml_nbytes(tensor)) == payload.size(),
            "payload size does not match descriptor");
    gguf_file_owner file;
    file.context = gguf_init_empty();
    require(file.context != nullptr, "cannot allocate GGUF context");
    gguf_add_tensor(file.context, tensor);
    gguf_set_tensor_data(file.context, "token_embedding.weight", payload.data());
    const auto path = std::filesystem::temp_directory_path() / name;
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
    require(gguf_write_to_file(file.context, path.string().c_str(), false),
            "cannot write synthetic GGUF");
    return path;
}

std::vector<std::uint8_t> tensor_bytes(ggml_tensor *tensor) {
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(ggml_nbytes(tensor)));
    ggml_backend_tensor_get(tensor, bytes.data(), 0, bytes.size());
    return bytes;
}

std::vector<float> run_get_rows(ggml_backend_t backend, ggml_tensor *weights,
                                const std::vector<std::int32_t> &ids) {
    tensor_context_owner graph_context;
    graph_context.context = ggml_init({2ULL * 1024ULL * 1024ULL, nullptr, true});
    require(graph_context.context != nullptr, "cannot allocate embedding graph context");
    ggml_tensor *indices =
        ggml_new_tensor_1d(graph_context.context, GGML_TYPE_I32, static_cast<int64_t>(ids.size()));
    require(indices != nullptr, "cannot create index tensor");
    ggml_set_input(indices);
    ggml_tensor *output = ggml_get_rows(graph_context.context, weights, indices);
    require(output != nullptr, "ggml_get_rows failed");
    ggml_cgraph *graph = ggml_new_graph(graph_context.context);
    ggml_build_forward_expand(graph, output);
    backend_buffer_owner buffer;
    buffer.buffer = ggml_backend_alloc_ctx_tensors(graph_context.context, backend);
    require(buffer.buffer != nullptr, "cannot allocate embedding graph buffer");
    ggml_backend_tensor_set(indices, ids.data(), 0, ids.size() * sizeof(std::int32_t));
    require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
            "embedding graph compute failed");
    std::vector<float> values(static_cast<std::size_t>(ggml_nelements(output)));
    ggml_backend_tensor_get(output, values.data(), 0, values.size() * sizeof(float));
    return values;
}

void require_bytes_equal(const std::vector<std::uint8_t> &actual,
                         const std::vector<std::uint8_t> &expected,
                         const char *label) {
    require(actual.size() == expected.size(), std::string(label) + " size mismatch");
    require(actual.empty() || std::memcmp(actual.data(), expected.data(), actual.size()) == 0,
            std::string(label) + " is not byte-identical");
}

void test_dtype(ggml_backend_t backend, ggml_type type, const char *label,
                const std::filesystem::path &directory) {
    const auto table = make_table(type == GGML_TYPE_F32 ? 0.015625f : 0.125f);
    const auto payload = encode_payload(type, table);
    const auto path = write_embedding_gguf(
        (std::string("kimodo-sparse-embedding-") + label + ".gguf").c_str(), type, payload);

    const std::vector<std::int32_t> ids{5, 2, 5, 12, 0, 5, 2, 12};
    const std::vector<std::int32_t> unique_order{5, 2, 12, 0};
    const std::vector<std::int32_t> expected_mapping{0, 1, 0, 2, 3, 0, 1, 2};

    auto selection = kimodo::detail::open_embedding_selection(path, backend, ids);
    require(selection.weights != nullptr, std::string(label) + ": sparse selection returned null");
    require(selection.row_indices == expected_mapping,
            std::string(label) + ": sparse row-index mapping mismatch (" +
                std::to_string(selection.row_indices.size()) + " entries)");
    ggml_tensor *compact = selection.weights->tensor("token_embedding.weight");
    require(compact != nullptr, std::string(label) + ": compact tensor missing");
    require(compact->ne[0] == kHidden && compact->ne[1] == static_cast<int64_t>(unique_order.size()),
            std::string(label) + ": compact tensor shape mismatch");

    // Compare compact tensor bytes to the source rows in first-seen order.
    const std::size_t row_size = ggml_row_size(type, kHidden);
    std::vector<std::uint8_t> expected_compact;
    for (const std::int32_t row : unique_order) {
        expected_compact.insert(
            expected_compact.end(),
            payload.begin() + static_cast<std::ptrdiff_t>(row * row_size),
            payload.begin() + static_cast<std::ptrdiff_t>((row + 1) * row_size));
    }
    require_bytes_equal(tensor_bytes(compact), expected_compact,
                        (std::string(label) + " compact row bytes").c_str());

    // Dense reference: the full table in a backend buffer.
    tensor_context_owner dense_context;
    dense_context.context = ggml_init({4ULL * 1024ULL * 1024ULL, nullptr, true});
    require(dense_context.context != nullptr, "cannot allocate dense descriptor");
    ggml_tensor *dense =
        ggml_new_tensor_2d(dense_context.context, type, kHidden, kVocab);
    require(dense != nullptr, "cannot create dense tensor");
    backend_buffer_owner dense_buffer;
    dense_buffer.buffer = ggml_backend_alloc_ctx_tensors(dense_context.context, backend);
    require(dense_buffer.buffer != nullptr, "cannot allocate dense buffer");
    ggml_backend_tensor_set(dense, payload.data(), 0, payload.size());
    require_bytes_equal(tensor_bytes(dense), payload, (std::string(label) + " dense bytes").c_str());

    const std::vector<float> dense_values = run_get_rows(backend, dense, ids);
    const std::vector<float> sparse_values =
        run_get_rows(backend, compact, selection.row_indices);
    require(dense_values.size() == sparse_values.size(),
            std::string(label) + ": embedding output size mismatch");
    require(std::memcmp(dense_values.data(), sparse_values.data(),
                        dense_values.size() * sizeof(float)) == 0,
            std::string(label) + ": sparse vs dense token embedding output is not bit-exact");

    std::printf("sparse token embedding %s: %zu ids -> %zu rows, bit-exact\n",
                label, ids.size(), unique_order.size());

    // Out-of-range ids must not take the sparse path: the selection falls back
    // to the dense component with the identity row mapping.
    const std::vector<std::int32_t> bad_ids{5, static_cast<std::int32_t>(kVocab), 2};
    auto fallback = kimodo::detail::open_embedding_selection(path, backend, bad_ids);
    require(fallback.weights != nullptr, std::string(label) + ": fallback selection returned null");
    require(fallback.row_indices == bad_ids,
            std::string(label) + ": fallback mapping is not the identity");
    ggml_tensor *dense_fallback = fallback.weights->tensor("token_embedding.weight");
    require(dense_fallback != nullptr && dense_fallback->ne[1] == kVocab,
            std::string(label) + ": fallback did not load the dense embedding table");
    require_bytes_equal(tensor_bytes(dense_fallback), payload,
                        (std::string(label) + " fallback dense bytes").c_str());

    std::error_code ignored;
    std::filesystem::remove(path, ignored);
    (void)directory;
}

} // namespace

int main() try {
    backend_owner backend;
    backend.backend = ggml_backend_cpu_init();
    require(backend.backend != nullptr, "cannot initialize CPU backend");
    ggml_backend_cpu_set_n_threads(backend.backend, 2);
    test_dtype(backend.backend, GGML_TYPE_F32, "F32", std::filesystem::temp_directory_path());
    test_dtype(backend.backend, GGML_TYPE_Q8_0, "Q8_0", std::filesystem::temp_directory_path());
    test_dtype(backend.backend, GGML_TYPE_Q4_K, "Q4_K", std::filesystem::temp_directory_path());
    std::printf("text_embedding_sparse_test: all tests passed\n");
    return 0;
} catch (const std::exception &error) {
    std::fprintf(stderr, "text_embedding_sparse_test FAILED: %s\n", error.what());
    return 1;
}
