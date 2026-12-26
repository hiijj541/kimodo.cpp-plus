// Bit-exactness regression test for the F32 weight-stationary mul_mat path.
//
// Runs a matrix of supported and edge-case ggml F32 matmuls twice in separate
// processes: the parent uses the default optimized path, while a forked child
// sets GGML_CPU_DISABLE_F32_WEIGHT_STATIONARY=1 to force the previous 16-column
// chunking inside the same binary.  Every output is compared byte-for-byte.
//
// Covered shapes include the motion-transformer projections (K=1024/2048,
// 1..8 threads, N spanning 16..404 columns), odd row/column sizes, K=738
// (generic non-multiple-of-16 dot path), 3D column grouping across ne1
// boundaries, 4D broadcast columns, a non-contiguous src1 view, and shapes
// deliberately left on the old plan (K=4096, small weight matrices, nr1<=16).

#include <ggml.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#    include <sys/wait.h>
#    include <unistd.h>
#endif

namespace {

void require(bool condition, const std::string & message) {
    if (!condition) throw std::runtime_error("check failed: " + message);
}

enum class layout_kind { plain, columns_3d, broadcast_4d, noncontiguous_src1 };

struct matmul_case {
    std::string name;
    int64_t M = 0;    // weight rows = output rows
    int64_t N = 0;    // activation columns
    int64_t K = 0;    // dot length
    int threads = 4;
    layout_kind layout = layout_kind::plain;
    std::uint64_t seed = 0; // 0 => derive from case index
};

struct case_buffer {
    std::string name;
    std::vector<std::uint8_t> bytes;
};

std::vector<matmul_case> test_cases() {
    return {
        {"qkv_motion_n136", 3072, 136, 1024, 4, layout_kind::plain},
        {"out_proj_n136", 1024, 136, 1024, 4, layout_kind::plain},
        {"linear1_n136", 2048, 136, 1024, 4, layout_kind::plain},
        {"linear2_k2048_n136", 1024, 136, 2048, 4, layout_kind::plain},
        {"out_proj_n404", 1024, 404, 1024, 4, layout_kind::plain},
        {"linear2_n404", 1024, 404, 2048, 4, layout_kind::plain},
        {"input_linear_k738", 1024, 136, 738, 4, layout_kind::plain},
        {"odd_rows_cols", 267, 33, 1024, 4, layout_kind::plain},
        {"odd_cols_17", 1000, 17, 1024, 4, layout_kind::plain},
        {"threads_1", 2048, 136, 1024, 1, layout_kind::plain, 777},
        {"threads_4", 2048, 136, 1024, 4, layout_kind::plain, 777},
        {"threads_8", 2048, 136, 1024, 8, layout_kind::plain, 777},
        {"columns_3d_n201", 1024, 67 * 3, 1024, 4, layout_kind::columns_3d},
        {"broadcast_4d", 1024, 17, 1024, 4, layout_kind::broadcast_4d},
        {"noncontiguous_src1", 1024, 136, 1024, 4, layout_kind::noncontiguous_src1},
        {"excluded_k4096", 1024, 100, 4096, 4, layout_kind::plain},
        {"excluded_small_weight", 16, 33, 1024, 4, layout_kind::plain},
        {"excluded_k2_heading", 1024, 33, 2, 4, layout_kind::plain},
        {"excluded_n16", 1024, 16, 1024, 4, layout_kind::plain},
    };
}

class xorshift {
public:
    explicit xorshift(std::uint64_t seed) : state_(seed ? seed : 1) {}
    std::uint32_t next() {
        state_ ^= state_ << 13;
        state_ ^= state_ >> 7;
        state_ ^= state_ << 17;
        return static_cast<std::uint32_t>(state_ >> 32);
    }
    float uniform() {
        const std::int64_t value = static_cast<std::int64_t>(next() >> 11) - (1 << 20);
        return static_cast<float>(value) / static_cast<float>(1 << 20);
    }
private:
    std::uint64_t state_;
};

std::vector<float> make_input(std::size_t count, std::uint64_t seed) {
    std::vector<float> values(count);
    xorshift random(seed * 0x9e3779b97f4a7c15ULL + 0x1234567ULL);
    for (std::size_t i = 0; i < count; ++i) values[i] = random.uniform();
    if (count > 0) values[0] = -0.0f;
    if (count > 1) values[1] = 1.0e-40f;
    if (count > 2) values[2] = -1.0e-30f;
    if (count > 3) values[3] = 3.0e30f;
    return values;
}

std::vector<std::uint8_t> run_case(const matmul_case & spec, std::size_t index) {
    const std::uint64_t base_seed = spec.seed != 0 ? spec.seed : static_cast<std::uint64_t>(index + 1);
    ggml_backend_t backend = ggml_backend_cpu_init();
    require(backend != nullptr, spec.name + ": backend init");
    ggml_backend_cpu_set_n_threads(backend, spec.threads);
    auto backend_owner = std::unique_ptr<std::remove_pointer_t<ggml_backend_t>, decltype(&ggml_backend_free)>(
        backend, ggml_backend_free);

    const int64_t seq = spec.layout == layout_kind::columns_3d ? (spec.N / 3) : spec.N;
    const int64_t rows = spec.layout == layout_kind::columns_3d ? 3 : 1;
    const int64_t bcast_n2 = spec.layout == layout_kind::broadcast_4d ? 2 : 1;
    const int64_t bcast_n3 = spec.layout == layout_kind::broadcast_4d ? 3 : 1;
    const int64_t extra_storage = spec.layout == layout_kind::noncontiguous_src1 ? 7 : 0;

    const std::size_t a_values = static_cast<std::size_t>(spec.M * spec.K);
    const std::size_t b_values = static_cast<std::size_t>(
        (spec.K + extra_storage) * spec.N * bcast_n2 * bcast_n3);
    int64_t out_rows = spec.M;
    int64_t out_cols = spec.N;
    int64_t out_d2 = 1;
    int64_t out_d3 = 1;
    if (spec.layout == layout_kind::columns_3d) {
        out_cols = seq;
        out_d2 = rows;
    } else if (spec.layout == layout_kind::broadcast_4d) {
        out_cols = spec.N;
        out_d2 = bcast_n2;
        out_d3 = bcast_n3;
    }
    const std::size_t out_values = static_cast<std::size_t>(
        out_rows * out_cols * out_d2 * out_d3);

    const std::size_t context_bytes =
        (a_values + b_values + out_values) * sizeof(float) + 32u * 1024u * 1024u;
    ggml_context * ctx = ggml_init({context_bytes, nullptr, true});
    require(ctx != nullptr, spec.name + ": context init");
    auto context_owner = std::unique_ptr<ggml_context, decltype(&ggml_free)>(ctx, ggml_free);

    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, spec.K, spec.M);
    require(a != nullptr, spec.name + ": create weight tensor");
    ggml_set_input(a);

    std::vector<float> b_vec;
    ggml_tensor * b = nullptr;
    ggml_tensor * b_input = nullptr;
    if (spec.layout == layout_kind::plain ||
        spec.layout == layout_kind::noncontiguous_src1) {
        if (extra_storage == 0) {
            b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, spec.K, spec.N);
            require(b != nullptr, spec.name + ": create activation tensor");
            ggml_set_input(b);
            b_input = b;
        } else {
            ggml_tensor * storage = ggml_new_tensor_2d(
                ctx, GGML_TYPE_F32, spec.K + extra_storage, spec.N);
            require(storage != nullptr, spec.name + ": create padded activation");
            ggml_set_input(storage);
            b = ggml_view_2d(ctx, storage, spec.K, spec.N,
                             static_cast<std::size_t>(spec.K + extra_storage) * sizeof(float), 0);
            require(b != nullptr, spec.name + ": create noncontiguous view");
            b_input = storage;
        }
        b_vec = make_input(b_values, 1000 + base_seed);
    } else if (spec.layout == layout_kind::columns_3d) {
        b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, spec.K, seq, rows);
        require(b != nullptr, spec.name + ": create 3d activation");
        ggml_set_input(b);
        b_input = b;
        b_vec = make_input(b_values, 1000 + base_seed);
    } else {
        b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, spec.K, spec.N, bcast_n2, bcast_n3);
        require(b != nullptr, spec.name + ": create 4d activation");
        ggml_set_input(b);
        b_input = b;
        b_vec = make_input(b_values, 1000 + base_seed);
    }
    std::vector<float> a_vec = make_input(a_values, base_seed);

    ggml_tensor * out = ggml_mul_mat(ctx, a, b);
    require(out != nullptr, spec.name + ": mul_mat");
    require(static_cast<std::size_t>(ggml_nelements(out)) == out_values,
            spec.name + ": output element count");
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    require(buffer != nullptr, spec.name + ": allocate graph buffer");
    auto buffer_owner = std::unique_ptr<std::remove_pointer_t<ggml_backend_buffer_t>,
        decltype(&ggml_backend_buffer_free)>(buffer, ggml_backend_buffer_free);
    ggml_backend_tensor_set(a, a_vec.data(), 0, a_vec.size() * sizeof(float));
    ggml_backend_tensor_set(b_input, b_vec.data(), 0, b_vec.size() * sizeof(float));
    require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
            spec.name + ": graph compute");
    std::vector<std::uint8_t> raw(out_values * sizeof(float));
    ggml_backend_tensor_get(out, raw.data(), 0, raw.size());
    return raw;
}

std::vector<case_buffer> compute_all() {
    std::vector<case_buffer> results;
    const auto cases = test_cases();
    for (std::size_t i = 0; i < cases.size(); ++i) {
        results.push_back({cases[i].name, run_case(cases[i], i)});
    }
    return results;
}

void write_results(const std::filesystem::path & path) {
    const auto results = compute_all();
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(output), "open result file");
    const std::uint64_t count = results.size();
    output.write(reinterpret_cast<const char *>(&count), sizeof(count));
    for (const auto & result : results) {
        const std::uint64_t name_size = result.name.size();
        const std::uint64_t data_size = result.bytes.size();
        output.write(reinterpret_cast<const char *>(&name_size), sizeof(name_size));
        output.write(result.name.data(), static_cast<std::streamsize>(name_size));
        output.write(reinterpret_cast<const char *>(&data_size), sizeof(data_size));
        output.write(reinterpret_cast<const char *>(result.bytes.data()),
                     static_cast<std::streamsize>(data_size));
    }
    require(static_cast<bool>(output), "write result file");
}

std::vector<case_buffer> read_results(const std::filesystem::path & path) {
    std::ifstream input(path, std::ios::binary);
    require(static_cast<bool>(input), "open emitted results");
    std::uint64_t count = 0;
    input.read(reinterpret_cast<char *>(&count), sizeof(count));
    require(static_cast<bool>(input), "read count");
    std::vector<case_buffer> results;
    for (std::uint64_t i = 0; i < count; ++i) {
        std::uint64_t name_size = 0, data_size = 0;
        input.read(reinterpret_cast<char *>(&name_size), sizeof(name_size));
        std::string name(static_cast<std::size_t>(name_size), '\0');
        input.read(name.data(), static_cast<std::streamsize>(name_size));
        input.read(reinterpret_cast<char *>(&data_size), sizeof(data_size));
        std::vector<std::uint8_t> bytes(static_cast<std::size_t>(data_size));
        input.read(reinterpret_cast<char *>(bytes.data()),
                   static_cast<std::streamsize>(data_size));
        require(static_cast<bool>(input), "read emitted case");
        results.push_back({std::move(name), std::move(bytes)});
    }
    return results;
}

} // namespace

int main(int argc, char ** argv) try {
    if (argc == 3 && std::string_view(argv[1]) == "--emit") {
        write_results(argv[2]);
        return 0;
    }
#if defined(__unix__) || defined(__APPLE__)
    std::string self_path;
    {
        std::array<char, 4096> buffer{};
        const ssize_t length = ::readlink("/proc/self/exe", buffer.data(), buffer.size() - 1);
        if (length > 0) self_path.assign(buffer.data(), static_cast<std::size_t>(length));
        else self_path = argv[0];
    }
    const auto stamp = static_cast<unsigned long long>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const auto temp_file = std::filesystem::temp_directory_path() /
        ("kimodo-f32-mul-mat-test-" + std::to_string(static_cast<unsigned long long>(::getpid())) +
         "-" + std::to_string(stamp) + ".bin");
    ::unsetenv("GGML_CPU_DISABLE_F32_WEIGHT_STATIONARY");
    const pid_t child = ::fork();
    require(child >= 0, "fork reference process");
    if (child == 0) {
        ::setenv("GGML_CPU_DISABLE_F32_WEIGHT_STATIONARY", "1", 1);
        ::execl(self_path.c_str(), self_path.c_str(), "--emit", temp_file.c_str(),
                static_cast<char *>(nullptr));
        _exit(127);
    }
    int status = 0;
    require(::waitpid(child, &status, 0) == child, "wait reference process");
    require(WIFEXITED(status) && WEXITSTATUS(status) == 0,
            "reference process (weight-stationary disabled) succeeded");
    const auto expected = read_results(temp_file);
    std::error_code cleanup_ec;
    std::filesystem::remove(temp_file, cleanup_ec);
    const auto actual = compute_all();
    require(actual.size() == expected.size(), "case count matches reference");
    for (std::size_t i = 0; i < actual.size(); ++i) {
        require(actual[i].name == expected[i].name, "case order/name matches");
        require(actual[i].bytes.size() == expected[i].bytes.size(),
                actual[i].name + ": output byte size");
        require(std::memcmp(actual[i].bytes.data(), expected[i].bytes.data(),
                            actual[i].bytes.size()) == 0,
                actual[i].name + ": output bytes differ from weight-stationary-disabled path");
    }
    const std::vector<std::string> thread_names{"threads_1", "threads_4", "threads_8"};
    const auto find_case = [&](const std::string & name) -> const std::vector<std::uint8_t> & {
        for (const auto & entry : actual) if (entry.name == name) return entry.bytes;
        throw std::runtime_error("missing thread case " + name);
    };
    const auto & threads_1 = find_case(thread_names[0]);
    const auto & threads_4 = find_case(thread_names[1]);
    const auto & threads_8 = find_case(thread_names[2]);
    require(threads_1 == threads_4 && threads_1 == threads_8,
            "F32 mul_mat output is thread-count independent (1/4/8)");
    std::cout << "f32 mul_mat bit-exact tests passed: " << actual.size() << " cases (incl. 1/4/8 thread count equality)\n";
    return 0;
#else
    std::cout << "f32 mul_mat cross-process test skipped on this platform\n";
    return 77;
#endif
} catch (const std::exception & error) {
    std::fprintf(stderr, "f32 mul_mat test failed: %s\n", error.what());
    return 1;
}
