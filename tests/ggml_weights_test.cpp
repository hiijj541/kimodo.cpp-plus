#include "ggml_weights.hpp"

#include <cstdio>
#include <filesystem>

int main(int argc, char **argv) {
    if (argc != 2) { std::fprintf(stderr, "usage: kimodo-ggml-weights-test MODEL.gguf\n"); return 2; }
    // A missing/unconfigured model path is a fixture skip (ctest SKIP 77), not
    // a test failure; a present but corrupt GGUF still fails below.
    std::error_code error;
    if (!std::filesystem::is_regular_file(argv[1], error)) {
        std::printf("kimodo-ggml-weights-test: skipped (model file is missing: %s)\n", argv[1]);
        return 77;
    }
    kimodo::detail::configure_backend_environment();
    auto weights = kimodo::detail::ggml_motion_weights::load(argv[1]);
    if (!weights) { std::fprintf(stderr, "%s\n", weights.error().c_str()); return 1; }
    if (!(*weights)->tensor("root_model.input_linear.weight") || !(*weights)->tensor("body_model.output_linear.bias")) {
        std::fprintf(stderr, "expected motion tensors missing after GGML load\n"); return 1;
    }
    return 0;
}
