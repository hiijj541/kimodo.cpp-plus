// GGUF metadata parser tests for the additive T8 change: scalar FLOAT32 and
// BOOL metadata are now captured in gguf_file::floats / gguf_file::bools
// instead of being skipped, so model loading can validate
// kimodo.normalization_epsilon (and any future float metadata) instead of
// silently using a compiled-in default.  Existing string/integer metadata and
// the validation entry points must keep working unchanged.

#include "gguf.hpp"
#include "synthetic_model.hpp"

#include <kimodo/kimodo.hpp>

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {
template <class T> void put(std::ofstream &out, T value) {
    out.write(reinterpret_cast<const char *>(&value), sizeof(value));
}
void put_string(std::ofstream &out, const char *value) {
    const auto n = static_cast<std::uint64_t>(std::strlen(value));
    put(out, n);
    out.write(value, static_cast<std::streamsize>(n));
}
void put_key_string(std::ofstream &out, const char *key, const char *value) {
    put_string(out, key); put(out, std::uint32_t{8}); put_string(out, value);
}
void put_key_uint(std::ofstream &out, const char *key, std::uint64_t value) {
    put_string(out, key); put(out, std::uint32_t{10}); put(out, value);
}
void put_key_float(std::ofstream &out, const char *key, float value) {
    put_string(out, key); put(out, std::uint32_t{6}); put(out, value);
}
void put_key_bool(std::ofstream &out, const char *key, bool value) {
    put_string(out, key); put(out, std::uint32_t{7});
    put(out, static_cast<std::uint8_t>(value ? 1 : 0));
}
void pad_to_alignment(std::ofstream &out) {
    const auto position = static_cast<std::uint64_t>(out.tellp());
    const auto padding = (32u - position % 32u) % 32u;
    for (std::uint64_t i = 0; i < padding; ++i) put(out, std::uint8_t{0});
}

std::filesystem::path write_fixture(const char *name, bool include_floats,
                                    std::uint64_t declared_metadata) {
    const auto path = std::filesystem::temp_directory_path() / name;
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    assert(out);
    const std::uint64_t count = declared_metadata;
    put(out, std::uint32_t{0x46554747});
    put(out, std::uint32_t{3});
    put(out, std::uint64_t{0});  // tensor_count
    put(out, std::uint64_t{count});
    put_key_string(out, "general.architecture", "kimodo-motion");
    put_key_uint(out, "kimodo.format_version", 1);
    put_key_string(out, "kimodo.skeleton", "smplx22");
    put_key_uint(out, "kimodo.text_embedding_width", 4096);
    put_key_uint(out, "kimodo.motion_dim", 273);
    put_key_uint(out, "kimodo.body_dim", 268);
    put_key_uint(out, "kimodo.fps", 30);
    if (include_floats) {
        put_key_float(out, "kimodo.normalization_epsilon", 1.0e-5f);
        put_key_bool(out, "kimodo.test_bool", true);
    }
    pad_to_alignment(out);
    return path;
}

} // namespace

int main() {
    // 1. Float32 + BOOL metadata is captured; strings/uints are unaffected.
    {
        const auto path = write_fixture("kimodo-gguf-metadata-test.gguf", true, 9);
        auto file = kimodo::detail::read_gguf_header(path.string());
        assert(file);
        assert(file->strings.at("general.architecture") == "kimodo-motion");
        assert(file->strings.at("kimodo.skeleton") == "smplx22");
        assert(file->uints.at("kimodo.format_version") == 1);
        assert(file->uints.at("kimodo.fps") == 30);
        assert(file->floats.count("kimodo.normalization_epsilon") == 1);
        assert(file->floats.at("kimodo.normalization_epsilon") == 1.0e-5f);
        assert(file->bools.count("kimodo.test_bool") == 1);
        assert(file->bools.at("kimodo.test_bool") == true);
        assert(file->floats.count("kimodo.fps") == 0);
        // Metadata validation still runs on the checked file; with no tensors
        // it must fail loudly (unexpected tensor count), not crash.
        const auto valid = kimodo::detail::validate_motion_gguf(*file);
        assert(!valid);
        assert(!valid.error().empty());
        std::filesystem::remove(path);
    }
    // 2. Files without float/bool metadata are unchanged (empty maps).
    {
        const auto path = write_fixture("kimodo-gguf-metadata-test-flat.gguf", false, 7);
        auto file = kimodo::detail::read_gguf_header(path.string());
        assert(file);
        assert(file->floats.empty());
        assert(file->bools.empty());
        assert(file->uints.at("kimodo.motion_dim") == 273);
        std::filesystem::remove(path);
    }
    // 3. Truncated metadata is rejected rather than half-read.
    {
        const auto path = std::filesystem::temp_directory_path() / "kimodo-gguf-metadata-test-truncated.gguf";
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        assert(out);
        put(out, std::uint32_t{0x46554747});
        put(out, std::uint32_t{3});
        put(out, std::uint64_t{0});
        put(out, std::uint64_t{5});
        put_key_string(out, "general.architecture", "kimodo-motion");
        pad_to_alignment(out);
        out.close();
        auto file = kimodo::detail::read_gguf_header(path.string());
        assert(!file);
        assert(!file.error().empty());
        std::filesystem::remove(path);
    }
    // 4. Invalid magic is rejected with a clear error.
    {
        const auto path = std::filesystem::temp_directory_path() / "kimodo-gguf-metadata-test-magic.gguf";
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        assert(out);
        put(out, std::uint32_t{0x12345678});
        put(out, std::uint32_t{3});
        put(out, std::uint64_t{0});
        put(out, std::uint64_t{0});
        pad_to_alignment(out);
        out.close();
        auto file = kimodo::detail::read_gguf_header(path.string());
        assert(!file);
        assert(file.error() == "not a GGUF file");
        std::filesystem::remove(path);
    }
    // 5. End-to-end metadata validation through kimodo::model::load using a
    // synthetic motion GGUF (414 F32 tensors, each a single element) so the
    // GGUF header/tensor-directory checks pass without real weights.
    {
        const auto path = kimodo_test::write_synthetic_motion_gguf(
            "kimodo-gguf-metadata-test-model.gguf", kimodo_test::metadata_defaults());
        auto loaded = kimodo::model::load(path.string());
        assert(loaded);
        const auto &info = (*loaded)->info();
        assert(info.gguf_skeleton == "smplx22");
        assert(info.skeleton == "smplx22");
        assert(info.joints == 22);
        assert(info.motion_dim == 273);
        assert(info.body_dim == 268);
        assert(info.text_tokens == 50);
        assert(info.hidden_size == 1024);
        assert(info.layers == 16);
        assert(info.heads == 8);
        assert(info.feed_forward_size == 2048);
        assert(info.num_base_steps == 1000);
        assert(info.fps == 30.f);
        assert(info.normalization_epsilon == 1.e-5f);
        std::filesystem::remove(path);
    }
    // 5a. Wrong hardcoded constants are rejected with a named diagnostic.
    {
        auto metadata = kimodo_test::metadata_defaults();
        metadata.hidden_size = 512;
        const auto path = kimodo_test::write_synthetic_motion_gguf(
            "kimodo-gguf-metadata-test-hidden.gguf", metadata);
        auto loaded = kimodo::model::load(path.string());
        assert(!loaded);
        assert(loaded.error().find("kimodo.hidden_size") != std::string::npos);
        std::filesystem::remove(path);
    }
    {
        auto metadata = kimodo_test::metadata_defaults();
        metadata.base_diffusion_steps = 2000;
        const auto path = kimodo_test::write_synthetic_motion_gguf(
            "kimodo-gguf-metadata-test-base.gguf", metadata);
        auto loaded = kimodo::model::load(path.string());
        assert(!loaded);
        assert(loaded.error().find("kimodo.base_diffusion_steps") != std::string::npos);
        std::filesystem::remove(path);
    }
    {
        auto metadata = kimodo_test::metadata_defaults();
        metadata.fps = 25;
        const auto path = kimodo_test::write_synthetic_motion_gguf(
            "kimodo-gguf-metadata-test-fps.gguf", metadata);
        auto loaded = kimodo::model::load(path.string());
        assert(!loaded);
        assert(loaded.error().find("fps") != std::string::npos);
        std::filesystem::remove(path);
    }
    {
        auto metadata = kimodo_test::metadata_defaults();
        metadata.normalization_epsilon = 2.e-5f;
        const auto path = kimodo_test::write_synthetic_motion_gguf(
            "kimodo-gguf-metadata-test-epsilon.gguf", metadata);
        auto loaded = kimodo::model::load(path.string());
        assert(!loaded);
        assert(loaded.error().find("normalization_epsilon") != std::string::npos);
        std::filesystem::remove(path);
    }
    // 5b. Missing optional float metadata must not fail the load (documented
    // warning + compiled-in default); the fps/epsilon values still resolve.
    {
        auto metadata = kimodo_test::metadata_defaults();
        metadata.include_optional_floats = false;
        const auto path = kimodo_test::write_synthetic_motion_gguf(
            "kimodo-gguf-metadata-test-defaults.gguf", metadata);
        auto loaded = kimodo::model::load(path.string());
        assert(loaded);
        assert((*loaded)->info().fps == 30.f);
        assert((*loaded)->info().normalization_epsilon == 1.e-5f);
        std::filesystem::remove(path);
    }
    // 6. M-05/M-06 structural contract: the converter-recorded switches are
    // validated; an unsupported value or use_text_mask=true is rejected.
    {
        auto metadata = kimodo_test::metadata_defaults();
        metadata.activation = "relu";
        const auto path = kimodo_test::write_synthetic_motion_gguf(
            "kimodo-gguf-metadata-test-activation.gguf", metadata);
        auto loaded = kimodo::model::load(path.string());
        assert(!loaded);
        assert(loaded.error().find("kimodo.activation") != std::string::npos);
        std::filesystem::remove(path);
    }
    {
        auto metadata = kimodo_test::metadata_defaults();
        metadata.norm_order = "pre";
        const auto path = kimodo_test::write_synthetic_motion_gguf(
            "kimodo-gguf-metadata-test-norm-order.gguf", metadata);
        auto loaded = kimodo::model::load(path.string());
        assert(!loaded);
        assert(loaded.error().find("kimodo.norm_order") != std::string::npos);
        std::filesystem::remove(path);
    }
    {
        auto metadata = kimodo_test::metadata_defaults();
        metadata.motion_mask_mode = "split";
        const auto path = kimodo_test::write_synthetic_motion_gguf(
            "kimodo-gguf-metadata-test-mask-mode.gguf", metadata);
        auto loaded = kimodo::model::load(path.string());
        assert(!loaded);
        assert(loaded.error().find("kimodo.motion_mask_mode") != std::string::npos);
        std::filesystem::remove(path);
    }
    {
        auto metadata = kimodo_test::metadata_defaults();
        metadata.use_text_mask = true;
        const auto path = kimodo_test::write_synthetic_motion_gguf(
            "kimodo-gguf-metadata-test-text-mask.gguf", metadata);
        auto loaded = kimodo::model::load(path.string());
        assert(!loaded);
        assert(loaded.error().find("kimodo.use_text_mask") != std::string::npos);
        std::filesystem::remove(path);
    }
    // Legacy GGUFs without the structural keys keep loading (warning only),
    // preserving compatibility with the existing released model conversions.
    {
        auto metadata = kimodo_test::metadata_defaults();
        metadata.include_structural_metadata = false;
        const auto path = kimodo_test::write_synthetic_motion_gguf(
            "kimodo-gguf-metadata-test-legacy-structure.gguf", metadata);
        auto loaded = kimodo::model::load(path.string());
        assert(loaded);
        assert((*loaded)->info().skeleton == "smplx22");
        std::filesystem::remove(path);
    }
    // 7. Missing required constant keys and tensor shape mismatches are
    // rejected by validate_motion_gguf before any weight allocation.
    {
        auto metadata = kimodo_test::metadata_defaults();
        metadata.omit_uint_key = "kimodo.hidden_size";
        const auto path = kimodo_test::write_synthetic_motion_gguf(
            "kimodo-gguf-metadata-test-missing-key.gguf", metadata);
        auto loaded = kimodo::model::load(path.string());
        assert(!loaded);
        assert(loaded.error().find("kimodo.hidden_size") != std::string::npos);
        std::filesystem::remove(path);
    }
    {
        auto metadata = kimodo_test::metadata_defaults();
        metadata.override_tensor_name = "root_model.input_linear.weight";
        metadata.override_tensor_dims = {123, 456};
        const auto path = kimodo_test::write_synthetic_motion_gguf(
            "kimodo-gguf-metadata-test-shape.gguf", metadata);
        auto loaded = kimodo::model::load(path.string());
        assert(!loaded);
        assert(loaded.error().find("root_model.input_linear.weight") != std::string::npos);
        assert(loaded.error().find("shape") != std::string::npos);
        std::filesystem::remove(path);
    }
    std::printf("gguf metadata tests passed\n");
    return 0;
}
