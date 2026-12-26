// Real-weight integration test for the text-embedding cache.
//
// Verifies against the configured text bundle that:
//   * a cache-enabled fresh encode is byte-identical to a cache-disabled one;
//   * memory and cross-instance disk hits return the exact same 4096 floats;
//   * a prompt change misses, produces a different embedding, and gets its
//     own entry;
//   * a corrupt disk entry is rejected, replaced, and readable again;
//   * changing a keyed runtime factor (KIMODO_TEXT_LAYER_CHUNK) misses and
//     still produces the byte-identical embedding;
//   * changing the canonical bundle/tokenizer paths (hardlinked/copied
//     temporary bundle) misses and produces the byte-identical embedding;
//   * missing or malformed models still fail at load even with a warm cache.
//
// The test returns 77 (CTest SKIP) when the configured text bundle is absent.

#include "embedding_cache.hpp"
#include "llm_text_encoder.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#    include <unistd.h>
#endif

namespace {

using namespace kimodo::detail;

void require(bool condition, const std::string & message) {
    if (!condition) throw std::runtime_error("check failed: " + message);
}

bool same_embedding(const std::array<float, 4096> & a, const std::array<float, 4096> & b) {
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

bool all_finite(const std::array<float, 4096> & value) {
    for (float entry : value) {
        if (!std::isfinite(entry)) return false;
    }
    return true;
}

class env_restore {
public:
    explicit env_restore(std::initializer_list<const char *> names) : names_(names) {
        for (const char * name : names_) {
            const char * value = std::getenv(name);
            saved_.push_back(value ? std::optional<std::string>(value) : std::nullopt);
        }
    }
    ~env_restore() {
        for (std::size_t i = 0; i < names_.size(); ++i) {
            if (saved_[i]) set_env(names_[i], *saved_[i]);
            else unset_env(names_[i]);
        }
    }
    static void set_env(const char * name, const std::string & value) {
#if defined(_WIN32)
        _putenv_s(name, value.c_str());
#else
        setenv(name, value.c_str(), 1);
#endif
    }
    static void unset_env(const char * name) {
#if defined(_WIN32)
        _putenv_s(name, "");
#else
        unsetenv(name);
#endif
    }
private:
    std::vector<const char *> names_;
    std::vector<std::optional<std::string>> saved_;
};

class temp_directory {
public:
    explicit temp_directory(const std::string & name) {
        static std::uint64_t counter = 0;
        const auto stamp = static_cast<unsigned long long>(
            std::chrono::steady_clock::now().time_since_epoch().count());
#if defined(__unix__) || defined(__APPLE__)
        const auto pid = static_cast<unsigned long long>(::getpid());
#else
        const auto pid = 0ULL;
#endif
        path_ = std::filesystem::temp_directory_path() /
            (name + "-" + std::to_string(pid) + "-" + std::to_string(stamp) + "-" +
             std::to_string(counter++));
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
        std::filesystem::create_directories(path_, ec);
        require(!ec, "create temp directory");
    }
    ~temp_directory() {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }
    const std::filesystem::path & path() const { return path_; }
private:
    std::filesystem::path path_;
};

std::vector<std::filesystem::path> cache_entries(const std::filesystem::path & directory) {
    std::vector<std::filesystem::path> result;
    std::error_code ec;
    if (!std::filesystem::is_directory(directory, ec)) return result;
    for (const auto & entry : std::filesystem::directory_iterator(directory, ec)) {
        if (ec) break;
        std::error_code entry_ec;
        if (!entry.is_regular_file(entry_ec) || entry_ec) continue;
        const auto filename = entry.path().filename();
        if (filename.extension().string() == text_embedding_cache_entry_suffix &&
            text_embedding_is_hex_name(filename.stem().string())) {
            result.push_back(entry.path());
        }
    }
    std::sort(result.begin(), result.end());
    return result;
}

double elapsed_ms(std::chrono::steady_clock::time_point started) {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - started).count();
}

bool hardlink_bundle(const std::filesystem::path & source,
                     const std::filesystem::path & tokenizer,
                     const std::filesystem::path & destination,
                     std::filesystem::path & alias_source) {
    std::error_code ec;
    std::filesystem::create_directories(destination, ec);
    if (ec) return false;
    if (std::filesystem::is_regular_file(source, ec)) {
        std::error_code link_ec;
        std::filesystem::create_hard_link(source, destination / "model.gguf", link_ec);
        if (link_ec) return false;
        link_ec.clear();
        std::filesystem::create_hard_link(tokenizer, destination / "tokenizer.gguf", link_ec);
        if (link_ec) return false;
        alias_source = destination / "model.gguf";
        return true;
    }
    if (!std::filesystem::is_directory(source, ec) || ec) return false;
    bool ok = true;
    for (const auto & entry : std::filesystem::directory_iterator(source, ec)) {
        if (ec) return false;
        const auto name = entry.path().filename().string();
        if (entry.path().extension() != ".gguf") continue;
        std::error_code link_ec;
        std::filesystem::create_hard_link(entry.path(), destination / name, link_ec);
        if (link_ec) {
            ok = false;
            break;
        }
    }
    if (ok) alias_source = destination;
    return ok;
}

} // namespace

int main(int argc, char ** argv) try {
    if (argc != 2) {
        std::cerr << "usage: " << argv[0] << " TEXT_BUNDLE\n";
        return 2;
    }
    const std::filesystem::path bundle(argv[1]);
    const bool bundle_is_file = std::filesystem::is_regular_file(bundle);
    const bool bundle_is_dir = std::filesystem::is_directory(bundle);
    std::filesystem::path tokenizer;
    if (bundle_is_file) tokenizer = bundle.parent_path() / "tokenizer.gguf";
    else if (bundle_is_dir) tokenizer = bundle / "tokenizer.gguf";
    if ((!bundle_is_file && !bundle_is_dir) || !std::filesystem::is_regular_file(tokenizer)) {
        std::cout << "text embedding cache model test skipped (missing text bundle/tokenizer)\n";
        return 77;
    }

    env_restore restore{{"KIMODO_TEXT_EMBEDDING_CACHE", "KIMODO_TEXT_EMBEDDING_CACHE_DIR",
                         "KIMODO_TEXT_EMBEDDING_CACHE_MAX_ENTRIES",
                         "KIMODO_TEXT_EMBEDDING_CACHE_MEMORY_ENTRIES",
                         "KIMODO_TEXT_LAYER_CHUNK", "KIMODO_TEXT_RESIDENT_LIMIT_MIB",
                         "KIMODO_TEXT_PACKED_LORA"}};
    env_restore::set_env("KIMODO_TEXT_LAYER_CHUNK", "4");
    env_restore::set_env("KIMODO_TEXT_RESIDENT_LIMIT_MIB", "512");
    env_restore::unset_env("KIMODO_TEXT_PACKED_LORA");
    env_restore::unset_env("KIMODO_TEXT_EMBEDDING_CACHE_MAX_ENTRIES");
    env_restore::unset_env("KIMODO_TEXT_EMBEDDING_CACHE_MEMORY_ENTRIES");

    const std::string prompt1 =
        "A person runs forward and then leaps over an obstacle in front of them.";
    const std::string prompt2 = "A different person sits down slowly.";

    temp_directory temp("kimodo-text-cache-model");
    const auto cache_dir = temp.path() / "cache";
    const std::string cache_dir_string = cache_dir.string();
    env_restore::unset_env("KIMODO_TEXT_EMBEDDING_CACHE_DIR");

    // 1) Cache-disabled fresh reference.
    env_restore::set_env("KIMODO_TEXT_EMBEDDING_CACHE", "off");
    process_text_embedding_memory_cache().clear();
    auto reference_encoder = llm_text_encoder::load(bundle.string());
    require(reference_encoder.has_value(), "cache-off encoder load: " +
            (reference_encoder ? std::string() : reference_encoder.error()));
    const auto t_reference = std::chrono::steady_clock::now();
    auto reference = (*reference_encoder)->encode(prompt1);
    require(reference.has_value(), "cache-off encode: " +
            (reference ? std::string() : reference.error()));
    const double reference_ms = elapsed_ms(t_reference);
    require(all_finite(*reference), "reference embedding finite");
    std::cout << "reference cache-off encode ms=" << reference_ms << '\n';
    reference_encoder = std::unexpected(std::string("released"));

    // 2) Disk cache miss + exact equality with the fresh reference.
    env_restore::set_env("KIMODO_TEXT_EMBEDDING_CACHE", "disk");
    env_restore::set_env("KIMODO_TEXT_EMBEDDING_CACHE_DIR", cache_dir_string);
    process_text_embedding_memory_cache().clear();
    auto disk_encoder = llm_text_encoder::load(bundle.string());
    require(disk_encoder.has_value(), "disk encoder load: " +
            (disk_encoder ? std::string() : disk_encoder.error()));
    const auto t_miss = std::chrono::steady_clock::now();
    auto miss_value = (*disk_encoder)->encode(prompt1);
    require(miss_value.has_value(), "disk miss encode: " +
            (miss_value ? std::string() : miss_value.error()));
    const double miss_ms = elapsed_ms(t_miss);
    require(same_embedding(*miss_value, *reference),
            "cache-enabled fresh encode memcmp matches cache-off reference");
    require(cache_entries(cache_dir).size() == 1, "first disk miss wrote one entry");
    const auto entry_prompt1 = cache_entries(cache_dir).front();
    std::cout << "disk miss encode ms=" << miss_ms << " entry=" << entry_prompt1.filename().string() << '\n';

    // 3) In-memory hit on the same encoder.
    const auto t_mem_hit = std::chrono::steady_clock::now();
    auto mem_hit = (*disk_encoder)->encode(prompt1);
    const double mem_hit_ms = elapsed_ms(t_mem_hit);
    require(mem_hit.has_value() && same_embedding(*mem_hit, *reference),
            "memory hit returns bit-identical embedding");
    require(process_text_embedding_memory_cache().size() >= 1, "memory cache populated");
    std::cout << "memory hit encode ms=" << mem_hit_ms << '\n';
    disk_encoder = std::unexpected(std::string("released"));

    // 4) Cross-instance disk hit with an empty in-memory cache.
    process_text_embedding_memory_cache().clear();
    auto disk_hit_encoder = llm_text_encoder::load(bundle.string());
    require(disk_hit_encoder.has_value(), "second disk encoder load: " +
            (disk_hit_encoder ? std::string() : disk_hit_encoder.error()));
    const auto t_disk_hit = std::chrono::steady_clock::now();
    auto disk_hit = (*disk_hit_encoder)->encode(prompt1);
    const double disk_hit_ms = elapsed_ms(t_disk_hit);
    require(disk_hit.has_value() && same_embedding(*disk_hit, *reference),
            "cross-instance disk hit returns bit-identical embedding");
    require(cache_entries(cache_dir).size() == 1, "disk hit did not add entries");
    std::cout << "disk hit encode ms=" << disk_hit_ms << '\n';

    // 5) Prompt change misses and writes a second entry.
    const auto t_prompt2 = std::chrono::steady_clock::now();
    auto prompt2_value = (*disk_hit_encoder)->encode(prompt2);
    const double prompt2_ms = elapsed_ms(t_prompt2);
    require(prompt2_value.has_value(), "prompt2 encode: " +
            (prompt2_value ? std::string() : prompt2_value.error()));
    require(all_finite(*prompt2_value), "prompt2 finite");
    require(!same_embedding(*prompt2_value, *reference),
            "different prompt yields a different embedding");
    require(cache_entries(cache_dir).size() == 2, "prompt change wrote second entry");
    auto prompt2_repeat = (*disk_hit_encoder)->encode(prompt2);
    require(prompt2_repeat.has_value() &&
                same_embedding(*prompt2_repeat, *prompt2_value),
            "prompt2 memory hit bit-identical");
    std::cout << "prompt change miss ms=" << prompt2_ms << '\n';
    disk_hit_encoder = std::unexpected(std::string("released"));

    // 6) Corrupt the first entry: lookup must miss, re-encode, and repair.
    {
        std::ofstream corrupt(entry_prompt1, std::ios::binary | std::ios::trunc);
        require(static_cast<bool>(corrupt), "open corrupt entry");
        corrupt.write("broken", 6);
        require(static_cast<bool>(corrupt), "write corrupt entry");
    }
    process_text_embedding_memory_cache().clear();
    auto repair_encoder = llm_text_encoder::load(bundle.string());
    require(repair_encoder.has_value(), "repair encoder load: " +
            (repair_encoder ? std::string() : repair_encoder.error()));
    const auto t_repair = std::chrono::steady_clock::now();
    auto repaired = (*repair_encoder)->encode(prompt1);
    const double repair_ms = elapsed_ms(t_repair);
    require(repaired.has_value() && same_embedding(*repaired, *reference),
            "corrupt entry triggers exact re-encode");
    require(cache_entries(cache_dir).size() == 2, "corrupt recovery keeps entry count");
    require(std::filesystem::file_size(entry_prompt1) == text_embedding_cache_entry_bytes,
            "corrupt entry replaced with valid-size entry");
    repair_encoder = std::unexpected(std::string("released"));
    std::cout << "corrupt recovery encode ms=" << repair_ms << '\n';

    process_text_embedding_memory_cache().clear();
    auto post_repair_encoder = llm_text_encoder::load(bundle.string());
    require(post_repair_encoder.has_value(), "post-repair encoder load: " +
            (post_repair_encoder ? std::string() : post_repair_encoder.error()));
    const auto t_post_repair = std::chrono::steady_clock::now();
    auto post_repair = (*post_repair_encoder)->encode(prompt1);
    const double post_repair_ms = elapsed_ms(t_post_repair);
    require(post_repair.has_value() && same_embedding(*post_repair, *reference),
            "repaired entry disk hit bit-identical");
    std::cout << "repaired disk hit ms=" << post_repair_ms << '\n';
    post_repair_encoder = std::unexpected(std::string("released"));

    // 7) Keyed runtime factor change (layer chunk) misses; output unchanged.
    env_restore::set_env("KIMODO_TEXT_LAYER_CHUNK", "8");
    process_text_embedding_memory_cache().clear();
    auto chunk8_encoder = llm_text_encoder::load(bundle.string());
    require(chunk8_encoder.has_value(), "chunk8 encoder load: " +
            (chunk8_encoder ? std::string() : chunk8_encoder.error()));
    const auto t_chunk8 = std::chrono::steady_clock::now();
    auto chunk8_value = (*chunk8_encoder)->encode(prompt1);
    const double chunk8_ms = elapsed_ms(t_chunk8);
    require(chunk8_value.has_value() && same_embedding(*chunk8_value, *reference),
            "layer-chunk change re-encodes bit-identically");
    require(cache_entries(cache_dir).size() == 3,
            "runtime environment change wrote a distinct entry");
    chunk8_encoder = std::unexpected(std::string("released"));
    std::cout << "layer-chunk environment miss ms=" << chunk8_ms << '\n';
    env_restore::set_env("KIMODO_TEXT_LAYER_CHUNK", "4");

    // 8) Canonical bundle/tokenizer path change (hardlinked temporary tree)
    //    misses and produces the identical embedding.
    const auto alias_bundle = temp.path() / "alias-bundle";
    std::filesystem::path alias_source;
    if (hardlink_bundle(bundle, tokenizer, alias_bundle, alias_source)) {
        process_text_embedding_memory_cache().clear();
        auto alias_encoder = llm_text_encoder::load(alias_source.string());
        require(alias_encoder.has_value(), "alias bundle encoder load: " +
                (alias_encoder ? std::string() : alias_encoder.error()));
        const auto t_alias = std::chrono::steady_clock::now();
        auto alias_value = (*alias_encoder)->encode(prompt1);
        const double alias_ms = elapsed_ms(t_alias);
        require(alias_value.has_value() && same_embedding(*alias_value, *reference),
                "alias bundle path re-encodes bit-identically");
        require(cache_entries(cache_dir).size() == 4,
                "bundle path change wrote a distinct entry");
        alias_encoder = std::unexpected(std::string("released"));
        std::cout << "bundle path change miss ms=" << alias_ms << '\n';
    } else {
        std::cout << "bundle path alias subtest skipped (hardlinks unavailable)\n";
    }

    // 9) Load failures are not bypassed by warm cache entries.
    {
        auto missing = llm_text_encoder::load((temp.path() / "missing.gguf").string());
        require(!missing.has_value(), "missing model path still fails to load");
        const auto empty_model = temp.path() / "empty.gguf";
        {
            std::ofstream empty(empty_model, std::ios::binary | std::ios::trunc);
            require(static_cast<bool>(empty), "create empty model file");
        }
        auto malformed = llm_text_encoder::load(empty_model.string());
        require(!malformed.has_value(), "malformed model still fails to load with warm cache");
        const auto incomplete_bundle = temp.path() / "incomplete-bundle";
        std::filesystem::create_directories(incomplete_bundle);
        auto incomplete = llm_text_encoder::load(incomplete_bundle.string());
        require(!incomplete.has_value(), "incomplete bundle still fails to load");
    }

    std::cout << "text embedding cache model test passed\n";
    return 0;
} catch (const std::exception & error) {
    std::fprintf(stderr, "text embedding cache model test failed: %s\n", error.what());
    return 1;
}
