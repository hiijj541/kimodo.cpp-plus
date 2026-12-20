// P1-8: unit tests for the one-time GGML Vulkan F32-parity environment setup.
//
// Vulkan is not required to build or run this test: with Vulkan disabled the
// production helper must be a no-op and leave the process environment
// untouched, while the pure default/apply policy is always testable.  In a
// Vulkan-enabled build the same test verifies that defaults are applied once,
// caller-provided values are preserved, concurrent callers are safe, and the
// KIMODO_BACKEND=cpu escape hatch skips all environment mutation.

#include "ggml_weights.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

void test_policy() {
    const auto &defaults = kimodo::detail::vulkan_f32_parity_environment_defaults;
    assert(defaults.size() == 3);
    assert(std::strcmp(defaults[0].name, "GGML_VK_DISABLE_COOPMAT") == 0);
    assert(std::strcmp(defaults[0].value, "1") == 0);
    assert(std::strcmp(defaults[1].name, "GGML_VK_DISABLE_COOPMAT2") == 0);
    assert(std::strcmp(defaults[1].value, "1") == 0);
    assert(std::strcmp(defaults[2].name, "GGML_VK_DISABLE_F16") == 0);
    assert(std::strcmp(defaults[2].value, "1") == 0);

    std::unordered_map<std::string, std::string> environment{
        {"GGML_VK_DISABLE_F16", "0"},
        {"GGML_VK_DISABLE_COOPMAT2", ""},
    };
    const auto lookup = [&](const char *name) -> const char * {
        const auto found = environment.find(name);
        return found == environment.end() ? nullptr : found->second.c_str();
    };
    const auto set_default = [&](const char *name, const char *value) {
        environment.emplace(name, value);
    };
    assert(kimodo::detail::apply_backend_environment_defaults(lookup, set_default) == 1);
    // Existing caller values (including an empty string, which GGML treats as
    // set) are preserved; only absent names receive the policy default.
    assert(environment.at("GGML_VK_DISABLE_F16") == "0");
    assert(environment.at("GGML_VK_DISABLE_COOPMAT2").empty());
    assert(environment.at("GGML_VK_DISABLE_COOPMAT") == "1");
    assert(kimodo::detail::apply_backend_environment_defaults(lookup, set_default) == 0);
}

} // namespace

int main(int argc, char **argv) {
    test_policy();
#if defined(__unix__)
    const bool cpu_escape_hatch = argc > 1 && std::strcmp(argv[1], "--cpu") == 0;
    if (!cpu_escape_hatch) unsetenv("KIMODO_BACKEND");
    unsetenv("GGML_VK_DISABLE_COOPMAT");
    unsetenv("GGML_VK_DISABLE_COOPMAT2");
    unsetenv("GGML_VK_DISABLE_F16");
    if (!cpu_escape_hatch) setenv("GGML_VK_DISABLE_F16", "0", 1);

    std::vector<std::thread> workers;
    workers.reserve(8);
    for (int worker = 0; worker < 8; ++worker) {
        workers.emplace_back([] {
            for (int iteration = 0; iteration < 25; ++iteration)
                kimodo::detail::configure_backend_environment();
        });
    }
    for (auto &worker : workers) worker.join();

#if defined(KIMODO_HAVE_GGML_VULKAN)
    if (cpu_escape_hatch) {
        // KIMODO_BACKEND=cpu selects the CPU backend for both text and motion;
        // the Vulkan parity policy must not touch another caller's environment.
        assert(std::getenv("GGML_VK_DISABLE_COOPMAT") == nullptr);
        assert(std::getenv("GGML_VK_DISABLE_COOPMAT2") == nullptr);
        assert(std::getenv("GGML_VK_DISABLE_F16") == nullptr);
    } else {
        assert(std::getenv("GGML_VK_DISABLE_F16") != nullptr &&
               std::strcmp(std::getenv("GGML_VK_DISABLE_F16"), "0") == 0);
        assert(std::getenv("GGML_VK_DISABLE_COOPMAT") != nullptr &&
               std::strcmp(std::getenv("GGML_VK_DISABLE_COOPMAT"), "1") == 0);
        assert(std::getenv("GGML_VK_DISABLE_COOPMAT2") != nullptr &&
               std::strcmp(std::getenv("GGML_VK_DISABLE_COOPMAT2"), "1") == 0);
        // std::call_once semantics: a later call must not re-apply defaults.
        unsetenv("GGML_VK_DISABLE_COOPMAT");
        kimodo::detail::configure_backend_environment();
        assert(std::getenv("GGML_VK_DISABLE_COOPMAT") == nullptr);
    }
#else
    // No Vulkan backend compiled in: the setup is a no-op.
    if (!cpu_escape_hatch) {
        assert(std::getenv("GGML_VK_DISABLE_F16") != nullptr &&
               std::strcmp(std::getenv("GGML_VK_DISABLE_F16"), "0") == 0);
    } else {
        assert(std::getenv("GGML_VK_DISABLE_F16") == nullptr);
    }
    assert(std::getenv("GGML_VK_DISABLE_COOPMAT") == nullptr);
    assert(std::getenv("GGML_VK_DISABLE_COOPMAT2") == nullptr);
#endif
#endif
    std::printf("backend environment configuration tests passed\n");
    return 0;
}
