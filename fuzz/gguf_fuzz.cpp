#include "gguf.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

namespace {
long long process_identifier() {
#if defined(_WIN32)
    return static_cast<long long>(_getpid());
#else
    return static_cast<long long>(getpid());
#endif
}
} // namespace

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t *data, std::size_t size) {
    // File APIs are intentionally fuzzed through a bounded temporary path in
    // the harness, not by passing attacker-controlled paths to the C API.
    if (size > 4 * 1024 * 1024) return 0;
    std::error_code filesystem_error;
    const auto temporary_directory = std::filesystem::temp_directory_path(filesystem_error);
    if (filesystem_error) return 0;
    // L-103: keep the scratch GGUF in the system temporary directory with a
    // per-process name, leave the working directory untouched, and remove it
    // on every exit path (including open/write failures).
    const auto path = temporary_directory /
        ("kimodo-gguf-fuzz-" + std::to_string(process_identifier()) + ".gguf");
    {
        std::ofstream output(path, std::ios::binary | std::ios::trunc);
        if (!output) return 0;
        output.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(size));
        if (!output) {
            output.close();
            std::filesystem::remove(path, filesystem_error);
            return 0;
        }
    }
    (void) kimodo::detail::read_gguf_header(path.string());
    std::filesystem::remove(path, filesystem_error);
    return 0;
}
