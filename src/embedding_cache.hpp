#pragma once

// Bit-exact, bounded, process-safe cache for LLM2Vec text embeddings.
//
// The cache is deliberately header-only so every translation unit that embeds
// llm_text_encoder.cpp (the library, kmd-encode, parity tests and model-free
// unit tests) gets the same implementation without an extra link dependency.
//
// Design overview:
//   * Identity key: SHA-256 over a versioned, length-delimited serialization
//     of the exact prompt bytes plus a caller-supplied model/tokenizer/backend
//     identity.  The identity includes canonical file paths, POSIX size/mtime/
//     ctime/device/inode metadata, content fingerprints (full SHA-256 for the
//     tokenizer, GGUF metadata and sampled tensor windows for multi-GB model
//     files), the active backend, text-encoder runtime switches, GGML version/
//     commit and CPU feature flags.
//   * In-memory cache: process-wide, bounded LRU (default 64 entries, 16 KiB
//     each), mutex-protected.
//   * Disk cache: opt-in, one 16,464-byte little-endian entry per key named
//     <sha256-hex>.kmdemb.  Entry layout (all integers little-endian):
//         [0..8)    magic "KMDEMB01"
//         [8..12)   u32 entry format version (1)
//         [12..16)  u32 dimensions (4096)
//         [16..48)  key digest (32 bytes)
//         [48..80)  SHA-256 of the 16,384-byte payload
//         [80..16464) 4096 IEEE-754 F32 values
//     Writes go to a same-directory exclusive temp file (0600) and are renamed
//     into place after a complete write.  Readers validate size, magic,
//     version, dimensions, key digest, payload checksum and finite values;
//     corrupt/truncated/wrong-key entries are treated as misses and removed
//     only if the path still refers to the same inode/size/mtime.  The entry
//     directory is created with 0700 when absent and bounded by an oldest-
//     first (mtime-LRU) eviction pass.
//
// No prompt text is stored in an entry; only the SHA-256 key digest and the
// resulting embedding vector are persisted.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <filesystem>
#include <fstream>
#include <ios>
#include <limits>
#include <list>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#    define KIMODO_EMBEDDING_CACHE_POSIX 1
#    include <fcntl.h>
#    include <sys/stat.h>
#    include <sys/types.h>
#    include <unistd.h>
#else
#    define KIMODO_EMBEDDING_CACHE_POSIX 0
#endif

namespace kimodo::detail {

inline constexpr std::size_t text_embedding_cache_dimensions = 4096;
inline constexpr std::uint32_t text_embedding_cache_entry_version = 1;
inline constexpr std::uint32_t text_embedding_cache_key_version = 1;
inline constexpr std::string_view text_embedding_cache_key_domain =
    "kimodo.text-embedding-cache.v1";
inline constexpr std::size_t text_embedding_cache_payload_bytes =
    text_embedding_cache_dimensions * sizeof(float);
inline constexpr std::size_t text_embedding_cache_entry_header_bytes = 80;
inline constexpr std::size_t text_embedding_cache_entry_bytes =
    text_embedding_cache_entry_header_bytes + text_embedding_cache_payload_bytes;
inline constexpr std::array<std::uint8_t, 8> text_embedding_cache_entry_magic{
    {'K', 'M', 'D', 'E', 'M', 'B', '0', '1'}};
inline constexpr std::string_view text_embedding_cache_entry_suffix = ".kmdemb";

using text_embedding_cache_digest = std::array<std::uint8_t, 32>;
using text_embedding_vector = std::array<float, text_embedding_cache_dimensions>;

static_assert(sizeof(float) == 4, "the embedding cache entry format requires 32-bit float");

// ---------------------------------------------------------------------------
// Self-contained SHA-256 (FIPS 180-4)
// ---------------------------------------------------------------------------

class text_embedding_sha256 {
public:
    text_embedding_sha256() noexcept { reset(); }

    void reset() noexcept {
        state_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                  0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
        total_bytes_ = 0;
        block_used_ = 0;
    }

    void update(const std::uint8_t * data, std::size_t size) noexcept {
        total_bytes_ += size;
        while (size > 0) {
            const std::size_t take = std::min<std::size_t>(size, 64 - block_used_);
            std::memcpy(block_ + block_used_, data, take);
            block_used_ += take;
            data += take;
            size -= take;
            if (block_used_ == 64) {
                compress(block_);
                block_used_ = 0;
            }
        }
    }

    void update(std::span<const std::uint8_t> bytes) noexcept {
        update(bytes.data(), bytes.size());
    }

    void update(std::string_view text) noexcept {
        update(reinterpret_cast<const std::uint8_t *>(text.data()), text.size());
    }

    void update_u64_le(std::uint64_t value) noexcept {
        std::uint8_t bytes[8];
        for (int i = 0; i < 8; ++i) {
            bytes[i] = static_cast<std::uint8_t>((value >> (8 * i)) & 0xffu);
        }
        update(bytes, sizeof(bytes));
    }

    text_embedding_cache_digest finish() noexcept {
        const std::uint64_t total_bits = total_bytes_ * 8;
        std::uint8_t padding[128] = {};
        padding[0] = 0x80u;
        const std::size_t padding_size = block_used_ < 56 ? 56 - block_used_
                                                          : 120 - block_used_;
        update(padding, padding_size);
        std::uint8_t length_bytes[8];
        for (int i = 0; i < 8; ++i) {
            length_bytes[i] = static_cast<std::uint8_t>((total_bits >> (56 - 8 * i)) & 0xffu);
        }
        update(length_bytes, sizeof(length_bytes));
        text_embedding_cache_digest digest{};
        for (std::size_t i = 0; i < state_.size(); ++i) {
            digest[i * 4 + 0] = static_cast<std::uint8_t>((state_[i] >> 24) & 0xffu);
            digest[i * 4 + 1] = static_cast<std::uint8_t>((state_[i] >> 16) & 0xffu);
            digest[i * 4 + 2] = static_cast<std::uint8_t>((state_[i] >> 8) & 0xffu);
            digest[i * 4 + 3] = static_cast<std::uint8_t>(state_[i] & 0xffu);
        }
        return digest;
    }

private:
    static std::uint32_t big_endian_word(const std::uint8_t * data) noexcept {
        return (static_cast<std::uint32_t>(data[0]) << 24) |
               (static_cast<std::uint32_t>(data[1]) << 16) |
               (static_cast<std::uint32_t>(data[2]) << 8) |
               static_cast<std::uint32_t>(data[3]);
    }

    static std::uint32_t choose(std::uint32_t x, std::uint32_t y, std::uint32_t z) noexcept {
        return (x & y) ^ (~x & z);
    }
    static std::uint32_t majority(std::uint32_t x, std::uint32_t y, std::uint32_t z) noexcept {
        return (x & y) ^ (x & z) ^ (y & z);
    }
    static std::uint32_t big_sigma0(std::uint32_t x) noexcept {
        return std::rotr(x, 2) ^ std::rotr(x, 13) ^ std::rotr(x, 22);
    }
    static std::uint32_t big_sigma1(std::uint32_t x) noexcept {
        return std::rotr(x, 6) ^ std::rotr(x, 11) ^ std::rotr(x, 25);
    }
    static std::uint32_t small_sigma0(std::uint32_t x) noexcept {
        return std::rotr(x, 7) ^ std::rotr(x, 18) ^ (x >> 3);
    }
    static std::uint32_t small_sigma1(std::uint32_t x) noexcept {
        return std::rotr(x, 17) ^ std::rotr(x, 19) ^ (x >> 10);
    }

    void compress(const std::uint8_t * block) noexcept {
        static constexpr std::array<std::uint32_t, 64> k{
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
            0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
            0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
            0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
            0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
            0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
            0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
            0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
            0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
            0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
        std::array<std::uint32_t, 64> w{};
        for (std::size_t i = 0; i < 16; ++i) {
            w[i] = big_endian_word(block + i * 4);
        }
        for (std::size_t i = 16; i < 64; ++i) {
            w[i] = small_sigma1(w[i - 2]) + w[i - 7] + small_sigma0(w[i - 15]) + w[i - 16];
        }
        std::uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        std::uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (std::size_t i = 0; i < 64; ++i) {
            const std::uint32_t t1 = h + big_sigma1(e) + choose(e, f, g) + k[i] + w[i];
            const std::uint32_t t2 = big_sigma0(a) + majority(a, b, c);
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
        state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
    }

    std::array<std::uint32_t, 8> state_{};
    std::uint64_t total_bytes_ = 0;
    std::uint8_t block_[64]{};
    std::size_t block_used_ = 0;
};

inline text_embedding_cache_digest text_embedding_sha256_bytes(
        std::span<const std::uint8_t> bytes) noexcept {
    text_embedding_sha256 hasher;
    hasher.update(bytes);
    return hasher.finish();
}

inline std::string text_embedding_hex(const text_embedding_cache_digest & digest) {
    static constexpr char digits[] = "0123456789abcdef";
    std::string result;
    result.resize(digest.size() * 2);
    for (std::size_t i = 0; i < digest.size(); ++i) {
        result[i * 2] = digits[digest[i] >> 4];
        result[i * 2 + 1] = digits[digest[i] & 0x0fu];
    }
    return result;
}

// ---------------------------------------------------------------------------
// Configuration (environment variables)
// ---------------------------------------------------------------------------

enum class text_embedding_cache_mode { off, memory, disk };

struct text_embedding_cache_config {
    text_embedding_cache_mode mode = text_embedding_cache_mode::memory;
    std::filesystem::path directory;
    std::size_t max_disk_entries = 1024;
    std::size_t max_memory_entries = 64;
};

inline std::string text_embedding_trim_lower(std::string_view value) {
    std::size_t first = 0;
    std::size_t last = value.size();
    while (first < last && (value[first] == ' ' || value[first] == '\t' ||
                            value[first] == '\r' || value[first] == '\n')) {
        ++first;
    }
    while (last > first && (value[last - 1] == ' ' || value[last - 1] == '\t' ||
                            value[last - 1] == '\r' || value[last - 1] == '\n')) {
        --last;
    }
    std::string result;
    result.reserve(last - first);
    for (std::size_t i = first; i < last; ++i) {
        char c = value[i];
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        result.push_back(c);
    }
    return result;
}

inline std::optional<std::string> text_embedding_env(const char * name) {
    const char * value = std::getenv(name);
    if (!value) return std::nullopt;
    return std::string(value);
}

inline std::expected<std::size_t, std::string> text_embedding_parse_positive_count(
        const char * name, const std::string & value) {
    unsigned long long parsed = 0;
    const char * begin = value.data();
    const char * end = begin + value.size();
    const auto [ptr, error] = std::from_chars(begin, end, parsed, 10);
    if (error != std::errc{} || ptr != end || parsed == 0 || parsed > 1000000ULL) {
        return std::unexpected(std::string(name) + " must be an integer in 1..1000000");
    }
    return static_cast<std::size_t>(parsed);
}

inline std::filesystem::path text_embedding_default_cache_directory() {
    std::error_code ec;
#if defined(_WIN32)
    if (const auto local = text_embedding_env("LOCALAPPDATA");
        local && !local->empty()) {
        return std::filesystem::path(*local) / "kimodo" / "text-embeddings";
    }
#else
    if (const auto xdg = text_embedding_env("XDG_CACHE_HOME");
        xdg && !xdg->empty()) {
        return std::filesystem::path(*xdg) / "kimodo" / "text-embeddings";
    }
    if (const auto home = text_embedding_env("HOME");
        home && !home->empty()) {
        return std::filesystem::path(*home) / ".cache" / "kimodo" / "text-embeddings";
    }
#endif
    auto base = std::filesystem::temp_directory_path(ec);
    if (ec || base.empty()) base = std::filesystem::path(".");
#if KIMODO_EMBEDDING_CACHE_POSIX
    return base / ("kimodo-text-embeddings-" + std::to_string(static_cast<unsigned long>(::getuid())));
#else
    return base / "kimodo-text-embeddings";
#endif
}

inline std::expected<text_embedding_cache_config, std::string>
text_embedding_cache_config_from_environment() {
    text_embedding_cache_config config;
    const auto mode_env = text_embedding_env("KIMODO_TEXT_EMBEDDING_CACHE");
    const std::string mode = mode_env ? text_embedding_trim_lower(*mode_env) : std::string();
    const auto dir_env = text_embedding_env("KIMODO_TEXT_EMBEDDING_CACHE_DIR");
    const bool has_dir = dir_env && !dir_env->empty();

    if (mode.empty()) {
        config.mode = has_dir ? text_embedding_cache_mode::disk
                              : text_embedding_cache_mode::memory;
    } else if (mode == "off" || mode == "0" || mode == "false" || mode == "no") {
        config.mode = text_embedding_cache_mode::off;
    } else if (mode == "memory" || mode == "on" || mode == "1" || mode == "true") {
        config.mode = text_embedding_cache_mode::memory;
    } else if (mode == "disk" || mode == "persistent") {
        config.mode = text_embedding_cache_mode::disk;
    } else {
        return std::unexpected(
            "KIMODO_TEXT_EMBEDDING_CACHE must be off, memory, or disk");
    }

    if (config.mode == text_embedding_cache_mode::disk) {
        if (has_dir) config.directory = std::filesystem::path(*dir_env);
        else config.directory = text_embedding_default_cache_directory();
        if (config.directory.empty()) {
            return std::unexpected("text embedding cache directory is empty");
        }
    }

    if (const auto entries = text_embedding_env("KIMODO_TEXT_EMBEDDING_CACHE_MAX_ENTRIES");
        entries && !entries->empty()) {
        auto parsed = text_embedding_parse_positive_count(
            "KIMODO_TEXT_EMBEDDING_CACHE_MAX_ENTRIES", text_embedding_trim_lower(*entries));
        if (!parsed) return std::unexpected(parsed.error());
        config.max_disk_entries = *parsed;
    }
    if (const auto entries = text_embedding_env("KIMODO_TEXT_EMBEDDING_CACHE_MEMORY_ENTRIES");
        entries && !entries->empty()) {
        auto parsed = text_embedding_parse_positive_count(
            "KIMODO_TEXT_EMBEDDING_CACHE_MEMORY_ENTRIES", text_embedding_trim_lower(*entries));
        if (!parsed) return std::unexpected(parsed.error());
        config.max_memory_entries = *parsed;
    }
    return config;
}

// ---------------------------------------------------------------------------
// File identity and model/tokenizer fingerprinting
// ---------------------------------------------------------------------------

enum class text_embedding_file_fingerprint_kind {
    full_content,     // tokenizer and small files: SHA-256 of every byte
    sampled_gguf,     // large weights: metadata prefix + midpoint/suffix windows
};

struct text_embedding_file_identity {
    std::string role;
    std::string canonical_path;
    std::uint64_t size = 0;
    std::int64_t mtime_seconds = 0;
    std::int64_t mtime_nanoseconds = 0;
    std::int64_t ctime_seconds = 0;
    std::int64_t ctime_nanoseconds = 0;
    std::uint64_t device = 0;
    std::uint64_t inode = 0;
    bool has_posix_identity = false;
    text_embedding_cache_digest content{};
};

inline std::expected<std::string, std::string> text_embedding_canonical_path(
        const std::filesystem::path & path) {
    std::error_code ec;
    auto canonical = std::filesystem::canonical(path, ec);
    if (!ec && !canonical.empty()) return canonical.string();
    ec.clear();
    canonical = std::filesystem::weakly_canonical(path, ec);
    if (!ec && !canonical.empty()) return canonical.string();
    ec.clear();
    canonical = std::filesystem::absolute(path, ec);
    if (!ec) return canonical.lexically_normal().string();
    return std::unexpected("cannot resolve path " + path.string());
}

inline void text_embedding_append_u64_le(std::string & out, std::uint64_t value) {
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<char>((value >> (8 * i)) & 0xffu));
    }
}

inline void text_embedding_append_field(std::string & out, std::string_view name,
                                        std::string_view value) {
    text_embedding_append_u64_le(out, static_cast<std::uint64_t>(name.size()));
    out.append(name.data(), name.size());
    text_embedding_append_u64_le(out, static_cast<std::uint64_t>(value.size()));
    out.append(value.data(), value.size());
}

inline void text_embedding_append_digest(std::string & out, std::string_view name,
                                         const text_embedding_cache_digest & digest) {
    text_embedding_append_u64_le(out, static_cast<std::uint64_t>(name.size()));
    out.append(name.data(), name.size());
    out.append(reinterpret_cast<const char *>(digest.data()), digest.size());
}

inline void text_embedding_append_file_identity(std::string & out,
                                                const text_embedding_file_identity & file) {
    text_embedding_append_field(out, "role", file.role);
    text_embedding_append_field(out, "path", file.canonical_path);
    text_embedding_append_u64_le(out, file.size);
    text_embedding_append_u64_le(out, static_cast<std::uint64_t>(file.mtime_seconds));
    text_embedding_append_u64_le(out, static_cast<std::uint64_t>(file.mtime_nanoseconds));
    text_embedding_append_u64_le(out, static_cast<std::uint64_t>(file.ctime_seconds));
    text_embedding_append_u64_le(out, static_cast<std::uint64_t>(file.ctime_nanoseconds));
    text_embedding_append_u64_le(out, file.device);
    text_embedding_append_u64_le(out, file.inode);
    text_embedding_append_u64_le(out, file.has_posix_identity ? 1u : 0u);
    text_embedding_append_digest(out, "content", file.content);
}

inline std::expected<void, std::string> text_embedding_hash_range_posix(
        int fd, std::uint64_t offset, std::uint64_t size, text_embedding_sha256 & hasher) {
    std::vector<std::uint8_t> buffer(static_cast<std::size_t>(
        std::min<std::uint64_t>(size == 0 ? 0 : size, 1024u * 1024u)));
    if (buffer.empty()) buffer.resize(1);
    std::uint64_t done = 0;
    while (done < size) {
        const std::uint64_t remaining = size - done;
        const std::size_t chunk = static_cast<std::size_t>(
            std::min<std::uint64_t>(remaining, buffer.size()));
        std::size_t received = 0;
        while (received < chunk) {
#if KIMODO_EMBEDDING_CACHE_POSIX
            const ssize_t got = ::pread(fd,
                buffer.data() + received, chunk - received,
                static_cast<off_t>(offset + done + received));
            if (got < 0) {
                if (errno == EINTR) continue;
                return std::unexpected("cannot read cache identity file");
            }
            if (got == 0) return std::unexpected("short read while fingerprinting file");
            received += static_cast<std::size_t>(got);
#else
            (void)received;
            return std::unexpected("pread unavailable");
#endif
        }
        hasher.update(buffer.data(), chunk);
        done += chunk;
    }
    return {};
}

inline void text_embedding_get_posix_times(const struct stat & st,
                                           std::int64_t & mtime_s, std::int64_t & mtime_ns,
                                           std::int64_t & ctime_s, std::int64_t & ctime_ns) {
#if KIMODO_EMBEDDING_CACHE_POSIX
#    if defined(__APPLE__)
    mtime_s = static_cast<std::int64_t>(st.st_mtimespec.tv_sec);
    mtime_ns = static_cast<std::int64_t>(st.st_mtimespec.tv_nsec);
    ctime_s = static_cast<std::int64_t>(st.st_ctimespec.tv_sec);
    ctime_ns = static_cast<std::int64_t>(st.st_ctimespec.tv_nsec);
#    else
    mtime_s = static_cast<std::int64_t>(st.st_mtim.tv_sec);
    mtime_ns = static_cast<std::int64_t>(st.st_mtim.tv_nsec);
    ctime_s = static_cast<std::int64_t>(st.st_ctim.tv_sec);
    ctime_ns = static_cast<std::int64_t>(st.st_ctim.tv_nsec);
#    endif
#else
    (void)st; (void)mtime_s; (void)mtime_ns; (void)ctime_s; (void)ctime_ns;
#endif
}

inline std::expected<text_embedding_file_identity, std::string>
text_embedding_fingerprint_file(const std::filesystem::path & path,
                                text_embedding_file_fingerprint_kind kind) {
    auto canonical = text_embedding_canonical_path(path);
    if (!canonical) return std::unexpected(canonical.error());
    text_embedding_file_identity identity;
    identity.canonical_path = *canonical;

#if KIMODO_EMBEDDING_CACHE_POSIX
    const std::string path_string = identity.canonical_path;
    const int fd = ::open(path_string.c_str(), O_RDONLY
#    if defined(O_CLOEXEC)
        | O_CLOEXEC
#    endif
    );
    if (fd < 0) return std::unexpected("cannot open " + path_string + " for caching");
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        ::close(fd);
        return std::unexpected("cannot stat regular file " + path_string + " for caching");
    }
    if (st.st_size < 0) {
        ::close(fd);
        return std::unexpected("negative file size for " + path_string);
    }
    identity.size = static_cast<std::uint64_t>(st.st_size);
    identity.device = static_cast<std::uint64_t>(st.st_dev);
    identity.inode = static_cast<std::uint64_t>(st.st_ino);
    text_embedding_get_posix_times(st, identity.mtime_seconds, identity.mtime_nanoseconds,
                                   identity.ctime_seconds, identity.ctime_nanoseconds);
    identity.has_posix_identity = true;

    text_embedding_sha256 hasher;
    if (kind == text_embedding_file_fingerprint_kind::full_content) {
        hasher.update("kimodo.embedding.file.full.v1");
        auto ok = text_embedding_hash_range_posix(fd, 0, identity.size, hasher);
        if (!ok) { ::close(fd); return std::unexpected(ok.error()); }
    } else {
        hasher.update("kimodo.embedding.file.sampled.v1");
        // Files small enough to read cheaply are hashed completely; large
        // multi-GB GGUF files are fingerprinted via the metadata prefix and
        // midpoint/suffix windows while POSIX stat metadata detects arbitrary
        // in-place replacement.
        if (identity.size <= 1024u * 1024u) {
            auto ok = text_embedding_hash_range_posix(fd, 0, identity.size, hasher);
            if (!ok) { ::close(fd); return std::unexpected(ok.error()); }
        } else {
            const std::uint64_t prefix = 256u * 1024u;
            const std::uint64_t window = 64u * 1024u;
            const std::uint64_t middle = identity.size / 2 - window / 2;
            const std::uint64_t suffix = identity.size - window;
            auto ok = text_embedding_hash_range_posix(fd, 0, prefix, hasher);
            if (ok) ok = text_embedding_hash_range_posix(fd, middle, window, hasher);
            if (ok) ok = text_embedding_hash_range_posix(fd, suffix, window, hasher);
            if (!ok) { ::close(fd); return std::unexpected(ok.error()); }
        }
    }
    ::close(fd);
    identity.content = hasher.finish();
    return identity;
#else
    std::error_code ec;
    const std::filesystem::path open_path(identity.canonical_path);
    const auto file_size = std::filesystem::file_size(open_path, ec);
    if (ec) return std::unexpected("cannot size " + path.string() + " for caching");
    identity.size = static_cast<std::uint64_t>(file_size);
    const auto write_time = std::filesystem::last_write_time(open_path, ec);
    if (!ec) {
        const auto ticks = write_time.time_since_epoch().count();
        identity.mtime_seconds = static_cast<std::int64_t>(ticks);
        identity.ctime_seconds = static_cast<std::int64_t>(ticks);
    }
    identity.has_posix_identity = false;

    std::ifstream input(open_path, std::ios::binary);
    if (!input) return std::unexpected("cannot open " + path.string() + " for caching");
    auto read_range = [&](std::uint64_t offset, std::uint64_t size,
                          text_embedding_sha256 & hasher) -> bool {
        input.clear();
        input.seekg(static_cast<std::streamoff>(offset));
        if (!input) return false;
        std::vector<char> buffer(static_cast<std::size_t>(
            std::min<std::uint64_t>(size, 1024u * 1024u)));
        if (buffer.empty()) buffer.resize(1);
        std::uint64_t done = 0;
        while (done < size) {
            const std::size_t chunk = static_cast<std::size_t>(
                std::min<std::uint64_t>(size - done, buffer.size()));
            input.read(buffer.data(), static_cast<std::streamsize>(chunk));
            if (!input || static_cast<std::size_t>(input.gcount()) != chunk) return false;
            hasher.update(reinterpret_cast<const std::uint8_t *>(buffer.data()), chunk);
            done += chunk;
        }
        return true;
    };
    text_embedding_sha256 hasher;
    const bool full = kind == text_embedding_file_fingerprint_kind::full_content ||
                      identity.size <= 1024u * 1024u;
    hasher.update(full ? "kimodo.embedding.file.full.v1"
                       : "kimodo.embedding.file.sampled.v1");
    bool ok = false;
    if (full) {
        ok = read_range(0, identity.size, hasher);
    } else {
        const std::uint64_t prefix = 256u * 1024u;
        const std::uint64_t window = 64u * 1024u;
        ok = read_range(0, prefix, hasher) &&
             read_range(identity.size / 2 - window / 2, window, hasher) &&
             read_range(identity.size - window, window, hasher);
    }
    if (!ok) return std::unexpected("cannot read " + path.string() + " for caching");
    identity.content = hasher.finish();
    return identity;
#endif
}

inline bool text_embedding_file_stat_matches(const text_embedding_file_identity & identity) {
    if (identity.canonical_path.empty()) return false;
#if KIMODO_EMBEDDING_CACHE_POSIX
    struct stat st{};
    if (::stat(identity.canonical_path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
        return false;
    }
    std::int64_t mtime_s = 0, mtime_ns = 0, ctime_s = 0, ctime_ns = 0;
    text_embedding_get_posix_times(st, mtime_s, mtime_ns, ctime_s, ctime_ns);
    return identity.has_posix_identity &&
           static_cast<std::uint64_t>(st.st_size) == identity.size &&
           mtime_s == identity.mtime_seconds && mtime_ns == identity.mtime_nanoseconds &&
           ctime_s == identity.ctime_seconds && ctime_ns == identity.ctime_nanoseconds &&
           static_cast<std::uint64_t>(st.st_dev) == identity.device &&
           static_cast<std::uint64_t>(st.st_ino) == identity.inode;
#else
    std::error_code ec;
    const auto file_size = std::filesystem::file_size(identity.canonical_path, ec);
    if (ec || static_cast<std::uint64_t>(file_size) != identity.size) return false;
    const auto write_time = std::filesystem::last_write_time(identity.canonical_path, ec);
    if (ec) return false;
    return static_cast<std::int64_t>(write_time.time_since_epoch().count()) ==
           identity.mtime_seconds;
#endif
}

// ---------------------------------------------------------------------------
// Cache key construction
// ---------------------------------------------------------------------------

inline text_embedding_cache_digest make_text_embedding_cache_key(
        std::string_view identity, std::string_view prompt, std::string_view packed_lora) {
    text_embedding_sha256 hasher;
    hasher.update(text_embedding_cache_key_domain);
    for (const std::string_view field : {identity, packed_lora, prompt}) {
        hasher.update_u64_le(static_cast<std::uint64_t>(field.size()));
        hasher.update(field);
    }
    return hasher.finish();
}

// ---------------------------------------------------------------------------
// Entry serialization and validation
// ---------------------------------------------------------------------------

inline bool text_embedding_vector_is_finite(const text_embedding_vector & value) noexcept {
    for (const float entry : value) {
        if (!std::isfinite(entry)) return false;
    }
    return true;
}

inline std::uint32_t text_embedding_read_u32_le(const std::uint8_t * data) noexcept {
    return static_cast<std::uint32_t>(data[0]) |
           (static_cast<std::uint32_t>(data[1]) << 8) |
           (static_cast<std::uint32_t>(data[2]) << 16) |
           (static_cast<std::uint32_t>(data[3]) << 24);
}

inline void text_embedding_write_u32_le(std::uint8_t * data, std::uint32_t value) noexcept {
    data[0] = static_cast<std::uint8_t>(value & 0xffu);
    data[1] = static_cast<std::uint8_t>((value >> 8) & 0xffu);
    data[2] = static_cast<std::uint8_t>((value >> 16) & 0xffu);
    data[3] = static_cast<std::uint8_t>((value >> 24) & 0xffu);
}

inline std::vector<std::uint8_t> serialize_text_embedding_entry(
        const text_embedding_cache_digest & key, const text_embedding_vector & value) {
    std::vector<std::uint8_t> bytes(text_embedding_cache_entry_bytes, 0);
    std::memcpy(bytes.data(), text_embedding_cache_entry_magic.data(),
                text_embedding_cache_entry_magic.size());
    text_embedding_write_u32_le(bytes.data() + 8, text_embedding_cache_entry_version);
    text_embedding_write_u32_le(bytes.data() + 12,
                                static_cast<std::uint32_t>(text_embedding_cache_dimensions));
    std::memcpy(bytes.data() + 16, key.data(), key.size());
    std::uint8_t * payload = bytes.data() + text_embedding_cache_entry_header_bytes;
    for (std::size_t i = 0; i < value.size(); ++i) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &value[i], sizeof(bits));
        text_embedding_write_u32_le(payload + i * 4, bits);
    }
    const auto payload_hash = text_embedding_sha256_bytes(
        std::span<const std::uint8_t>(payload, text_embedding_cache_payload_bytes));
    std::memcpy(bytes.data() + 48, payload_hash.data(), payload_hash.size());
    return bytes;
}

inline std::expected<text_embedding_vector, std::string> parse_text_embedding_entry(
        std::span<const std::uint8_t> bytes, const text_embedding_cache_digest & expected_key) {
    if (bytes.size() != text_embedding_cache_entry_bytes) {
        return std::unexpected("embedding cache entry has unexpected size");
    }
    if (!std::equal(text_embedding_cache_entry_magic.begin(),
                    text_embedding_cache_entry_magic.end(), bytes.begin())) {
        return std::unexpected("embedding cache entry has bad magic");
    }
    const std::uint32_t version = text_embedding_read_u32_le(bytes.data() + 8);
    if (version != text_embedding_cache_entry_version) {
        return std::unexpected("embedding cache entry has unsupported version");
    }
    const std::uint32_t dimensions = text_embedding_read_u32_le(bytes.data() + 12);
    if (dimensions != text_embedding_cache_dimensions) {
        return std::unexpected("embedding cache entry has wrong dimensions");
    }
    if (!std::equal(expected_key.begin(), expected_key.end(), bytes.begin() + 16)) {
        return std::unexpected("embedding cache entry key does not match request");
    }
    const std::uint8_t * payload = bytes.data() + text_embedding_cache_entry_header_bytes;
    const auto payload_hash = text_embedding_sha256_bytes(
        std::span<const std::uint8_t>(payload, text_embedding_cache_payload_bytes));
    if (!std::equal(payload_hash.begin(), payload_hash.end(), bytes.begin() + 48)) {
        return std::unexpected("embedding cache entry checksum mismatch");
    }
    text_embedding_vector result{};
    for (std::size_t i = 0; i < result.size(); ++i) {
        const std::uint32_t bits = text_embedding_read_u32_le(payload + i * 4);
        std::memcpy(&result[i], &bits, sizeof(bits));
        if (!std::isfinite(result[i])) {
            return std::unexpected("embedding cache entry contains a non-finite value");
        }
    }
    return result;
}

inline std::filesystem::path text_embedding_cache_entry_path(
        const std::filesystem::path & directory, const text_embedding_cache_digest & key) {
    return directory / (text_embedding_hex(key) + std::string(text_embedding_cache_entry_suffix));
}

// ---------------------------------------------------------------------------
// In-memory bounded LRU cache
// ---------------------------------------------------------------------------

struct text_embedding_cache_digest_hash {
    std::size_t operator()(const text_embedding_cache_digest & digest) const noexcept {
        std::uint64_t hash = 0xcbf29ce484222325ULL;
        for (const std::uint8_t byte : digest) {
            hash ^= byte;
            hash *= 0x100000001b3ULL;
        }
        return static_cast<std::size_t>(hash ^ (hash >> 32));
    }
};

class text_embedding_memory_cache {
public:
    explicit text_embedding_memory_cache(std::size_t capacity = 64) : capacity_(capacity) {}

    std::optional<text_embedding_vector> lookup(const text_embedding_cache_digest & key) {
        std::lock_guard lock(mutex_);
        auto found = index_.find(key);
        if (found == index_.end()) return std::nullopt;
        order_.splice(order_.begin(), order_, found->second);
        return found->second->value;
    }

    void store(const text_embedding_cache_digest & key, const text_embedding_vector & value) {
        if (!text_embedding_vector_is_finite(value)) return;
        std::lock_guard lock(mutex_);
        if (capacity_ == 0) return;
        auto found = index_.find(key);
        if (found != index_.end()) {
            found->second->value = value;
            order_.splice(order_.begin(), order_, found->second);
            return;
        }
        order_.push_front(node{key, value});
        index_.emplace(key, order_.begin());
        trim_locked();
    }

    void set_capacity(std::size_t capacity) {
        std::lock_guard lock(mutex_);
        capacity_ = capacity;
        trim_locked();
    }

    std::size_t capacity() const {
        std::lock_guard lock(mutex_);
        return capacity_;
    }

    std::size_t size() const {
        std::lock_guard lock(mutex_);
        return order_.size();
    }

    void clear() {
        std::lock_guard lock(mutex_);
        order_.clear();
        index_.clear();
    }

private:
    struct node {
        text_embedding_cache_digest key;
        text_embedding_vector value;
    };

    void trim_locked() {
        while (order_.size() > capacity_) {
            const auto & last = order_.back();
            index_.erase(last.key);
            order_.pop_back();
        }
    }

    mutable std::mutex mutex_;
    std::size_t capacity_ = 64;
    std::list<node> order_;
    std::unordered_map<text_embedding_cache_digest, std::list<node>::iterator,
                       text_embedding_cache_digest_hash> index_;
};

inline text_embedding_memory_cache &process_text_embedding_memory_cache() {
    static text_embedding_memory_cache cache(64);
    return cache;
}

// ---------------------------------------------------------------------------
// Disk cache: secure directory creation, atomic writes, validation, eviction
// ---------------------------------------------------------------------------

inline bool text_embedding_is_hex_name(std::string_view name) {
    if (name.size() != 64) return false;
    for (const char c : name) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

inline bool text_embedding_ensure_directory(const std::filesystem::path & directory) {
    if (directory.empty()) return false;
#if KIMODO_EMBEDDING_CACHE_POSIX
    std::error_code ec;
    if (std::filesystem::is_directory(directory, ec)) return true;
    const auto parent = directory.parent_path();
    if (!parent.empty() && parent != directory) {
        if (!text_embedding_ensure_directory(parent)) return false;
    }
    const std::string path_string = directory.string();
    if (::mkdir(path_string.c_str(), 0700) == 0) return true;
    if (errno == EEXIST) {
        ec.clear();
        return std::filesystem::is_directory(directory, ec);
    }
    return false;
#else
    std::error_code ec;
    if (std::filesystem::is_directory(directory, ec)) return true;
    std::filesystem::create_directories(directory, ec);
    return !ec;
#endif
}

#if KIMODO_EMBEDDING_CACHE_POSIX
inline void text_embedding_close(int fd) noexcept {
    if (fd >= 0) ::close(fd);
}

inline bool text_embedding_write_all(int fd, const std::uint8_t * data, std::size_t size) {
    std::size_t done = 0;
    while (done < size) {
        const std::size_t chunk = std::min<std::size_t>(size - done, 1u << 20);
        ssize_t written = 0;
        do {
            written = ::write(fd, data + done, chunk);
        } while (written < 0 && errno == EINTR);
        if (written <= 0) return false;
        done += static_cast<std::size_t>(written);
    }
    return true;
}

inline void text_embedding_remove_identity_if_same(const std::filesystem::path & path,
                                                   const struct stat & expected) noexcept {
    struct stat current{};
    const std::string path_string = path.string();
    if (::lstat(path_string.c_str(), &current) != 0) return;
    if (!S_ISREG(current.st_mode)) return;
    if (current.st_dev != expected.st_dev || current.st_ino != expected.st_ino ||
        current.st_size != expected.st_size) {
        return;
    }
    std::int64_t es, ens, ecs, ecns, cs, cns, ccs, ccns;
    text_embedding_get_posix_times(expected, es, ens, ecs, ecns);
    text_embedding_get_posix_times(current, cs, cns, ccs, ccns);
    if (es != cs || ens != cns || ecs != ccs || ecns != ccns) return;
    (void)::unlink(path_string.c_str());
}
#endif

struct text_embedding_disk_lookup {
    std::optional<text_embedding_vector> value;
    bool corrupt = false;
};

inline void text_embedding_touch_entry(const std::filesystem::path & path) noexcept {
    std::error_code ec;
    std::filesystem::last_write_time(path, std::filesystem::file_time_type::clock::now(), ec);
}

inline text_embedding_disk_lookup lookup_text_embedding_disk_cache(
        const std::filesystem::path & directory, const text_embedding_cache_digest & key) {
    text_embedding_disk_lookup result;
    if (directory.empty()) return result;
    const auto path = text_embedding_cache_entry_path(directory, key);
#if KIMODO_EMBEDDING_CACHE_POSIX
    const std::string path_string = path.string();
    int flags = O_RDONLY;
#    if defined(O_CLOEXEC)
    flags |= O_CLOEXEC;
#    endif
#    if defined(O_NOFOLLOW)
    flags |= O_NOFOLLOW;
#    endif
    const int fd = ::open(path_string.c_str(), flags);
    if (fd < 0) {
        if (errno == ELOOP) {
            // A symlink in place of a cache entry is never followed; remove it.
            struct stat link_stat{};
            if (::lstat(path_string.c_str(), &link_stat) == 0 && S_ISLNK(link_stat.st_mode)) {
                (void)::unlink(path_string.c_str());
            }
            result.corrupt = true;
        }
        return result;
    }
    struct stat st{};
    const bool stat_ok = ::fstat(fd, &st) == 0;
    if (!stat_ok || !S_ISREG(st.st_mode) ||
        st.st_size != static_cast<off_t>(text_embedding_cache_entry_bytes)) {
        text_embedding_close(fd);
        if (stat_ok) {
            text_embedding_remove_identity_if_same(path, st);
        }
        result.corrupt = true;
        return result;
    }
    std::vector<std::uint8_t> bytes(text_embedding_cache_entry_bytes);
    std::size_t received = 0;
    while (received < bytes.size()) {
        const ssize_t got = ::read(fd, bytes.data() + received, bytes.size() - received);
        if (got < 0) {
            if (errno == EINTR) continue;
            text_embedding_close(fd);
            result.corrupt = true;
            return result;
        }
        if (got == 0) break;
        received += static_cast<std::size_t>(got);
    }
    text_embedding_close(fd);
    if (received != bytes.size()) {
        text_embedding_remove_identity_if_same(path, st);
        result.corrupt = true;
        return result;
    }
    auto parsed = parse_text_embedding_entry(
        std::span<const std::uint8_t>(bytes.data(), bytes.size()), key);
    if (!parsed) {
        text_embedding_remove_identity_if_same(path, st);
        result.corrupt = true;
        return result;
    }
    result.value = *parsed;
    text_embedding_touch_entry(path);
    return result;
#else
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) return result;
    const auto file_size = std::filesystem::file_size(path, ec);
    if (ec || file_size != text_embedding_cache_entry_bytes) {
        result.corrupt = true;
        std::filesystem::remove(path, ec);
        return result;
    }
    std::ifstream input(path, std::ios::binary);
    if (!input) return result;
    std::vector<std::uint8_t> bytes(text_embedding_cache_entry_bytes);
    input.read(reinterpret_cast<char *>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
    if (!input || static_cast<std::size_t>(input.gcount()) != bytes.size()) {
        input.close();
        std::filesystem::remove(path, ec);
        result.corrupt = true;
        return result;
    }
    input.close();
    auto parsed = parse_text_embedding_entry(
        std::span<const std::uint8_t>(bytes.data(), bytes.size()), key);
    if (!parsed) {
        result.corrupt = true;
        std::filesystem::remove(path, ec);
        return result;
    }
    result.value = *parsed;
    text_embedding_touch_entry(path);
    return result;
#endif
}

inline void evict_text_embedding_cache_entries(const std::filesystem::path & directory,
                                               std::size_t max_entries,
                                               const std::filesystem::path & keep) noexcept {
    if (directory.empty() || max_entries == 0) return;
    std::error_code ec;
    std::filesystem::directory_iterator iterator(directory, ec);
    if (ec) return;
    struct candidate {
        std::filesystem::file_time_type time;
        std::filesystem::path path;
    };
    std::vector<candidate> candidates;
    std::size_t total = 0;
    for (const auto & entry : iterator) {
        std::error_code entry_ec;
        if (!entry.is_regular_file(entry_ec) || entry_ec) continue;
        const auto filename = entry.path().filename();
        if (filename.extension().string() != text_embedding_cache_entry_suffix) continue;
        if (!text_embedding_is_hex_name(filename.stem().string())) continue;
        ++total;
        if (entry.path() == keep) continue;
        const auto write_time = entry.last_write_time(entry_ec);
        candidates.push_back({entry_ec ? std::filesystem::file_time_type::min()
                                        : write_time,
                              entry.path()});
    }
    if (total <= max_entries) return;
    std::sort(candidates.begin(), candidates.end(),
              [](const candidate & left, const candidate & right) {
                  if (left.time != right.time) return left.time < right.time;
                  return left.path < right.path;
              });
    for (const auto & victim : candidates) {
        if (total <= max_entries) break;
        std::error_code remove_ec;
        if (std::filesystem::remove(victim.path, remove_ec) && !remove_ec) {
            --total;
        }
    }
}

inline bool write_text_embedding_disk_cache(
        const std::filesystem::path & directory, const text_embedding_cache_digest & key,
        const text_embedding_vector & value, std::size_t max_entries) {
    if (directory.empty() || !text_embedding_vector_is_finite(value)) return false;
    if (!text_embedding_ensure_directory(directory)) return false;
    const std::vector<std::uint8_t> bytes = serialize_text_embedding_entry(key, value);
    const auto final_path = text_embedding_cache_entry_path(directory, key);
    const std::string final_string = final_path.string();
    static std::atomic<std::uint64_t> temp_counter{0};
#if KIMODO_EMBEDDING_CACHE_POSIX
    const std::uint64_t pid = static_cast<std::uint64_t>(::getpid());
#else
    const std::uint64_t pid = 0;
#endif
    const std::string hex = text_embedding_hex(key);
    std::filesystem::path temp_path;
    int fd = -1;
    bool created = false;
    for (int attempt = 0; attempt < 32; ++attempt) {
        const std::uint64_t ticket = temp_counter.fetch_add(1, std::memory_order_relaxed);
        temp_path = directory / ("." + hex + "." + std::to_string(pid) + "." +
                                 std::to_string(ticket) + ".tmp");
#if KIMODO_EMBEDDING_CACHE_POSIX
        int flags = O_WRONLY | O_CREAT | O_EXCL;
#    if defined(O_CLOEXEC)
        flags |= O_CLOEXEC;
#    endif
#    if defined(O_NOFOLLOW)
        flags |= O_NOFOLLOW;
#    endif
        fd = ::open(temp_path.string().c_str(), flags, 0600);
        if (fd >= 0) {
            created = true;
            break;
        }
        if (errno != EEXIST) return false;
#else
        std::error_code ec;
        if (std::filesystem::exists(temp_path, ec)) continue;
        std::ofstream output(temp_path, std::ios::binary | std::ios::trunc);
        if (!output) return false;
        output.write(reinterpret_cast<const char *>(bytes.data()),
                     static_cast<std::streamsize>(bytes.size()));
        const bool wrote = static_cast<bool>(output);
        output.close();
        if (!wrote) {
            std::filesystem::remove(temp_path, ec);
            return false;
        }
        created = true;
        break;
#endif
    }
    if (!created) return false;
#if KIMODO_EMBEDDING_CACHE_POSIX
    if (fd < 0) return false;
    const bool wrote = text_embedding_write_all(fd, bytes.data(), bytes.size());
    const bool closed = ::close(fd) == 0;
    if (!wrote || !closed) {
        (void)::unlink(temp_path.string().c_str());
        return false;
    }
    if (::rename(temp_path.string().c_str(), final_string.c_str()) != 0) {
        (void)::unlink(temp_path.string().c_str());
        return false;
    }
#else
    std::error_code rename_ec;
    std::filesystem::rename(temp_path, final_path, rename_ec);
    if (rename_ec) {
        std::error_code ignored;
        std::filesystem::remove(final_path, ignored);
        rename_ec.clear();
        std::filesystem::rename(temp_path, final_path, rename_ec);
        if (rename_ec) {
            std::filesystem::remove(temp_path, ignored);
            return false;
        }
    }
#endif
    evict_text_embedding_cache_entries(directory, max_entries, final_path);
    return true;
}

// ---------------------------------------------------------------------------
// Shared lookup/encode/store orchestration
// ---------------------------------------------------------------------------

template <class EncodeFn>
inline std::expected<text_embedding_vector, std::string> text_embedding_cached_encode(
        const text_embedding_cache_config & config,
        const text_embedding_cache_digest & key,
        bool identity_matches,
        EncodeFn && encode,
        text_embedding_memory_cache & memory,
        bool * hit_memory = nullptr,
        bool * hit_disk = nullptr) {
    if (hit_memory) *hit_memory = false;
    if (hit_disk) *hit_disk = false;
    if (config.mode == text_embedding_cache_mode::off || !identity_matches) {
        return encode();
    }
    memory.set_capacity(config.max_memory_entries);
    if (auto cached = memory.lookup(key)) {
        if (hit_memory) *hit_memory = true;
        return *cached;
    }
    if (config.mode == text_embedding_cache_mode::disk) {
        auto disk = lookup_text_embedding_disk_cache(config.directory, key);
        if (disk.value) {
            memory.store(key, *disk.value);
            if (hit_disk) *hit_disk = true;
            return *disk.value;
        }
    }
    auto encoded = encode();
    if (!encoded) return std::unexpected(encoded.error());
    if (text_embedding_vector_is_finite(*encoded)) {
        memory.store(key, *encoded);
        if (config.mode == text_embedding_cache_mode::disk) {
            (void)write_text_embedding_disk_cache(config.directory, key, *encoded,
                                                  config.max_disk_entries);
        }
    }
    return *encoded;
}

} // namespace kimodo::detail
