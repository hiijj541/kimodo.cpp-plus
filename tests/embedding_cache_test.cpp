// Model-free unit tests for the bit-exact text-embedding cache infrastructure
// in src/embedding_cache.hpp.  Runs without GGML weights or the real text
// bundle and covers key derivation, SHA-256, entry serialization/validation,
// in-memory LRU bounds, disk cache atomicity/permissions/eviction/corruption,
// file-identity invalidation, environment configuration, threads, and a
// synthetic injected-encoder lookup/encode/store flow.

#include "../src/embedding_cache.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#    include <sys/stat.h>
#    include <sys/wait.h>
#    include <unistd.h>
#endif

namespace {

using namespace kimodo::detail;

void require(bool condition, const std::string & message) {
    if (!condition) throw std::runtime_error("check failed: " + message);
}

std::string hex_digest(const text_embedding_cache_digest & digest) {
    return text_embedding_hex(digest);
}

text_embedding_cache_digest parse_hex(const std::string & text) {
    require(text.size() == 64, "hex digest length");
    auto nibble = [](char c) -> std::uint8_t {
        if (c >= '0' && c <= '9') return static_cast<std::uint8_t>(c - '0');
        if (c >= 'a' && c <= 'f') return static_cast<std::uint8_t>(c - 'a' + 10);
        throw std::runtime_error("bad hex digit");
    };
    text_embedding_cache_digest result{};
    for (std::size_t i = 0; i < result.size(); ++i) {
        result[i] = static_cast<std::uint8_t>(
            (nibble(text[i * 2]) << 4) | nibble(text[i * 2 + 1]));
    }
    return result;
}

text_embedding_cache_digest make_test_digest(std::uint8_t seed) {
    text_embedding_cache_digest digest{};
    for (std::size_t i = 0; i < digest.size(); ++i) {
        digest[i] = static_cast<std::uint8_t>(seed + i * 17u);
    }
    return digest;
}

text_embedding_vector make_test_vector(std::uint8_t seed) {
    text_embedding_vector value{};
    for (std::size_t i = 0; i < value.size(); ++i) {
        value[i] = static_cast<float>(static_cast<int>((seed + i * 13u) % 251) - 125) * 0.125f;
    }
    value[0] = -0.0f;
    value[1] = 1.0e-40f;
    value[2] = 3.4028234e38f;
    value[3] = -1.5f;
    return value;
}

bool same_bytes(const text_embedding_vector & a, const text_embedding_vector & b) {
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

class temp_directory {
public:
    explicit temp_directory(const std::string & name) {
        static std::atomic<std::uint64_t> counter{0};
        const auto stamp = static_cast<unsigned long long>(
            std::chrono::steady_clock::now().time_since_epoch().count());
#if defined(__unix__) || defined(__APPLE__)
        const auto pid = static_cast<unsigned long long>(::getpid());
#else
        const auto pid = 0ULL;
#endif
        path_ = std::filesystem::temp_directory_path() /
            (name + "-" + std::to_string(pid) + "-" + std::to_string(stamp) + "-" +
             std::to_string(counter.fetch_add(1, std::memory_order_relaxed)));
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
        std::filesystem::create_directories(path_, ec);
        require(!ec, "create temp test directory");
    }
    ~temp_directory() {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }
    const std::filesystem::path & path() const { return path_; }
private:
    std::filesystem::path path_;
};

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

std::vector<std::uint8_t> read_file_bytes(const std::filesystem::path & path) {
    std::ifstream input(path, std::ios::binary);
    require(static_cast<bool>(input), "open file for read");
    return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(input), {});
}

void write_file_bytes(const std::filesystem::path & path,
                      const std::vector<std::uint8_t> & bytes) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(output), "open file for write");
    output.write(reinterpret_cast<const char *>(bytes.data()),
                 static_cast<std::streamsize>(bytes.size()));
    require(static_cast<bool>(output), "write file");
}

void test_sha256() {
    require(text_embedding_hex(text_embedding_sha256_bytes({})) ==
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            "sha256 empty");
    const std::string abc = "abc";
    require(text_embedding_hex(text_embedding_sha256_bytes(
                std::span<const std::uint8_t>(
                    reinterpret_cast<const std::uint8_t *>(abc.data()), abc.size()))) ==
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            "sha256 abc");
    const std::string long_vector = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    require(text_embedding_hex(text_embedding_sha256_bytes(
                std::span<const std::uint8_t>(
                    reinterpret_cast<const std::uint8_t *>(long_vector.data()),
                    long_vector.size()))) ==
                "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
            "sha256 two-block vector");
    std::vector<std::uint8_t> data(1000);
    for (std::size_t i = 0; i < data.size(); ++i) data[i] = static_cast<std::uint8_t>(i * 7u + 3u);
    const auto expected = text_embedding_sha256_bytes(data);
    text_embedding_sha256 incremental;
    std::size_t offset = 0;
    for (std::size_t step : {1u, 7u, 63u, 64u, 65u, 200u}) {
        if (offset + step > data.size()) break;
        incremental.update(std::span<const std::uint8_t>(data.data() + offset, step));
        offset += step;
    }
    incremental.update(std::span<const std::uint8_t>(data.data() + offset, data.size() - offset));
    require(incremental.finish() == expected, "sha256 incremental == one-shot");
}

void test_key_derivation() {
    const std::string identity = "identity-a";
    const auto base = make_text_embedding_cache_key(identity, "walk forward", "1");
    require(base == make_text_embedding_cache_key(identity, "walk forward", "1"),
            "key deterministic");
    require(base != make_text_embedding_cache_key(identity, "walk backward", "1"),
            "prompt changes key");
    require(base != make_text_embedding_cache_key("identity-b", "walk forward", "1"),
            "identity changes key");
    require(base != make_text_embedding_cache_key(identity, "walk forward", "0"),
            "packed lora changes key");
    require((make_text_embedding_cache_key("ab", "c", "1")) !=
                (make_text_embedding_cache_key("a", "bc", "1")),
            "field length delimiting");
    const std::string nul_prompt_a("a\0b", 3);
    const std::string nul_prompt_b("a\0c", 3);
    require((make_text_embedding_cache_key(identity, nul_prompt_a, "1")) !=
                (make_text_embedding_cache_key(identity, nul_prompt_b, "1")),
            "embedded NUL prompt bytes");
    const std::string utf8 = "跑 jump\n";
    require((make_text_embedding_cache_key(identity, utf8, "1")) !=
                (make_text_embedding_cache_key(identity, "jump\n", "1")),
            "arbitrary UTF-8 bytes");
}


void test_identity_serialization() {
    text_embedding_file_identity base;
    base.role = "tokenizer.gguf";
    base.canonical_path = "/cache/model/tokenizer.gguf";
    base.size = 1234;
    base.mtime_seconds = 100;
    base.mtime_nanoseconds = 101;
    base.ctime_seconds = 200;
    base.ctime_nanoseconds = 201;
    base.device = 7;
    base.inode = 99;
    base.has_posix_identity = true;
    base.content = make_test_digest(5);
    auto serialized = [](const text_embedding_file_identity & file) {
        std::string out;
        text_embedding_append_file_identity(out, file);
        return out;
    };
    const std::string reference = serialized(base);
    auto changed = base;
    changed.role = "model.gguf";
    require(serialized(changed) != reference, "identity serialization covers role");
    changed = base;
    changed.canonical_path = "/other/model.gguf";
    require(serialized(changed) != reference, "identity serialization covers canonical path");
    changed = base;
    changed.size += 1;
    require(serialized(changed) != reference, "identity serialization covers size");
    changed = base;
    changed.mtime_nanoseconds += 1;
    require(serialized(changed) != reference, "identity serialization covers mtime");
    changed = base;
    changed.ctime_nanoseconds += 1;
    require(serialized(changed) != reference, "identity serialization covers ctime");
    changed = base;
    changed.device += 1;
    require(serialized(changed) != reference, "identity serialization covers device");
    changed = base;
    changed.inode += 1;
    require(serialized(changed) != reference, "identity serialization covers inode");
    changed = base;
    changed.has_posix_identity = false;
    require(serialized(changed) != reference, "identity serialization covers metadata mode");
    changed = base;
    changed.content = make_test_digest(6);
    require(serialized(changed) != reference, "identity serialization covers content digest");
    std::string identity_a;
    text_embedding_append_field(identity_a, "backend", "cpu");
    text_embedding_append_field(identity_a, "layer_chunk", "4");
    std::string identity_b;
    text_embedding_append_field(identity_b, "backend", "vulkan");
    text_embedding_append_field(identity_b, "layer_chunk", "4");
    require(make_text_embedding_cache_key(identity_a, "prompt", "1") !=
                make_text_embedding_cache_key(identity_b, "prompt", "1"),
            "backend identity changes key");
    std::string identity_c;
    text_embedding_append_field(identity_c, "backend", "cpu");
    text_embedding_append_field(identity_c, "layer_chunk", "8");
    require(make_text_embedding_cache_key(identity_a, "prompt", "1") !=
                make_text_embedding_cache_key(identity_c, "prompt", "1"),
            "layer chunk identity changes key");
}

void test_entry_serialization() {
    const auto key = make_test_digest(9);
    const auto value = make_test_vector(4);
    const auto bytes = serialize_text_embedding_entry(key, value);
    require(bytes.size() == text_embedding_cache_entry_bytes, "entry size constant");
    require(bytes.size() == 16464, "entry size documented 16464");
    require(std::memcmp(bytes.data(), "KMDEMB01", 8) == 0, "entry magic");
    require(text_embedding_read_u32_le(bytes.data() + 8) == text_embedding_cache_entry_version,
            "entry version");
    require(text_embedding_read_u32_le(bytes.data() + 12) == 4096, "entry dimensions");
    require(text_embedding_sha256_bytes(
                std::span<const std::uint8_t>(bytes.data() + 80, 16384)) ==
                text_embedding_sha256_bytes(std::span<const std::uint8_t>(
                    bytes.data() + 80, text_embedding_cache_payload_bytes)),
            "payload hash self-consistent");
    auto parsed = parse_text_embedding_entry(bytes, key);
    require(parsed.has_value(), "roundtrip parse");
    require(same_bytes(*parsed, value), "roundtrip memcmp bit-exact");
    require(std::memcmp(parsed->data(), value.data(), value.size() * sizeof(float)) == 0,
            "roundtrip raw bytes");

    require(!parse_text_embedding_entry(bytes, make_test_digest(10)).has_value(),
            "wrong key rejected");
    auto wrong_magic = bytes;
    wrong_magic[0] = 'X';
    require(!parse_text_embedding_entry(wrong_magic, key).has_value(), "bad magic rejected");
    auto wrong_version = bytes;
    text_embedding_write_u32_le(wrong_version.data() + 8, 2);
    require(!parse_text_embedding_entry(wrong_version, key).has_value(), "bad version rejected");
    auto wrong_dims = bytes;
    text_embedding_write_u32_le(wrong_dims.data() + 12, 4095);
    require(!parse_text_embedding_entry(wrong_dims, key).has_value(), "bad dims rejected");
    auto flipped_payload = bytes;
    flipped_payload[80] ^= 0x01u;
    require(!parse_text_embedding_entry(flipped_payload, key).has_value(),
            "payload checksum mismatch rejected");
    auto flipped_checksum = bytes;
    flipped_checksum[48] ^= 0x80u;
    require(!parse_text_embedding_entry(flipped_checksum, key).has_value(),
            "header checksum mismatch rejected");
    auto truncated = bytes;
    truncated.pop_back();
    require(!parse_text_embedding_entry(truncated, key).has_value(), "truncated rejected");
    auto extra = bytes;
    extra.push_back(0);
    require(!parse_text_embedding_entry(extra, key).has_value(), "extra byte rejected");
    require(!parse_text_embedding_entry({}, key).has_value(), "empty rejected");

    auto nonfinite = bytes;
    text_embedding_write_u32_le(nonfinite.data() + 80, 0x7fc00000u); // quiet NaN
    const auto nonfinite_hash = text_embedding_sha256_bytes(
        std::span<const std::uint8_t>(nonfinite.data() + 80,
                                      text_embedding_cache_payload_bytes));
    std::memcpy(nonfinite.data() + 48, nonfinite_hash.data(), nonfinite_hash.size());
    require(!parse_text_embedding_entry(nonfinite, key).has_value(),
            "finite check rejects NaN even with valid checksum");
    auto infinite = bytes;
    text_embedding_write_u32_le(infinite.data() + 80 + 4, 0x7f800000u);
    const auto infinite_hash = text_embedding_sha256_bytes(
        std::span<const std::uint8_t>(infinite.data() + 80,
                                      text_embedding_cache_payload_bytes));
    std::memcpy(infinite.data() + 48, infinite_hash.data(), infinite_hash.size());
    require(!parse_text_embedding_entry(infinite, key).has_value(),
            "finite check rejects infinity");
}

void test_memory_cache_lru() {
    text_embedding_memory_cache cache(3);
    const auto a = make_test_digest(1);
    const auto b = make_test_digest(2);
    const auto c = make_test_digest(3);
    const auto d = make_test_digest(4);
    const auto va = make_test_vector(1);
    const auto vb = make_test_vector(2);
    const auto vc = make_test_vector(3);
    const auto vd = make_test_vector(4);
    cache.store(a, va);
    cache.store(b, vb);
    cache.store(c, vc);
    require(cache.size() == 3, "capacity 3 full");
    auto hit_a = cache.lookup(a);
    require(hit_a && same_bytes(*hit_a, va), "lookup a");
    cache.store(d, vd);
    require(cache.size() == 3, "cache stays bounded");
    require(!cache.lookup(b).has_value(), "least recently used evicted");
    require(cache.lookup(a)->data()[3] == va[3] && cache.lookup(c).has_value() &&
                cache.lookup(d).has_value(), "recent entries retained");
    cache.set_capacity(1);
    require(cache.size() == 1, "capacity shrink trims");
    require(cache.lookup(d).has_value(), "most recently used remains after shrink");
    cache.set_capacity(0);
    cache.store(a, va);
    require(cache.size() == 0, "capacity zero stores nothing");

    text_embedding_vector nonfinite = make_test_vector(9);
    nonfinite[7] = std::numeric_limits<float>::quiet_NaN();
    text_embedding_memory_cache finite_cache(4);
    finite_cache.store(make_test_digest(11), nonfinite);
    require(finite_cache.size() == 0, "memory cache rejects non-finite value");
    finite_cache.clear();
}

void test_memory_cache_threads() {
    text_embedding_memory_cache cache(16);
    const auto key = make_test_digest(42);
    const auto value = make_test_vector(5);
    std::atomic<bool> failed{false};
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([&, t]() {
            for (int i = 0; i < 500; ++i) {
                if ((t + i) % 3 == 0) {
                    cache.store(key, value);
                } else {
                    auto found = cache.lookup(key);
                    if (found && !same_bytes(*found, value)) failed.store(true);
                }
                const auto other_key = make_test_digest(
                    static_cast<std::uint8_t>(100 + t * 10 + i % 5));
                if (i % 7 == 0) {
                    cache.store(other_key, make_test_vector(static_cast<std::uint8_t>(t)));
                } else {
                    (void)cache.lookup(other_key);
                }
            }
        });
    }
    for (auto & thread : threads) thread.join();
    require(!failed.load(), "concurrent cache values intact");
    require(cache.size() <= cache.capacity(), "concurrent bounded size");
    cache.clear();
}

std::uint64_t count_cache_entries(const std::filesystem::path & directory) {
    std::uint64_t count = 0;
    std::error_code ec;
    for (const auto & entry : std::filesystem::directory_iterator(directory, ec)) {
        if (ec) break;
        if (!entry.is_regular_file(ec) || ec) continue;
        const auto filename = entry.path().filename();
        if (filename.extension().string() == text_embedding_cache_entry_suffix &&
            text_embedding_is_hex_name(filename.stem().string())) {
            ++count;
        }
    }
    return count;
}

std::size_t count_temp_files(const std::filesystem::path & directory) {
    std::size_t count = 0;
    std::error_code ec;
    for (const auto & entry : std::filesystem::directory_iterator(directory, ec)) {
        if (ec) break;
        if (entry.path().filename().extension() == ".tmp") ++count;
    }
    return count;
}

void test_disk_cache_basic() {
    temp_directory temp("kimodo-cache-basic");
    const auto cache_dir = temp.path() / "nested" / "cache";
    const auto key = make_test_digest(21);
    const auto other_key = make_test_digest(22);
    const auto value = make_test_vector(6);

    require(!lookup_text_embedding_disk_cache(cache_dir, key).value.has_value(),
            "missing directory lookup is a miss");
    require(write_text_embedding_disk_cache(cache_dir, key, value, 1024),
            "disk write succeeds");
    const auto entry_path = text_embedding_cache_entry_path(cache_dir, key);
    require(std::filesystem::file_size(entry_path) == text_embedding_cache_entry_bytes,
            "entry file size");
#if defined(__unix__) || defined(__APPLE__)
    struct stat dir_stat{};
    struct stat file_stat{};
    require(::stat(cache_dir.string().c_str(), &dir_stat) == 0, "stat cache dir");
    require(::stat(entry_path.string().c_str(), &file_stat) == 0, "stat entry");
    require((dir_stat.st_mode & 0777) == 0700, "new cache dir mode 0700");
    require((file_stat.st_mode & 0777) == 0600, "new cache entry mode 0600");
#endif
    auto hit = lookup_text_embedding_disk_cache(cache_dir, key);
    require(hit.value && same_bytes(*hit.value, value), "disk lookup bit-exact");
    require(!hit.corrupt, "valid entry not corrupt");
    require(!lookup_text_embedding_disk_cache(cache_dir, other_key).value.has_value(),
            "unknown key miss");

    // A valid entry copied under another key's filename must be rejected and
    // removed without touching the original.
    const auto other_path = text_embedding_cache_entry_path(cache_dir, other_key);
    std::filesystem::copy_file(entry_path, other_path);
    auto wrong_key = lookup_text_embedding_disk_cache(cache_dir, other_key);
    require(!wrong_key.value && wrong_key.corrupt, "wrong-key entry rejected");
    require(!std::filesystem::exists(other_path), "wrong-key entry removed");
    require(std::filesystem::exists(entry_path), "original entry untouched");

    // Corrupt entry replacement paths.
    const auto good_bytes = read_file_bytes(entry_path);
    auto expect_corrupt_then_repair = [&](const std::vector<std::uint8_t> & corrupted,
                                          const std::string & label) {
        write_file_bytes(entry_path, corrupted);
        auto lookup = lookup_text_embedding_disk_cache(cache_dir, key);
        require(!lookup.value.has_value(), label + ": corrupt entry is a miss");
        require(lookup.corrupt, label + ": corrupt flag");
        require(!std::filesystem::exists(entry_path), label + ": corrupt entry removed");
        require(write_text_embedding_disk_cache(cache_dir, key, value, 1024),
                label + ": rewrite succeeds");
        auto repaired = lookup_text_embedding_disk_cache(cache_dir, key);
        require(repaired.value && same_bytes(*repaired.value, value),
                label + ": repaired entry readable");
        write_file_bytes(entry_path, good_bytes);
    };
    auto bad_magic = good_bytes;
    bad_magic[0] ^= 0xffu;
    expect_corrupt_then_repair(bad_magic, "bad magic");
    auto bad_version = good_bytes;
    text_embedding_write_u32_le(bad_version.data() + 8, 99);
    expect_corrupt_then_repair(bad_version, "bad version");
    auto bad_dims = good_bytes;
    text_embedding_write_u32_le(bad_dims.data() + 12, 2048);
    expect_corrupt_then_repair(bad_dims, "bad dims");
    auto bad_key = good_bytes;
    bad_key[16] ^= 0x01u;
    expect_corrupt_then_repair(bad_key, "wrong key header");
    auto bad_checksum = good_bytes;
    bad_checksum[48] ^= 0x10u;
    expect_corrupt_then_repair(bad_checksum, "bad checksum");
    auto bad_payload = good_bytes;
    bad_payload[100] ^= 0x04u;
    expect_corrupt_then_repair(bad_payload, "corrupt payload");
    auto truncated = good_bytes;
    truncated.resize(100);
    expect_corrupt_then_repair(truncated, "truncated");
    auto extra = good_bytes;
    extra.push_back(0x55u);
    expect_corrupt_then_repair(extra, "extra bytes");
    auto nonfinite = good_bytes;
    text_embedding_write_u32_le(nonfinite.data() + 80, 0x7fc00000u);
    const auto nonfinite_hash = text_embedding_sha256_bytes(
        std::span<const std::uint8_t>(nonfinite.data() + 80,
                                      text_embedding_cache_payload_bytes));
    std::memcpy(nonfinite.data() + 48, nonfinite_hash.data(), nonfinite_hash.size());
    expect_corrupt_then_repair(nonfinite, "non-finite payload");
#if defined(__unix__) || defined(__APPLE__)
    // A symlink planted at the entry path is not followed; it is removed and
    // the target file is preserved.
    const auto target = temp.path() / "symlink-target.bin";
    write_file_bytes(target, good_bytes);
    std::filesystem::remove(entry_path);
    require(::symlink(target.string().c_str(), entry_path.string().c_str()) == 0,
            "create symlink entry");
    auto symlink_lookup = lookup_text_embedding_disk_cache(cache_dir, key);
    require(!symlink_lookup.value && symlink_lookup.corrupt, "symlink entry rejected");
    require(!std::filesystem::exists(entry_path), "symlink entry removed");
    require(std::filesystem::exists(target), "symlink target preserved");
    require(write_text_embedding_disk_cache(cache_dir, key, value, 1024),
            "rewrite after symlink removal");
#endif

    // Existing regular file at the cache directory path fails gracefully.
    const auto file_as_dir = temp.path() / "plain-file";
    write_file_bytes(file_as_dir, {1, 2, 3});
    require(!write_text_embedding_disk_cache(file_as_dir, key, value, 1024),
            "write into non-directory fails without throwing");
}

void test_disk_cache_eviction() {
    temp_directory temp("kimodo-cache-evict");
    const auto cache_dir = temp.path() / "cache";
    const auto k1 = make_test_digest(31);
    const auto k2 = make_test_digest(32);
    const auto k3 = make_test_digest(33);
    const auto k4 = make_test_digest(34);
    require(write_text_embedding_disk_cache(cache_dir, k1, make_test_vector(1), 2), "write k1");
    require(write_text_embedding_disk_cache(cache_dir, k2, make_test_vector(2), 2), "write k2");
    const auto p1 = text_embedding_cache_entry_path(cache_dir, k1);
    const auto p2 = text_embedding_cache_entry_path(cache_dir, k2);
    const auto base = std::filesystem::file_time_type::clock::now();
    std::error_code ec;
    std::filesystem::last_write_time(p1, base - std::chrono::seconds(20), ec);
    require(!ec, "set old mtime p1");
    std::filesystem::last_write_time(p2, base - std::chrono::seconds(30), ec);
    require(!ec, "set old mtime p2");
    // Unrelated files are ignored and preserved.
    write_file_bytes(cache_dir / "notes.txt", {42});
    write_file_bytes(cache_dir / "not-a-hex-name.kmdemb", {43});
    require(write_text_embedding_disk_cache(cache_dir, k3, make_test_vector(3), 2), "write k3");
    require(count_cache_entries(cache_dir) == 2, "eviction bound max 2");
    require(!std::filesystem::exists(p2), "oldest entry evicted");
    require(std::filesystem::exists(p1), "newer entry kept");
    require(std::filesystem::exists(text_embedding_cache_entry_path(cache_dir, k3)),
            "new entry kept");
    require(std::filesystem::exists(cache_dir / "notes.txt") &&
                std::filesystem::exists(cache_dir / "not-a-hex-name.kmdemb"),
            "unrelated files preserved");

    // Touch through lookup marks an entry recent; make the ordering explicit
    // (k1 at base, k3 ten seconds older, k4 current and protected as the new
    // entry) so the next write must evict k3 even on a coarse-timestamp
    // filesystem.
    auto touch = lookup_text_embedding_disk_cache(cache_dir, k1);
    require(touch.value.has_value(), "lookup before touch eviction");
    const auto p3 = text_embedding_cache_entry_path(cache_dir, k3);
    std::filesystem::last_write_time(p3, base - std::chrono::seconds(10), ec);
    require(!ec, "set older mtime p3");
    std::filesystem::last_write_time(p1, base, ec);
    require(!ec, "set recent mtime p1");
    require(write_text_embedding_disk_cache(cache_dir, k4, make_test_vector(4), 2), "write k4");
    require(count_cache_entries(cache_dir) == 2, "eviction bound stays 2");
    require(std::filesystem::exists(p1), "recently used entry retained");
    require(std::filesystem::exists(text_embedding_cache_entry_path(cache_dir, k4)),
            "k4 kept");
    require(!std::filesystem::exists(text_embedding_cache_entry_path(cache_dir, k3)),
            "k3 evicted");
    require(count_temp_files(cache_dir) == 0, "no temp files leaked");
}

void test_disk_cache_concurrency() {
    temp_directory temp("kimodo-cache-concurrent");
    const auto cache_dir = temp.path() / "cache";
    const auto key = make_test_digest(51);
    const auto value = make_test_vector(11);
    std::atomic<bool> failed{false};
    std::atomic<int> reads{0};
    std::vector<std::thread> threads;
    for (int w = 0; w < 4; ++w) {
        threads.emplace_back([&]() {
            for (int i = 0; i < 12; ++i) {
                if (!write_text_embedding_disk_cache(cache_dir, key, value, 1024))
                    failed.store(true);
            }
        });
    }
    for (int r = 0; r < 4; ++r) {
        threads.emplace_back([&]() {
            for (int i = 0; i < 60; ++i) {
                auto hit = lookup_text_embedding_disk_cache(cache_dir, key);
                if (hit.corrupt) failed.store(true);
                if (hit.value) {
                    reads.fetch_add(1);
                    if (!same_bytes(*hit.value, value)) failed.store(true);
                }
            }
        });
    }
    // Different keys concurrently written must all persist independently.
    const std::vector<text_embedding_cache_digest> extra_keys{
        make_test_digest(52), make_test_digest(53), make_test_digest(54)};
    for (int t = 0; t < 3; ++t) {
        threads.emplace_back([&, t]() {
            if (!write_text_embedding_disk_cache(cache_dir, extra_keys[static_cast<std::size_t>(t)],
                                                 make_test_vector(static_cast<std::uint8_t>(20 + t)),
                                                 1024)) {
                failed.store(true);
            }
        });
    }
    for (auto & thread : threads) thread.join();
    require(!failed.load(), "concurrent disk reads/writes succeeded");
    (void)reads;
    require(count_temp_files(cache_dir) == 0, "concurrent writes leave no temp files");
    require(count_cache_entries(cache_dir) == 4, "final entry count");
    for (std::size_t t = 0; t < extra_keys.size(); ++t) {
        auto hit = lookup_text_embedding_disk_cache(cache_dir, extra_keys[t]);
        require(hit.value && same_bytes(*hit.value,
                                        make_test_vector(static_cast<std::uint8_t>(20 + t))),
                "independent concurrent key intact");
    }
}

void test_disk_cache_cross_process() {
#if defined(__unix__) || defined(__APPLE__)
    temp_directory temp("kimodo-cache-process");
    const auto cache_dir = temp.path() / "cache";
    const auto key = make_test_digest(61);
    const std::string key_hex = hex_digest(key);
    const std::string self_path = []() -> std::string {
        char buffer[4096]{};
        const ssize_t length = ::readlink("/proc/self/exe", buffer, sizeof(buffer) - 1);
        if (length > 0) return std::string(buffer, static_cast<std::size_t>(length));
        return "kimodo-embedding-cache-test";
    }();
    auto run_child = [&](const char * mode) {
        const pid_t pid = ::fork();
        require(pid >= 0, "fork child process");
        if (pid == 0) {
            ::execl(self_path.c_str(), self_path.c_str(), mode, cache_dir.c_str(),
                    key_hex.c_str(), "7", static_cast<char *>(nullptr));
            _exit(127);
        }
        int status = 0;
        require(::waitpid(pid, &status, 0) == pid, "wait child");
        require(WIFEXITED(status) && WEXITSTATUS(status) == 0,
                std::string("child mode ") + mode + " succeeded");
    };
    run_child("--child-write");
    const auto expected = make_test_vector(7);
    auto hit = lookup_text_embedding_disk_cache(cache_dir, key);
    require(hit.value && same_bytes(*hit.value, expected),
            "entry written by child process is readable");
    std::filesystem::remove(text_embedding_cache_entry_path(cache_dir, key));
    require(write_text_embedding_disk_cache(cache_dir, key, expected, 1024),
            "parent writes entry");
    run_child("--child-read");
#endif
}

void test_file_identity() {
    temp_directory temp("kimodo-cache-identity");
    const auto file = temp.path() / "weights.bin";
    std::vector<std::uint8_t> bytes(2u * 1024u * 1024u);
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = static_cast<std::uint8_t>((i * 31u + 7u) & 0xffu);
    }
    write_file_bytes(file, bytes);
    auto full = text_embedding_fingerprint_file(
        file, text_embedding_file_fingerprint_kind::full_content);
    require(full.has_value(), "fingerprint full file");
    require(full->size == bytes.size(), "fingerprint size");
    require(!full->canonical_path.empty(), "canonical path populated");
    require(text_embedding_file_stat_matches(*full), "fresh stat matches");
    auto sampled = text_embedding_fingerprint_file(
        file, text_embedding_file_fingerprint_kind::sampled_gguf);
    require(sampled.has_value(), "fingerprint sampled file");
    require(sampled->content != full->content, "full vs sampled content hashes differ");
    require(sampled->content == text_embedding_fingerprint_file(
                file, text_embedding_file_fingerprint_kind::sampled_gguf)->content,
            "sampled fingerprint deterministic");
#if defined(__unix__) || defined(__APPLE__)
    require(sampled->has_posix_identity && sampled->inode != 0, "posix identity captured");
    const auto saved_mtime = std::filesystem::last_write_time(file);
    for (const std::size_t offset : {std::size_t{100}, bytes.size() / 2, bytes.size() - 100}) {
        bytes[offset] ^= 0x5au;
        write_file_bytes(file, bytes);
        std::filesystem::last_write_time(file, saved_mtime);
        require(!text_embedding_file_stat_matches(*sampled),
                "ctime/stat change invalidates even with restored mtime");
        auto changed = text_embedding_fingerprint_file(
            file, text_embedding_file_fingerprint_kind::sampled_gguf);
        require(changed.has_value() && changed->content != sampled->content,
                "sampled content fingerprint changes for metadata/middle/suffix offsets");
        bytes[offset] ^= 0x5au;
        write_file_bytes(file, bytes);
        std::filesystem::last_write_time(file, saved_mtime);
    }
    const auto small = temp.path() / "small.bin";
    write_file_bytes(small, {1, 2, 3, 4});
    auto small_identity = text_embedding_fingerprint_file(
        small, text_embedding_file_fingerprint_kind::sampled_gguf);
    require(small_identity.has_value(), "small sampled file");
    write_file_bytes(small, {1, 2, 3, 5});
    auto small_changed = text_embedding_fingerprint_file(
        small, text_embedding_file_fingerprint_kind::sampled_gguf);
    require(small_changed.has_value() && small_changed->content != small_identity->content,
            "small sampled file hashes full content");
    write_file_bytes(small, {1, 2, 3, 4});

    const auto alias = temp.path() / "weights-link.bin";
    std::error_code ec;
    std::filesystem::create_symlink(file, alias, ec);
    if (!ec) {
        auto alias_identity = text_embedding_fingerprint_file(
            alias, text_embedding_file_fingerprint_kind::full_content);
        require(alias_identity.has_value(), "symlink fingerprint");
        require(alias_identity->canonical_path ==
                    text_embedding_canonical_path(file).value(),
                "canonical path resolves symlink");
    }
#endif
    const auto missing = temp.path() / "missing.bin";
    require(!text_embedding_fingerprint_file(
                missing, text_embedding_file_fingerprint_kind::full_content).has_value(),
            "missing file fingerprint fails");
}

void test_config() {
    env_restore restore{{"KIMODO_TEXT_EMBEDDING_CACHE", "KIMODO_TEXT_EMBEDDING_CACHE_DIR",
                         "KIMODO_TEXT_EMBEDDING_CACHE_MAX_ENTRIES",
                         "KIMODO_TEXT_EMBEDDING_CACHE_MEMORY_ENTRIES",
                         "XDG_CACHE_HOME", "HOME"}};
    auto clear_all = []() {
        env_restore::unset_env("KIMODO_TEXT_EMBEDDING_CACHE");
        env_restore::unset_env("KIMODO_TEXT_EMBEDDING_CACHE_DIR");
        env_restore::unset_env("KIMODO_TEXT_EMBEDDING_CACHE_MAX_ENTRIES");
        env_restore::unset_env("KIMODO_TEXT_EMBEDDING_CACHE_MEMORY_ENTRIES");
    };
    clear_all();
    auto defaults = text_embedding_cache_config_from_environment();
    require(defaults.has_value(), "default config parses");
    require(defaults->mode == text_embedding_cache_mode::memory, "default memory mode");
    require(defaults->max_disk_entries == 1024 && defaults->max_memory_entries == 64,
            "default bounds");

    for (const char * value : {"off", "0", "false", "no", " OFF "}) {
        env_restore::set_env("KIMODO_TEXT_EMBEDDING_CACHE", value);
        auto config = text_embedding_cache_config_from_environment();
        require(config && config->mode == text_embedding_cache_mode::off, "off value");
    }
    for (const char * value : {"memory", "on", "1", "true"}) {
        env_restore::set_env("KIMODO_TEXT_EMBEDDING_CACHE", value);
        auto config = text_embedding_cache_config_from_environment();
        require(config && config->mode == text_embedding_cache_mode::memory, "memory value");
    }
    env_restore::set_env("KIMODO_TEXT_EMBEDDING_CACHE", "bogus");
    require(!text_embedding_cache_config_from_environment().has_value(),
            "invalid mode rejected");

    clear_all();
    const auto explicit_dir = std::filesystem::temp_directory_path() / "kimodo-config-dir";
    env_restore::set_env("KIMODO_TEXT_EMBEDDING_CACHE_DIR", explicit_dir.string());
    auto dir_config = text_embedding_cache_config_from_environment();
    require(dir_config && dir_config->mode == text_embedding_cache_mode::disk &&
                dir_config->directory == explicit_dir,
            "cache dir implies disk mode");
    env_restore::set_env("KIMODO_TEXT_EMBEDDING_CACHE", "disk");
    auto disk_config = text_embedding_cache_config_from_environment();
    require(disk_config && disk_config->mode == text_embedding_cache_mode::disk &&
                disk_config->directory == explicit_dir,
            "disk mode with explicit dir");
    env_restore::set_env("KIMODO_TEXT_EMBEDDING_CACHE", "memory");
    auto memory_config = text_embedding_cache_config_from_environment();
    require(memory_config && memory_config->mode == text_embedding_cache_mode::memory,
            "explicit memory mode wins over dir");
    env_restore::set_env("KIMODO_TEXT_EMBEDDING_CACHE", "off");
    auto off_config = text_embedding_cache_config_from_environment();
    require(off_config && off_config->mode == text_embedding_cache_mode::off,
            "explicit off wins over dir");

    clear_all();
    env_restore::set_env("KIMODO_TEXT_EMBEDDING_CACHE", "disk");
    env_restore::set_env("XDG_CACHE_HOME", (std::filesystem::temp_directory_path() / "xdg-root").string());
    env_restore::set_env("HOME", (std::filesystem::temp_directory_path() / "home-root").string());
    auto default_disk = text_embedding_cache_config_from_environment();
    require(default_disk && default_disk->mode == text_embedding_cache_mode::disk &&
                !default_disk->directory.empty(),
            "default disk dir resolved");
    require(default_disk->directory.string().find("kimodo") != std::string::npos,
            "default disk dir mentions kimodo");

    env_restore::set_env("KIMODO_TEXT_EMBEDDING_CACHE_MAX_ENTRIES", "7");
    env_restore::set_env("KIMODO_TEXT_EMBEDDING_CACHE_MEMORY_ENTRIES", "3");
    auto bounds = text_embedding_cache_config_from_environment();
    require(bounds && bounds->max_disk_entries == 7 && bounds->max_memory_entries == 3,
            "bounds parsed");
    for (const char * bad : {"0", "-1", "abc", "1000001", "7x"}) {
        env_restore::set_env("KIMODO_TEXT_EMBEDDING_CACHE_MAX_ENTRIES", bad);
        require(!text_embedding_cache_config_from_environment().has_value(),
                std::string("invalid max entries rejected: ") + bad);
    }
}

struct fake_encoder {
    int calls = 0;
    std::expected<text_embedding_vector, std::string> result =
        make_test_vector(77);
    std::expected<text_embedding_vector, std::string> operator()() {
        ++calls;
        return result;
    }
};

void test_cached_encode_flow() {
    env_restore restore{{"KIMODO_TEXT_EMBEDDING_CACHE", "KIMODO_TEXT_EMBEDDING_CACHE_DIR"}};
    const auto key_a = make_text_embedding_cache_key("identity", "prompt-a", "1");
    const auto key_b = make_text_embedding_cache_key("identity", "prompt-b", "1");

    text_embedding_cache_config memory_config;
    memory_config.mode = text_embedding_cache_mode::memory;
    text_embedding_memory_cache memory(8);
    fake_encoder encoder;
    bool hit_memory = false;
    bool hit_disk = false;
    auto first = text_embedding_cached_encode(memory_config, key_a, true,
                                              [&]() { return encoder(); }, memory,
                                              &hit_memory, &hit_disk);
    require(first && same_bytes(*first, make_test_vector(77)), "fake first result");
    require(encoder.calls == 1 && !hit_memory && !hit_disk, "fake miss invokes encoder");
    auto second = text_embedding_cached_encode(memory_config, key_a, true,
                                               [&]() { return encoder(); }, memory,
                                               &hit_memory, &hit_disk);
    require(second && same_bytes(*second, *first), "fake memory hit bit-exact");
    require(encoder.calls == 1 && hit_memory && !hit_disk, "fake second call hit memory");

    auto different_key = text_embedding_cached_encode(memory_config, key_b, true,
                                                      [&]() { return encoder(); }, memory,
                                                      &hit_memory, &hit_disk);
    require(different_key && encoder.calls == 2 && !hit_memory,
            "different key invokes encoder");

    auto stale = text_embedding_cached_encode(memory_config, key_a, false,
                                              [&]() { return encoder(); }, memory,
                                              &hit_memory, &hit_disk);
    require(stale && encoder.calls == 3 && !hit_memory,
            "identity mismatch bypasses memory cache");

    text_embedding_cache_config off_config;
    off_config.mode = text_embedding_cache_mode::off;
    auto disabled = text_embedding_cached_encode(off_config, key_a, true,
                                                 [&]() { return encoder(); }, memory,
                                                 &hit_memory, &hit_disk);
    require(disabled && encoder.calls == 4 && !hit_memory && !hit_disk,
            "disabled cache invokes encoder despite memory entry");

    temp_directory temp("kimodo-cache-flow");
    text_embedding_cache_config disk_config;
    disk_config.mode = text_embedding_cache_mode::disk;
    disk_config.directory = temp.path() / "cache";
    disk_config.max_disk_entries = 8;
    text_embedding_memory_cache disk_memory(8);
    fake_encoder disk_encoder;
    auto disk_miss = text_embedding_cached_encode(disk_config, key_a, true,
                                                  [&]() { return disk_encoder(); }, disk_memory,
                                                  &hit_memory, &hit_disk);
    require(disk_miss && same_bytes(*disk_miss, make_test_vector(77)),
            "disk miss result");
    require(disk_encoder.calls == 1 && !hit_memory && !hit_disk, "disk miss encode count");
    require(count_cache_entries(disk_config.directory) == 1, "disk entry written");

    text_embedding_memory_cache fresh_memory(8);
    auto disk_hit = text_embedding_cached_encode(disk_config, key_a, true,
                                                 [&]() { return disk_encoder(); }, fresh_memory,
                                                 &hit_memory, &hit_disk);
    require(disk_hit && same_bytes(*disk_hit, make_test_vector(77)),
            "disk hit bit-exact");
    require(disk_encoder.calls == 1 && !hit_memory && hit_disk,
            "fresh memory process gets disk hit");
    require(fresh_memory.size() == 1, "disk hit populated memory cache");

    // Corrupt the entry; the next lookup must miss, re-encode and repair.
    const auto entry_path = text_embedding_cache_entry_path(disk_config.directory, key_a);
    write_file_bytes(entry_path, {1, 2, 3});
    text_embedding_memory_cache after_corrupt_memory(8);
    auto repaired = text_embedding_cached_encode(disk_config, key_a, true,
                                                 [&]() { return disk_encoder(); },
                                                 after_corrupt_memory, &hit_memory, &hit_disk);
    require(repaired && same_bytes(*repaired, make_test_vector(77)),
            "corrupt disk entry re-encodes exact value");
    require(disk_encoder.calls == 2 && !hit_disk, "corrupt disk entry forces encode");
    require(std::filesystem::file_size(entry_path) == text_embedding_cache_entry_bytes,
            "corrupt disk entry replaced safely");
    text_embedding_memory_cache post_repair_memory(8);
    auto repaired_hit = text_embedding_cached_encode(disk_config, key_a, true,
                                                     [&]() { return disk_encoder(); },
                                                     post_repair_memory, &hit_memory, &hit_disk);
    require(repaired_hit && same_bytes(*repaired_hit, make_test_vector(77)) &&
                hit_disk && disk_encoder.calls == 2,
            "repaired entry readable from disk");

    // Identity mismatch must not read, write, or poison the disk cache.
    const auto key_c = make_text_embedding_cache_key("identity", "prompt-c", "1");
    auto stale_disk = text_embedding_cached_encode(disk_config, key_c, false,
                                                   [&]() { return disk_encoder(); },
                                                   post_repair_memory, &hit_memory, &hit_disk);
    require(stale_disk && !hit_memory && !hit_disk, "identity mismatch skips disk");
    require(!std::filesystem::exists(text_embedding_cache_entry_path(disk_config.directory, key_c)),
            "identity mismatch does not store entry");
    require(count_cache_entries(disk_config.directory) == 1,
            "only original disk entry exists");

    // Encoder errors are returned and not cached.
    const auto key_error = make_text_embedding_cache_key("identity", "prompt-error", "1");
    fake_encoder error_encoder;
    error_encoder.result = std::unexpected(std::string("synthetic encoder failure"));
    auto error_result = text_embedding_cached_encode(disk_config, key_error, true,
                                                     [&]() { return error_encoder(); },
                                                     post_repair_memory, &hit_memory, &hit_disk);
    require(!error_result && error_result.error() == "synthetic encoder failure",
            "encoder error propagates");
    require(!text_embedding_memory_cache(8).lookup(key_error).has_value() &&
                !std::filesystem::exists(text_embedding_cache_entry_path(disk_config.directory, key_error)),
            "encoder error not cached");
    auto retry = text_embedding_cached_encode(disk_config, key_error, true,
                                              [&]() { return error_encoder(); },
                                              post_repair_memory, &hit_memory, &hit_disk);
    require(!retry && error_encoder.calls == 2, "failed encode retried next time");

    // Non-finite encoder output is returned but never cached.
    const auto key_nan = make_text_embedding_cache_key("identity", "prompt-nan", "1");
    fake_encoder nan_encoder;
    text_embedding_vector nan_value = make_test_vector(88);
    nan_value[123] = std::numeric_limits<float>::quiet_NaN();
    nan_encoder.result = nan_value;
    auto nan_result = text_embedding_cached_encode(disk_config, key_nan, true,
                                                   [&]() { return nan_encoder(); },
                                                   post_repair_memory, &hit_memory, &hit_disk);
    require(nan_result.has_value(), "non-finite output still returned");
    require(nan_encoder.calls == 1, "non-finite first call");
    require(!std::filesystem::exists(text_embedding_cache_entry_path(disk_config.directory, key_nan)),
            "non-finite output not written to disk");
    auto nan_second = text_embedding_cached_encode(disk_config, key_nan, true,
                                                   [&]() { return nan_encoder(); },
                                                   post_repair_memory, &hit_memory, &hit_disk);
    require(nan_second.has_value() && nan_encoder.calls == 2 && !hit_memory && !hit_disk,
            "non-finite output not cached in memory");
}

} // namespace

int main(int argc, char ** argv) {
    if (argc == 5 && std::string_view(argv[1]) == "--child-write") {
        try {
            const auto key = parse_hex(argv[3]);
            const int seed = std::atoi(argv[4]);
            const auto value = make_test_vector(static_cast<std::uint8_t>(seed));
            return write_text_embedding_disk_cache(argv[2], key, value, 1024) ? 0 : 1;
        } catch (const std::exception & error) {
            std::fprintf(stderr, "child write error: %s\n", error.what());
            return 1;
        }
    }
    if (argc == 5 && std::string_view(argv[1]) == "--child-read") {
        try {
            const auto key = parse_hex(argv[3]);
            const int seed = std::atoi(argv[4]);
            const auto expected = make_test_vector(static_cast<std::uint8_t>(seed));
            auto hit = lookup_text_embedding_disk_cache(argv[2], key);
            return hit.value && same_bytes(*hit.value, expected) ? 0 : 1;
        } catch (const std::exception & error) {
            std::fprintf(stderr, "child read error: %s\n", error.what());
            return 1;
        }
    }
    try {
        test_sha256();
        test_key_derivation();
        test_identity_serialization();
        test_entry_serialization();
        test_memory_cache_lru();
        test_memory_cache_threads();
        test_disk_cache_basic();
        test_disk_cache_eviction();
        test_disk_cache_concurrency();
        test_disk_cache_cross_process();
        test_file_identity();
        test_config();
        test_cached_encode_flow();
        std::cout << "embedding cache model-free tests passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "embedding cache test failed: %s\n", error.what());
        return 1;
    }
}
