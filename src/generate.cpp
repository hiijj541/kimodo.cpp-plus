// Command-line bridge for the localhost demo and the plus pipeline.  It
// deliberately uses only the public C++ model API, so the demo exercises the
// same text route as embedders.
#include <kimodo/kimodo.hpp>

#include "json_util.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <cmath>
#include <functional>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
void write_f32(const std::filesystem::path &path, const std::vector<float> &values) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot open " + path.string());
    out.write(reinterpret_cast<const char *>(values.data()),
              static_cast<std::streamsize>(values.size() * sizeof(float)));
    if (!out) throw std::runtime_error("cannot write " + path.string());
}

void write_text(const std::filesystem::path &path, const std::string &text) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot open " + path.string());
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    if (!out) throw std::runtime_error("cannot write " + path.string());
}

std::string read_text_file(const std::filesystem::path &path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot read " + path.string());
    return std::string(std::istreambuf_iterator<char>(input), {});
}

std::vector<float> read_f32_file(const std::filesystem::path &path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) throw std::runtime_error("cannot read " + path.string());
    const auto bytes = input.tellg();
    if (bytes < 0 || bytes % static_cast<std::streamoff>(sizeof(float)) != 0)
        throw std::runtime_error("invalid F32 file " + path.string());
    std::vector<float> values(static_cast<std::size_t>(bytes) / sizeof(float));
    input.seekg(0);
    input.read(reinterpret_cast<char *>(values.data()), bytes);
    if (!input) throw std::runtime_error("short F32 file " + path.string());
    return values;
}

void write_motion(const std::filesystem::path &output, const kimodo::motion_data &motion,
                  const std::string &suffix = {}) {
    std::filesystem::create_directories(output);
    write_f32(output / ("root_positions" + suffix + ".f32"), motion.root_positions);
    write_f32(output / ("local_rotations_xyzw" + suffix + ".f32"), motion.local_rotations_xyzw);
}

std::vector<std::string> split_fields(const std::string &line) {
    std::vector<std::string> fields;
    std::string field;
    std::istringstream input(line);
    while (std::getline(input, field, '\t')) fields.push_back(field);
    return fields;
}

std::string protocol_error(std::string message) {
    for (char &c : message) if (c == '\n' || c == '\r' || c == '\t') c = ' ';
    return message;
}

/* ---- SHA-256 (constraints JSON provenance for meta.json; no dependencies) ---- */
struct sha256_state {
    std::uint32_t h[8];
    std::uint64_t length = 0;
    unsigned char block[64];
    std::size_t used = 0;
};
constexpr std::uint32_t sha256_k[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
std::uint32_t rotr(std::uint32_t value, unsigned bits) { return (value >> bits) | (value << (32u - bits)); }
void sha256_compress(sha256_state &state, const unsigned char *block) {
    std::uint32_t w[64];
    for (unsigned i = 0; i < 16; ++i)
        w[i] = (std::uint32_t(block[i * 4]) << 24) | (std::uint32_t(block[i * 4 + 1]) << 16) |
               (std::uint32_t(block[i * 4 + 2]) << 8) | std::uint32_t(block[i * 4 + 3]);
    for (unsigned i = 16; i < 64; ++i) {
        const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    std::uint32_t a = state.h[0], b = state.h[1], c = state.h[2], d = state.h[3];
    std::uint32_t e = state.h[4], f = state.h[5], g = state.h[6], h = state.h[7];
    for (unsigned i = 0; i < 64; ++i) {
        const std::uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        const std::uint32_t choose = (e & f) ^ (~e & g);
        const std::uint32_t temp1 = h + s1 + choose + sha256_k[i] + w[i];
        const std::uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
        const std::uint32_t temp2 = s0 + majority;
        h = g; g = f; f = e; e = d + temp1; d = c; c = b; b = a; a = temp1 + temp2;
    }
    state.h[0] += a; state.h[1] += b; state.h[2] += c; state.h[3] += d;
    state.h[4] += e; state.h[5] += f; state.h[6] += g; state.h[7] += h;
}
void sha256_init(sha256_state &state) {
    state = sha256_state{};
    state.h[0] = 0x6a09e667u; state.h[1] = 0xbb67ae85u;
    state.h[2] = 0x3c6ef372u; state.h[3] = 0xa54ff53au;
    state.h[4] = 0x510e527fu; state.h[5] = 0x9b05688cu;
    state.h[6] = 0x1f83d9abu; state.h[7] = 0x5be0cd19u;
}
void sha256_update(sha256_state &state, const unsigned char *data, std::size_t size) {
    for (std::size_t i = 0; i < size; ++i) {
        state.block[state.used++] = data[i];
        if (state.used == 64) { sha256_compress(state, state.block); state.length += 512; state.used = 0; }
    }
}
std::string sha256_final_hex(sha256_state state) {
    const std::uint64_t bits = state.length + state.used * 8;
    state.block[state.used++] = 0x80;
    if (state.used > 56) {
        while (state.used < 64) state.block[state.used++] = 0;
        sha256_compress(state, state.block);
        state.used = 0;
    }
    while (state.used < 56) state.block[state.used++] = 0;
    for (int i = 7; i >= 0; --i) state.block[state.used++] = static_cast<unsigned char>((bits >> (i * 8)) & 0xffu);
    sha256_compress(state, state.block);
    char buffer[65];
    for (unsigned i = 0; i < 8; ++i)
        std::snprintf(buffer + i * 8, 9, "%08x", state.h[i]);
    return std::string(buffer, 64);
}
std::string sha256_file_hex(const std::filesystem::path &path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot read " + path.string());
    sha256_state state;
    sha256_init(state);
    std::array<char, 65536> buffer{};
    while (input) {
        input.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        const auto count = input.gcount();
        if (count > 0) sha256_update(state, reinterpret_cast<const unsigned char *>(buffer.data()),
                                     static_cast<std::size_t>(count));
    }
    return sha256_final_hex(state);
}

std::vector<std::string> split_comma(const std::string &text) {
    std::vector<std::string> fields;
    std::string field;
    std::istringstream input(text);
    while (std::getline(input, field, ',')) {
        if (!field.empty()) fields.push_back(field);
    }
    return fields;
}

unsigned parse_unsigned(const std::string &text, const char *what) {
    std::size_t consumed = 0;
    unsigned long value = 0;
    try {
        value = std::stoul(text, &consumed);
    } catch (const std::exception &) {
        throw std::runtime_error(std::string("invalid ") + what + ": " + text);
    }
    if (consumed != text.size()) throw std::runtime_error(std::string("invalid ") + what + ": " + text);
    return static_cast<unsigned>(value);
}

float parse_float_arg(const std::string &text, const char *what) {
    std::size_t consumed = 0;
    float value = 0.f;
    try {
        value = std::stof(text, &consumed);
    } catch (const std::exception &) {
        throw std::runtime_error(std::string("invalid ") + what + ": " + text);
    }
    if (consumed != text.size()) throw std::runtime_error(std::string("invalid ") + what + ": " + text);
    return value;
}

// One ordered prompt source: --text STRING (is_file == false) or --prompt FILE
// (is_file == true).  One entry per multi-prompt segment; a single entry keeps
// the legacy single-prompt behavior.
struct prompt_source {
    std::string value;
    bool is_file = false;
};

struct cli_options {
    std::string model_path;
    std::string text_path;
    std::vector<prompt_source> prompts;
    std::string prompts_file;
    std::string embedding_file;
    std::string constraints_file;
    std::string observed_file;
    std::string mask_file;
    std::string headings_file;
    std::string noise_file;
    std::string features_out;
    std::string stats_out;
    std::string out_dir;
    std::string condition_out;
    std::vector<unsigned> num_frames;
    bool multi_prompt = false;
    unsigned transition_frames = 5;
    unsigned frames = 0;
    unsigned num_samples = 1;
    unsigned steps = 100;
    std::uint64_t seed = 42;
    bool cfg_type_given = false;
    kimodo::cfg_type cfg = kimodo::cfg_type::separated;
    bool cfg_weight_given = false;
    std::vector<float> cfg_weights;
    std::optional<float> text_cfg;
    std::optional<float> constraint_cfg;
    std::optional<float> first_heading;
    bool observed_raw = false;
    bool observed_normalized = false;
    bool run_observed = false;
    bool help = false;
};

struct resolved_cfg {
    kimodo::cfg_type type = kimodo::cfg_type::separated;
    float text = 2.f;
    float constraint = 2.f;
};

void print_usage(const char *program) {
    std::cerr
        << "usage: " << program << " MOTION.gguf TEXT_BUNDLE PROMPT.txt FRAMES STEPS SEED OUTPUT_DIR\n"
        << "   or: " << program << " --server MOTION.gguf TEXT_BUNDLE\n"
        << "   or: " << program << " MOTION.gguf TEXT_BUNDLE --sequence TRANSITION STEPS SEED OUTPUT_DIR FRAME PROMPT.txt [...]\n"
        << "   or: " << program << " MOTION.gguf TEXT_BUNDLE --prompt PROMPT.txt --frames N [options]\n"
        << "   or: " << program << " MOTION.gguf TEXT_BUNDLE --text T1 --text T2 --num-frames N1,N2 \\\n"
        << "          [--num-transition-frames 5] [--constraints C.json] ... --features-out DIR\n"
        << "       (TEXT_BUNDLE may be - for the precomputed-embedding path)\n"
        << "\n"
        << "feature generation options:\n"
        << "  --prompt FILE        prompt file; repeatable, one segment prompt per occurrence\n"
        << "  --text STRING        inline prompt; repeatable, one segment prompt per occurrence\n"
        << "  --prompts-file FILE  multi-prompt segments, one prompt per line\n"
        << "  --embedding FILE     4096-value F32 embedding (multi-prompt: same for every segment)\n"
        << "  --multi-prompt       force multi-prompt/segment mode (implied by >1 prompt source)\n"
        << "  --num-transition-frames N   segment blend length, default 5\n"
        << "  --frames N | --num-frames N[,N...]                 single mode: per-sample frame counts;\n"
        << "                                                     multi mode: per-SEGMENT frame counts\n"
        << "  --num-samples N --steps N --seed N\n"
        << "  --cfg-type nocfg|regular|separated\n"
        << "  --cfg-weight W[,W]   --text-cfg W   --constraint-cfg W\n"
        << "  --first-heading-angle RAD\n"
        << "  --constraints FILE   constraints JSON (constraint-conditioned generation)\n"
        << "  --observed FILE --mask FILE [--observed-normalized|--observed-raw]\n"
        << "  --headings-file FILE   per-sample F32 first-heading angles\n"
        << "  --noise-file FILE      deterministic [num_samples,max_frames,motion_dim] F32 noise\n"
        << "  --condition-out DIR    write the normalized observed.f32/mask.f32/meta.json\n"
        << "  --features-out DIR     write features_XX.f32 + meta_XX.json\n"
        << "  --stats-out FILE       write normalization statistics JSON\n"
        << "  --out DIR              write legacy root_positions/local_rotations_xyzw\n";
}

cli_options parse_flags(int argc, char **argv) {
    cli_options options;
    options.model_path = argv[1];
    options.text_path = argv[2];
    if (options.text_path == "-") options.text_path.clear();
    const auto need_value = [&](int &index, const char *flag) -> std::string {
        if (index + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + flag);
        return argv[++index];
    };
    for (int index = 3; index < argc; ++index) {
        const std::string_view flag(argv[index]);
        if (flag == "--help" || flag == "-h") { options.help = true; }
        else if (flag == "--prompt") options.prompts.push_back({need_value(index, "--prompt"), true});
        else if (flag == "--text") options.prompts.push_back({need_value(index, "--text"), false});
        else if (flag == "--prompts-file") options.prompts_file = need_value(index, "--prompts-file");
        else if (flag == "--multi-prompt") options.multi_prompt = true;
        else if (flag == "--num-transition-frames")
            options.transition_frames = parse_unsigned(need_value(index, "--num-transition-frames"),
                                                       "num-transition-frames");
        else if (flag == "--embedding") options.embedding_file = need_value(index, "--embedding");
        else if (flag == "--frames") options.frames = parse_unsigned(need_value(index, "--frames"), "frames");
        else if (flag == "--num-frames") {
            for (const auto &field : split_comma(need_value(index, "--num-frames")))
                options.num_frames.push_back(parse_unsigned(field, "num-frames"));
        } else if (flag == "--num-samples") options.num_samples = parse_unsigned(need_value(index, "--num-samples"), "num-samples");
        else if (flag == "--steps" || flag == "--diffusion-steps") options.steps = parse_unsigned(need_value(index, flag == "--steps" ? "--steps" : "--diffusion-steps"), "steps");
        else if (flag == "--seed") {
            const std::string value = need_value(index, "--seed");
            std::size_t consumed = 0;
            try { options.seed = std::stoull(value, &consumed); }
            catch (const std::exception &) { throw std::runtime_error("invalid seed: " + value); }
            if (consumed != value.size()) throw std::runtime_error("invalid seed: " + value);
        } else if (flag == "--cfg-type") {
            auto parsed = kimodo::parse_cfg_type(need_value(index, "--cfg-type"));
            if (!parsed) throw std::runtime_error(parsed.error());
            options.cfg_type_given = true;
            options.cfg = *parsed;
        } else if (flag == "--cfg-weight") {
            options.cfg_weight_given = true;
            for (const auto &field : split_comma(need_value(index, "--cfg-weight")))
                options.cfg_weights.push_back(parse_float_arg(field, "cfg-weight"));
        } else if (flag == "--text-cfg") options.text_cfg = parse_float_arg(need_value(index, "--text-cfg"), "text-cfg");
        else if (flag == "--constraint-cfg") options.constraint_cfg = parse_float_arg(need_value(index, "--constraint-cfg"), "constraint-cfg");
        else if (flag == "--first-heading-angle") options.first_heading = parse_float_arg(need_value(index, "--first-heading-angle"), "first-heading-angle");
        else if (flag == "--constraints") options.constraints_file = need_value(index, "--constraints");
        else if (flag == "--observed") options.observed_file = need_value(index, "--observed");
        else if (flag == "--mask") options.mask_file = need_value(index, "--mask");
        else if (flag == "--observed-normalized") { options.observed_normalized = true; options.run_observed = true; }
        else if (flag == "--observed-raw") { options.observed_raw = true; options.run_observed = true; }
        else if (flag == "--headings-file") options.headings_file = need_value(index, "--headings-file");
        else if (flag == "--noise-file") options.noise_file = need_value(index, "--noise-file");
        else if (flag == "--features-out") options.features_out = need_value(index, "--features-out");
        else if (flag == "--stats-out") options.stats_out = need_value(index, "--stats-out");
        else if (flag == "--out") options.out_dir = need_value(index, "--out");
        else if (flag == "--condition-out") options.condition_out = need_value(index, "--condition-out");
        else if (flag == "--sequence" || flag == "--server") throw std::runtime_error("use the positional form for --sequence/--server");
        else throw std::runtime_error("unknown option: " + std::string(flag));
    }
    if (options.observed_raw && options.observed_normalized)
        throw std::runtime_error("--observed-raw and --observed-normalized are mutually exclusive");
    return options;
}

resolved_cfg resolve_cfg(const cli_options &options) {
    resolved_cfg result;
    std::vector<float> values;
    if (options.cfg_weight_given) values = options.cfg_weights;
    else if (options.text_cfg || options.constraint_cfg) {
        values.push_back(options.text_cfg.value_or(2.f));
        values.push_back(options.constraint_cfg.value_or(2.f));
    }
    if (options.cfg_type_given) result.type = options.cfg;
    else if (options.cfg_weight_given)
        result.type = values.size() == 1 ? kimodo::cfg_type::regular : kimodo::cfg_type::separated;
    else
        result.type = kimodo::cfg_type::separated;
    switch (result.type) {
        case kimodo::cfg_type::nocfg:
            if (options.cfg_weight_given || options.text_cfg || options.constraint_cfg)
                throw std::runtime_error("nocfg forbids --cfg-weight/--text-cfg/--constraint-cfg");
            break;
        case kimodo::cfg_type::regular:
            if (values.size() == 2 && values[0] != values[1])
                throw std::runtime_error("regular CFG requires a single guidance weight");
            result.text = result.constraint = values.empty() ? 2.f : values.front();
            break;
        case kimodo::cfg_type::separated:
            if (values.size() == 1) throw std::runtime_error("separated CFG requires two guidance weights");
            if (values.size() >= 2) { result.text = values[0]; result.constraint = values[1]; }
            break;
    }
    return result;
}

std::string sample_suffix(unsigned sample, bool multi) {
    if (!multi) return {};
    char buffer[16];
    std::snprintf(buffer, sizeof(buffer), "_%02u", sample);
    return buffer;
}

} // namespace
namespace {
std::optional<kimodo::motion_condition> build_external_condition(
    kimodo::model &model, const cli_options &options,
    const std::vector<unsigned> &frame_counts) {
    const unsigned num_samples = static_cast<unsigned>(frame_counts.size());
    const unsigned max_frames = *std::max_element(frame_counts.begin(), frame_counts.end());
    const unsigned dim = model.info().motion_dim;
    // Defensive duplicate of the run_flag_mode check: keep the helper safe for
    // any future caller that bypasses the CLI front end.
    if (!options.constraints_file.empty() &&
        (!options.observed_file.empty() || !options.mask_file.empty()))
        throw std::runtime_error("--constraints cannot be combined with --observed/--mask; "
                                 "supply exactly one conditioning source");
    kimodo::motion_condition condition;
    bool supplied = false;
    if (!options.constraints_file.empty()) {
        if (std::adjacent_find(frame_counts.begin(), frame_counts.end(),
                               std::not_equal_to<unsigned>()) != frame_counts.end())
            throw std::runtime_error("--constraints requires one shared frame count per batch");
        const std::string json = read_text_file(options.constraints_file);
        auto built = model.build_constraint_condition(json, frame_counts.front(), num_samples);
        if (!built) throw std::runtime_error(built.error());
        condition = std::move(*built);
        supplied = true;
    }
    if (!options.observed_file.empty() || !options.mask_file.empty()) {
        if (options.observed_file.empty() || options.mask_file.empty())
            throw std::runtime_error("--observed and --mask must be supplied together");
        const std::size_t expected = static_cast<std::size_t>(num_samples) * max_frames * dim;
        condition.observed = read_f32_file(options.observed_file);
        condition.mask = read_f32_file(options.mask_file);
        if (condition.observed.size() != expected || condition.mask.size() != expected)
            throw std::runtime_error("--observed/--mask must contain num_samples*max_frames*motion_dim F32 values");
        if (options.observed_raw) {
            auto stats = model.motion_statistics();
            if (!stats) throw std::runtime_error(stats.error());
            std::vector<float> mean(dim), stddev(dim);
            std::copy_n(stats->global_root_mean.begin(), 5, mean.begin());
            std::copy_n(stats->global_root_std.begin(), 5, stddev.begin());
            std::copy_n(stats->body_mean.begin(), model.info().body_dim, mean.begin() + 5);
            std::copy_n(stats->body_std.begin(), model.info().body_dim, stddev.begin() + 5);
            for (std::size_t i = 0; i < condition.observed.size(); ++i) {
                const std::size_t d = i % dim;
                // L-033/L-055: keep the square and eps addition separately
                // rounded (no FMA contraction on aarch64, matching torch).
                volatile float squared = stddev[d] * stddev[d];
                const float scale = std::sqrt(static_cast<float>(squared) +
                                              model.info().normalization_epsilon);
                condition.observed[i] = (condition.observed[i] - mean[d]) / scale;
            }
        }
        condition.frames = frame_counts;
        supplied = true;
    }
    if (!options.headings_file.empty()) {
        condition.first_heading = read_f32_file(options.headings_file);
        if (condition.first_heading.size() != num_samples)
            throw std::runtime_error("--headings-file must contain one F32 value per sample");
        supplied = true;
    }
    if (!supplied) return std::nullopt;
    return condition;
}

std::string json_float_array(const std::vector<float> &values) {
    std::string out = "[";
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i) out += ", ";
        char buffer[32];
        std::snprintf(buffer, sizeof(buffer), "%.9g", static_cast<double>(values[i]));
        std::string text(buffer);
        if (text.find_first_of(".eE") == std::string::npos) text += ".0";
        out += text;
    }
    out += "]";
    return out;
}

void write_condition_output(kimodo::model &model, const kimodo::motion_condition &condition,
                            const cli_options &options,
                            const std::vector<unsigned> &frame_counts) {
    const std::filesystem::path directory(options.condition_out);
    std::filesystem::create_directories(directory);
    write_f32(directory / "observed.f32", condition.observed);
    write_f32(directory / "mask.f32", condition.mask);
    auto stats = model.motion_statistics();
    if (!stats) throw std::runtime_error(stats.error());
    const unsigned frames = *std::max_element(frame_counts.begin(), frame_counts.end());
    std::size_t mask_true = 0;
    for (const float value : condition.mask) mask_true += value > 0.5f ? 1 : 0;
    std::string meta = "{\n";
    meta += "  \"format\": \"kimodo-constraint-condition-v1\",\n";
    meta += "  \"skeleton\": \"" + model.info().skeleton + "\",\n";
    meta += "  \"joints\": " + std::to_string(model.info().joints) + ",\n";
    meta += "  \"motion_dim\": " + std::to_string(model.info().motion_dim) + ",\n";
    meta += "  \"frames\": " + std::to_string(frames) + ",\n";
    meta += "  \"batch\": " + std::to_string(frame_counts.size()) + ",\n";
    meta += "  \"normalized\": true,\n";
    meta += "  \"mask_true\": " + std::to_string(mask_true) + ",\n";
    meta += "  \"stats\": {\"global_root\": {\"mean\": " + json_float_array(stats->global_root_mean) +
            ", \"std\": " + json_float_array(stats->global_root_std) + "},";
    meta += "\"local_root\": {\"mean\": " + json_float_array(stats->local_root_mean) +
            ", \"std\": " + json_float_array(stats->local_root_std) + "},";
    meta += "\"body\": {\"mean\": " + json_float_array(stats->body_mean) +
            ", \"std\": " + json_float_array(stats->body_std) + "}},\n";
    if (!options.constraints_file.empty()) {
        // The path is a JSON string value; escape it so Windows backslashes and
        // quotes cannot produce an unparsable meta.json.
        meta += "  \"constraints\": {\"path\": \"" + kimodo::detail::json_escape(options.constraints_file) +
                "\", \"sha256\": \"" + sha256_file_hex(options.constraints_file) + "\"},\n";
    }
    meta += "  \"observed_sha256\": \"" + sha256_file_hex(directory / "observed.f32") + "\",\n";
    meta += "  \"mask_sha256\": \"" + sha256_file_hex(directory / "mask.f32") + "\"\n";
    meta += "}\n";
    write_text(directory / "meta.json", meta);
}

std::string read_prompt_source(const prompt_source &source) {
    return source.is_file ? read_text_file(source.value) : source.value;
}

// --prompts-file: one prompt per line, trailing CR stripped, blank lines skipped.
std::vector<std::string> read_prompt_lines(const std::string &path) {
    const std::string text = read_text_file(path);
    std::vector<std::string> lines;
    std::istringstream input(text);
    std::string line;
    while (std::getline(input, line)) {
        while (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        lines.push_back(line);
    }
    return lines;
}

struct multi_prompt_plan {
    std::vector<std::string> prompts;  // one per segment; empty for embedding mode
    std::vector<unsigned> segment_frames;
    unsigned num_samples = 1;
    unsigned transition_frames = 5;
    bool embedding_mode = false;
};

// Validate + resolve the multi-prompt CLI surface.  Runs before the model is
// loaded so argument errors never depend on weights.
multi_prompt_plan resolve_multi_prompt(const cli_options &options) {
    multi_prompt_plan plan;
    if (!options.observed_file.empty() || !options.mask_file.empty())
        throw std::runtime_error("--observed/--mask are not supported in multi-prompt mode "
                                 "(external conditions are single-prompt only)");
    if (!options.condition_out.empty())
        throw std::runtime_error("--condition-out is not supported in multi-prompt mode");
    if (!options.headings_file.empty())
        throw std::runtime_error("--headings-file is not supported in multi-prompt mode "
                                 "(one first heading applies to every sample)");
    if (!options.noise_file.empty())
        throw std::runtime_error("--noise-file is not supported in multi-prompt mode "
                                 "(noise is drawn per segment)");
    if (options.num_samples == 0 || options.num_samples > 256)
        throw std::runtime_error("--num-samples must be in 1..256");
    if (options.transition_frames == 0 || options.transition_frames > 60)
        throw std::runtime_error("--num-transition-frames must be in 1..60");
    plan.num_samples = options.num_samples;
    plan.transition_frames = options.transition_frames;
    plan.embedding_mode = !options.embedding_file.empty();
    if (!options.prompts_file.empty()) {
        if (!options.prompts.empty())
            throw std::runtime_error("--prompts-file cannot be combined with --text/--prompt");
        plan.prompts = read_prompt_lines(options.prompts_file);
        if (plan.embedding_mode)
            throw std::runtime_error("--prompts-file cannot be combined with --embedding");
    } else {
        for (const prompt_source &source : options.prompts)
            plan.prompts.push_back(read_prompt_source(source));
    }
    if (plan.embedding_mode) {
        if (!plan.prompts.empty())
            throw std::runtime_error("--embedding cannot be combined with --text/--prompt/--prompts-file");
        if (options.num_frames.empty())
            throw std::runtime_error("multi-prompt --embedding requires --num-frames "
                                     "with one entry per segment");
        plan.segment_frames = options.num_frames;
    } else {
        if (plan.prompts.empty())
            throw std::runtime_error("multi-prompt mode requires --text/--prompt/--prompts-file "
                                     "or --embedding (use --multi-prompt to force it)");
        for (const std::string &prompt : plan.prompts)
            if (prompt.empty())
                throw std::runtime_error("multi-prompt segments must contain a non-empty prompt");
        if (options.num_frames.empty()) {
            if (options.frames == 0) throw std::runtime_error("--frames or --num-frames is required");
            plan.segment_frames.assign(plan.prompts.size(), options.frames);
        } else {
            if (options.num_frames.size() != plan.prompts.size())
                throw std::runtime_error("--num-frames must contain one frame count per segment (" +
                                         std::to_string(plan.prompts.size()) + " segments)");
            plan.segment_frames = options.num_frames;
        }
    }
    if (plan.segment_frames.empty())
        throw std::runtime_error("multi-prompt mode requires at least one segment");
    if (plan.segment_frames.size() > 16)
        throw std::runtime_error("multi-prompt mode supports at most 16 segments");
    if (options.frames != 0)
        for (const unsigned frames : plan.segment_frames)
            if (frames != options.frames)
                throw std::runtime_error("--frames contradicts the --num-frames list");
    for (std::size_t index = 0; index < plan.segment_frames.size(); ++index) {
        const unsigned frames = plan.segment_frames[index];
        if (frames < 2 || frames > 300)
            throw std::runtime_error("each --num-frames segment length must be in 2..300");
        if (index != 0 && plan.transition_frames >= frames)
            throw std::runtime_error("--num-transition-frames must be shorter than "
                                     "every following segment");
    }
    return plan;
}

// Upstream _multiprompt flag-mode path: one prompt/embedding per segment,
// optional full-sequence --constraints cropped per segment by the model API.
// This is upstream post_processing=False semantics (C++ has no
// post_process_motion); per-segment postprocessing remains a Python option.
void run_multi_prompt_mode(const cli_options &options, const resolved_cfg &cfg) {
    const multi_prompt_plan plan = resolve_multi_prompt(options);
    auto loaded = kimodo::model::load(options.model_path, options.text_path);
    if (!loaded) throw std::runtime_error(loaded.error());
    kimodo::model &model = **loaded;
    kimodo::feature_options feature_options;
    feature_options.num_samples = plan.num_samples;
    feature_options.diffusion_steps = options.steps;
    feature_options.seed = options.seed;
    feature_options.cfg = cfg.type;
    feature_options.text_cfg_weight = cfg.text;
    feature_options.constraint_cfg_weight = cfg.constraint;
    if (options.first_heading) {
        feature_options.has_first_heading_angle = true;
        feature_options.first_heading_angle = *options.first_heading;
    }
    std::string constraints_json;
    if (!options.constraints_file.empty())
        constraints_json = read_text_file(options.constraints_file);
    kimodo::motion_features features;
    if (plan.embedding_mode) {
        const auto embedding_values = read_f32_file(options.embedding_file);
        if (embedding_values.size() != kimodo::embedding_width)
            throw std::runtime_error("--embedding must contain exactly 4096 F32 values");
        std::array<float, kimodo::embedding_width> embedding{};
        std::copy(embedding_values.begin(), embedding_values.end(), embedding.begin());
        const std::vector<std::array<float, kimodo::embedding_width>> embeddings(
            plan.segment_frames.size(), embedding);
        auto generated = model.generate_embedding_features_sequence(
            embeddings, plan.segment_frames, plan.transition_frames, feature_options,
            constraints_json);
        if (!generated) throw std::runtime_error(generated.error());
        features = std::move(*generated);
    } else {
        std::vector<kimodo::prompt_segment> segments;
        segments.reserve(plan.prompts.size());
        for (std::size_t index = 0; index < plan.prompts.size(); ++index)
            segments.push_back({plan.prompts[index], plan.segment_frames[index]});
        auto generated = model.generate_text_features_sequence(
            segments, plan.transition_frames, feature_options, constraints_json);
        if (!generated) throw std::runtime_error(generated.error());
        features = std::move(*generated);
    }
    std::optional<kimodo::motion_stats> stats;
    if (!options.stats_out.empty() || !options.features_out.empty()) {
        auto value = model.motion_statistics();
        if (!value) throw std::runtime_error(value.error());
        stats = std::move(*value);
    }
    if (!options.stats_out.empty()) {
        write_text(options.stats_out, kimodo::motion_stats_json(*stats));
    }
    if (!options.features_out.empty()) {
        std::filesystem::create_directories(options.features_out);
        const bool multi = features.num_samples > 1;
        for (unsigned sample = 0; sample < features.num_samples; ++sample) {
            auto slice = kimodo::motion_features_sample(features, sample);
            if (!slice) throw std::runtime_error(slice.error());
            const std::string suffix = sample_suffix(sample, multi);
            write_f32(std::filesystem::path(options.features_out) / ("features" + suffix + ".f32"),
                      slice->data);
            kimodo::motion_features_meta meta;
            meta.prompt = plan.prompts.empty() ? std::string() : plan.prompts.front();
            meta.seed = options.seed;
            meta.diffusion_steps = options.steps;
            meta.cfg = cfg.type;
            meta.text_cfg_weight = cfg.text;
            meta.constraint_cfg_weight = cfg.constraint;
            if (options.first_heading) meta.first_heading_angle = *options.first_heading;
            meta.prompts = plan.prompts;
            meta.segment_frames = plan.segment_frames;
            meta.num_transition_frames = plan.transition_frames;
            meta.constraints_path = options.constraints_file;
            if (!options.constraints_file.empty())
                meta.constraints_sha256 = sha256_file_hex(options.constraints_file);
            if (stats) { meta.include_stats = true; meta.stats = *stats; }
            write_text(std::filesystem::path(options.features_out) / ("meta" + suffix + ".json"),
                       kimodo::motion_features_meta_json(*slice, meta));
        }
    }
    if (!options.out_dir.empty()) {
        std::filesystem::create_directories(options.out_dir);
        const bool multi = features.num_samples > 1;
        for (unsigned sample = 0; sample < features.num_samples; ++sample) {
            auto decoded = model.decode_features(features, sample);
            if (!decoded) throw std::runtime_error(decoded.error());
            write_motion(options.out_dir, *decoded, sample_suffix(sample, multi));
        }
    }
    std::cout << "generated " << features.num_samples << " multi-prompt sample(s), frames "
              << features.max_frames << " (segments:";
    for (const unsigned frames : plan.segment_frames) std::cout << ' ' << frames;
    std::cout << "), motion_dim " << features.motion_dim << ", transition_frames "
              << plan.transition_frames << ", cfg " << kimodo::cfg_type_name(cfg.type) << '\n';
}

void run_flag_mode(int argc, char **argv) {
    const cli_options options = parse_flags(argc, argv);
    if (options.help) { print_usage(argv[0]); return; }
    // constraints_json and an external observed/mask both define the same
    // conditioning tensor.  build_external_condition used to let the external
    // buffers silently replace the constraint condition; reject the ambiguous
    // combination up front, before any weights are loaded, matching the C API
    // contract ("supply either ..., not both").
    if (!options.constraints_file.empty() &&
        (!options.observed_file.empty() || !options.mask_file.empty()))
        throw std::runtime_error("--constraints cannot be combined with --observed/--mask; "
                                 "supply exactly one conditioning source");
    const resolved_cfg cfg = resolve_cfg(options);
    // An empty --text value was never a prompt source before T8b; keep that
    // single-prompt behavior.  More than one prompt source, --prompts-file, or
    // an explicit --multi-prompt switches to the segment (multi-prompt) path.
    std::size_t prompt_sources = options.prompts.size();
    if (options.prompts_file.empty() && prompt_sources == 1 &&
        !options.prompts[0].is_file && options.prompts[0].value.empty())
        prompt_sources = 0;
    if (options.multi_prompt || !options.prompts_file.empty() || prompt_sources > 1) {
        run_multi_prompt_mode(options, cfg);
        return;
    }
    const int sources = (prompt_sources != 0 ? 1 : 0) +
                        (options.embedding_file.empty() ? 0 : 1);
    if (sources > 1)
        throw std::runtime_error("at most one of --prompt/--text/--embedding may be given");
    if (sources == 0 && options.condition_out.empty())
        throw std::runtime_error(
            "exactly one of --prompt/--text/--embedding is required (or use --condition-out)");
    std::vector<unsigned> frame_counts;
    if (!options.num_frames.empty()) {
        frame_counts = options.num_frames;
        if (options.frames != 0 && options.frames != frame_counts.front())
            throw std::runtime_error("--frames contradicts the first --num-frames value");
        if (options.num_samples != 1 && options.num_samples != frame_counts.size())
            throw std::runtime_error("--num-samples contradicts the --num-frames list");
    } else {
        if (options.frames == 0) throw std::runtime_error("--frames or --num-frames is required");
        if (options.num_samples == 0 || options.num_samples > 256)
            throw std::runtime_error("--num-samples must be in 1..256");
        frame_counts.assign(options.num_samples, options.frames);
    }
    for (const unsigned value : frame_counts)
        if (value < 1 || value > 10000) throw std::runtime_error("frames must be in 1..10000");
    auto loaded = kimodo::model::load(options.model_path, options.text_path);
    if (!loaded) throw std::runtime_error(loaded.error());
    kimodo::model &model = **loaded;
    const unsigned num_samples = static_cast<unsigned>(frame_counts.size());
    auto condition = build_external_condition(model, options, frame_counts);
    if (!options.condition_out.empty()) {
        if (!condition)
            throw std::runtime_error("--condition-out requires --constraints or --observed/--mask");
        write_condition_output(model, *condition, options, frame_counts);
    }
    if (sources == 0) return;
    kimodo::feature_options feature_options;
    feature_options.frames_per_sample = frame_counts;
    feature_options.num_samples = num_samples;
    feature_options.diffusion_steps = options.steps;
    feature_options.seed = options.seed;
    feature_options.cfg = cfg.type;
    feature_options.text_cfg_weight = cfg.text;
    feature_options.constraint_cfg_weight = cfg.constraint;
    if (options.first_heading) {
        feature_options.has_first_heading_angle = true;
        feature_options.first_heading_angle = *options.first_heading;
    }
    if (!options.noise_file.empty()) feature_options.initial_noise = read_f32_file(options.noise_file);
    kimodo::motion_features features;
    std::string prompt;
    if (!options.embedding_file.empty()) {
        const auto embedding_values = read_f32_file(options.embedding_file);
        if (embedding_values.size() != kimodo::embedding_width)
            throw std::runtime_error("--embedding must contain exactly 4096 F32 values");
        std::array<float, kimodo::embedding_width> embedding{};
        std::copy(embedding_values.begin(), embedding_values.end(), embedding.begin());
        const std::vector<std::array<float, kimodo::embedding_width>> embeddings(num_samples, embedding);
        auto generated = model.generate_embedding_features(
            embeddings, feature_options, condition ? &*condition : nullptr);
        if (!generated) throw std::runtime_error(generated.error());
        features = std::move(*generated);
    } else {
        prompt = read_prompt_source(options.prompts.front());
        const std::string prompts[] = {prompt};
        auto generated = model.generate_text_features(
            prompts, feature_options, condition ? &*condition : nullptr);
        if (!generated) throw std::runtime_error(generated.error());
        features = std::move(*generated);
    }
    std::optional<kimodo::motion_stats> stats;
    if (!options.stats_out.empty() || !options.features_out.empty()) {
        auto value = model.motion_statistics();
        if (!value) throw std::runtime_error(value.error());
        stats = std::move(*value);
    }
    if (!options.stats_out.empty()) {
        write_text(options.stats_out, kimodo::motion_stats_json(*stats));
    }
    if (!options.features_out.empty()) {
        std::filesystem::create_directories(options.features_out);
        const bool multi = features.num_samples > 1;
        for (unsigned sample = 0; sample < features.num_samples; ++sample) {
            auto slice = kimodo::motion_features_sample(features, sample);
            if (!slice) throw std::runtime_error(slice.error());
            const std::string suffix = sample_suffix(sample, multi);
            write_f32(std::filesystem::path(options.features_out) / ("features" + suffix + ".f32"),
                      slice->data);
            kimodo::motion_features_meta meta;
            meta.prompt = prompt;
            meta.seed = options.seed;
            meta.diffusion_steps = options.steps;
            meta.cfg = cfg.type;
            meta.text_cfg_weight = cfg.text;
            meta.constraint_cfg_weight = cfg.constraint;
            if (options.first_heading) meta.first_heading_angle = *options.first_heading;
            else if (condition && !condition->first_heading.empty())
                meta.first_heading_angle = condition->first_heading[sample];
            meta.constraints_path = options.constraints_file;
            if (!options.constraints_file.empty())
                meta.constraints_sha256 = sha256_file_hex(options.constraints_file);
            if (stats) { meta.include_stats = true; meta.stats = *stats; }
            write_text(std::filesystem::path(options.features_out) / ("meta" + suffix + ".json"),
                       kimodo::motion_features_meta_json(*slice, meta));
        }
    }
    if (!options.out_dir.empty()) {
        std::filesystem::create_directories(options.out_dir);
        const bool multi = features.num_samples > 1;
        for (unsigned sample = 0; sample < features.num_samples; ++sample) {
            auto decoded = model.decode_features(features, sample);
            if (!decoded) throw std::runtime_error(decoded.error());
            write_motion(options.out_dir, *decoded, sample_suffix(sample, multi));
        }
    }
    std::cout << "generated " << features.num_samples << " sample(s), frames ";
    for (std::size_t i = 0; i < features.frames.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << features.frames[i];
    }
    std::cout << ", motion_dim " << features.motion_dim
              << ", cfg " << kimodo::cfg_type_name(cfg.type) << '\n';
}
} // namespace

int main(int argc, char **argv) try {
    if (argc == 4 && std::string_view(argv[1]) == "--server") {
        auto model = kimodo::model::load(argv[2], argv[3]);
        if (!model) throw std::runtime_error(model.error());
        std::string line;
        while (std::getline(std::cin, line)) {
            try {
                const auto fields = split_fields(line);
                if (fields.size() < 6 || (fields.size() - 4) % 2 != 0)
                    throw std::runtime_error("invalid server request");
                const auto transition = static_cast<unsigned>(std::stoul(fields[0]));
                const auto steps = static_cast<unsigned>(std::stoul(fields[1]));
                const auto seed = static_cast<std::uint64_t>(std::stoull(fields[2]));
                std::vector<kimodo::prompt_segment> segments;
                for (size_t index = 4; index < fields.size(); index += 2) {
                    std::ifstream prompt_file(fields[index + 1]);
                    const std::string prompt{std::istreambuf_iterator<char>(prompt_file), {}};
                    if (!prompt_file && prompt.empty()) throw std::runtime_error("cannot read sequence prompt");
                    segments.push_back({prompt, static_cast<unsigned>(std::stoul(fields[index]))});
                }
                auto motion = (*model)->generate_text_sequence(segments, transition, steps, seed, 2.F, 2.F);
                if (!motion) throw std::runtime_error(motion.error());
                write_motion(fields[3], *motion);
                std::cout << "OK\t" << motion->frames << '\t' << motion->joints << '\n' << std::flush;
            } catch (const std::exception &error) {
                std::cout << "ERR\t" << protocol_error(error.what()) << '\n' << std::flush;
            }
        }
        return 0;
    }
    if (argc >= 10 && std::string_view(argv[3]) == "--sequence") {
        if ((argc - 8) % 2 != 0) throw std::runtime_error("sequence requires FRAME PROMPT.txt pairs");
        const auto transition = static_cast<unsigned>(std::stoul(argv[4]));
        const auto steps = static_cast<unsigned>(std::stoul(argv[5]));
        const auto seed = static_cast<std::uint64_t>(std::stoull(argv[6]));
        std::vector<kimodo::prompt_segment> segments;
        for (int index=8; index<argc; index+=2) {
            std::ifstream prompt_file(argv[index+1]);
            const std::string prompt{std::istreambuf_iterator<char>(prompt_file), {}};
            if (!prompt_file && prompt.empty()) throw std::runtime_error("cannot read sequence prompt");
            segments.push_back({prompt, static_cast<unsigned>(std::stoul(argv[index]))});
        }
        auto model = kimodo::model::load(argv[1], argv[2]);
        if (!model) throw std::runtime_error(model.error());
        auto motion = (*model)->generate_text_sequence(segments, transition, steps, seed, 2.F, 2.F);
        if (!motion) throw std::runtime_error(motion.error());
        write_motion(argv[7], *motion);
        std::cout << "generated " << motion->frames << " frames with " << motion->joints << " joints\n";
        return 0;
    }
    bool has_flags = false;
    for (int index = 3; index < argc; ++index)
        if (std::string_view(argv[index]).starts_with("--")) has_flags = true;
    if (has_flags) { run_flag_mode(argc, argv); return 0; }
    if (argc != 8) {
        print_usage(argv[0]);
        return 2;
    }
    std::ifstream prompt_file(argv[3]);
    const std::string prompt{std::istreambuf_iterator<char>(prompt_file), {}};
    if (!prompt_file && prompt.empty()) throw std::runtime_error("cannot read prompt");
    const auto frames = static_cast<unsigned>(std::stoul(argv[4]));
    const auto steps = static_cast<unsigned>(std::stoul(argv[5]));
    const auto seed = static_cast<std::uint64_t>(std::stoull(argv[6]));
    auto model = kimodo::model::load(argv[1], argv[2]);
    if (!model) throw std::runtime_error(model.error());
    auto motion = (*model)->generate_text(prompt, frames, steps, seed, 2.F, 2.F);
    if (!motion) throw std::runtime_error(motion.error());
    write_motion(argv[7], *motion);
    std::cout << "generated " << motion->frames << " frames with " << motion->joints << " joints\n";
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
