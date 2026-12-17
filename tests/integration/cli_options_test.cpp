// Independent (no-GGML) unit tests for the kmd-generate option parser and the
// upstream CFG resolution rules (M-11, M-13, L-047).  The parser/header lives
// in src/cli_options.hpp so it can be tested on model-free builds too.

#include "cli_options.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using kimodo_cli::cli_options;
using kimodo_cli::resolved_cfg;

cli_options parse_args(std::initializer_list<std::string> extra) {
    std::vector<std::string> storage{"kmd-generate", "ignored.gguf", "ignored-text"};
    storage.insert(storage.end(), extra.begin(), extra.end());
    std::vector<char *> argv;
    argv.reserve(storage.size());
    for (std::string &argument : storage) argv.push_back(argument.data());
    return kimodo_cli::parse_flags(static_cast<int>(argv.size()), argv.data());
}

bool parse_throws(std::initializer_list<std::string> extra) {
    try {
        (void)parse_args(extra);
        return false;
    } catch (const std::runtime_error &) {
        return true;
    }
}

bool resolve_throws(std::initializer_list<std::string> extra) {
    try {
        (void)kimodo_cli::resolve_cfg(parse_args(extra));
        return false;
    } catch (const std::runtime_error &) {
        return true;
    }
}

void test_strict_counts() {
    using kimodo::detail::parse_count;
    assert(parse_count<unsigned>("0", "count").value() == 0U);
    assert(parse_count<unsigned>("5", "count").value() == 5U);
    assert(parse_count<unsigned>("5", "count", 5U).value() == 5U);
    assert(!parse_count<unsigned>("6", "count", 5U));
    assert(!parse_count<unsigned>("", "count"));
    assert(!parse_count<unsigned>("+2", "count"));
    assert(!parse_count<unsigned>("-1", "count"));
    assert(!parse_count<unsigned>(" 5", "count"));
    assert(!parse_count<unsigned>("5 ", "count"));
    assert(!parse_count<unsigned>("5x", "count"));
    assert(!parse_count<unsigned>("4294967296", "count"));
    assert(!parse_count<unsigned>("4294967297", "count"));
    assert(!parse_count<std::uint64_t>("18446744073709551616", "count"));

    const auto parsed = parse_args({"--frames", "5", "--steps", "2", "--seed", "42",
                                    "--num-samples", "3", "--num-frames", "5,8"});
    assert(parsed.frames == 5 && parsed.steps == 2 && parsed.seed == 42);
    assert(parsed.num_samples == 3);
    assert(parsed.num_frames.size() == 2 && parsed.num_frames[0] == 5 && parsed.num_frames[1] == 8);

    // M-11 truncation/sign/whitespace/trailing-garbage cases.
    assert(parse_throws({"--frames", "4294967297"}));
    assert(parse_throws({"--frames", "429429429429429429429429"}));
    assert(parse_throws({"--frames", "-1"}));
    assert(parse_throws({"--frames", "+1"}));
    assert(parse_throws({"--frames", "5x"}));
    assert(parse_throws({"--steps", " 5"}));
    assert(parse_throws({"--steps", "5 "}));
    assert(parse_throws({"--num-samples", "-4294967295"}));
    assert(parse_throws({"--num-frames", "4,-1"}));
    assert(parse_throws({"--num-frames", ""}));
    assert(parse_throws({"--seed", "-1"}));
    assert(parse_throws({"--seed", "18446744073709551616"}));
    assert(parse_throws({"--seed", "7x"}));

    // L-050: observed/mask pairing is checked while parsing, before any load.
    assert(parse_throws({"--observed", "o.f32"}));
    assert(parse_throws({"--mask", "m.f32"}));
    const auto paired = parse_args({"--observed", "o.f32", "--mask", "m.f32"});
    assert(paired.observed_file == "o.f32" && paired.mask_file == "m.f32");
    assert(parse_args({"--help"}).help);
    assert(parse_args({"-h"}).help);
}

void test_cfg_resolution() {
    {
        const resolved_cfg cfg = kimodo_cli::resolve_cfg(parse_args({}));
        assert(cfg.type == kimodo::cfg_type::separated && cfg.text == 2.f && cfg.constraint == 2.f);
    }
    {
        const resolved_cfg cfg = kimodo_cli::resolve_cfg(parse_args({"--cfg-weight", "2"}));
        assert(cfg.type == kimodo::cfg_type::regular && cfg.text == 2.f && cfg.constraint == 2.f);
    }
    {
        const resolved_cfg cfg = kimodo_cli::resolve_cfg(parse_args({"--cfg-weight", "1.5,4"}));
        assert(cfg.type == kimodo::cfg_type::separated && cfg.text == 1.5f && cfg.constraint == 4.f);
    }
    {
        const resolved_cfg cfg = kimodo_cli::resolve_cfg(
            parse_args({"--cfg-type", "regular", "--cfg-weight", "3.5"}));
        assert(cfg.type == kimodo::cfg_type::regular && cfg.text == 3.5f && cfg.constraint == 3.5f);
    }
    {
        const resolved_cfg cfg = kimodo_cli::resolve_cfg(
            parse_args({"--cfg-type", "separated", "--cfg-weight", "1.5,4"}));
        assert(cfg.type == kimodo::cfg_type::separated && cfg.text == 1.5f && cfg.constraint == 4.f);
    }
    {
        const resolved_cfg cfg = kimodo_cli::resolve_cfg(
            parse_args({"--cfg-type", "nocfg"}));
        assert(cfg.type == kimodo::cfg_type::nocfg);
    }
    {
        const resolved_cfg cfg = kimodo_cli::resolve_cfg(
            parse_args({"--text-cfg", "1.5", "--constraint-cfg", "4"}));
        assert(cfg.type == kimodo::cfg_type::separated && cfg.text == 1.5f && cfg.constraint == 4.f);
    }
    {
        const resolved_cfg cfg = kimodo_cli::resolve_cfg(
            parse_args({"--cfg-type", "regular", "--text-cfg", "3"}));
        assert(cfg.type == kimodo::cfg_type::regular && cfg.text == 3.f && cfg.constraint == 3.f);
    }
    // M-13 invalid combinations.
    assert(resolve_throws({"--cfg-type", "nocfg", "--cfg-weight", "2"}));
    assert(resolve_throws({"--cfg-type", "nocfg", "--text-cfg", "2"}));
    assert(resolve_throws({"--cfg-weight", ""}));
    assert(resolve_throws({"--cfg-weight", "1,2,3"}));
    assert(resolve_throws({"--cfg-weight", "2,"}));
    assert(resolve_throws({"--cfg-type", "separated", "--cfg-weight", "2"}));
    assert(resolve_throws({"--cfg-type", "separated"}));
    assert(resolve_throws({"--cfg-type", "regular"}));
    assert(resolve_throws({"--cfg-type", "regular", "--cfg-weight", "1,2"}));
    assert(resolve_throws({"--cfg-type", "regular", "--cfg-weight", "2,2"}));
    assert(resolve_throws({"--cfg-weight", "3", "--text-cfg", "1"}));
    assert(resolve_throws({"--cfg-weight", "3", "--constraint-cfg", "1"}));
    assert(resolve_throws({"--cfg-type", "regular", "--text-cfg", "2",
                                      "--constraint-cfg", "2"}));
}
} // namespace

int main() {
    test_strict_counts();
    test_cfg_resolution();
    std::printf("cli options tests passed\n");
    return 0;
}
