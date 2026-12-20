// End-to-end CLI progress tests on a synthetic motion model.
//
// Uses the same sparse ~1 GiB synthetic GGUF pattern as cli_hardening_test.cpp
// and motion_cache_parity_test.cpp (with non-zero weights so multi-prompt
// sequence transition conditioning stays finite).  Verifies:
//   * auto-off on a non-TTY stderr (pipe) and no carriage-return output;
//   * explicit --progress/--no-progress flags and KIMODO_PROGRESS env
//     precedence (flag > env > default auto);
//   * forced-on plain progress lines (step/total, percent, elapsed/ETA,
//     sample/segment context) for single, batched multi-sample, multi-prompt
//     sequence and steps=1 runs;
//   * every output file (features, meta, decoded motion, condition-out,
//     stats) and stdout are byte-identical between progress off and forced on;
//   * --server keeps its stdout protocol and quiet stderr by default (and with
//     explicit KIMODO_PROGRESS=on when generation fails before sampling).

#include "synthetic_model.hpp"

#include <kimodo/kimodo.hpp>

#include "progress.hpp"

#include <array>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace {

using namespace std::filesystem;

std::string quote(const std::string &value) {
    std::string out = "\"";
    for (const char character : value) {
        if (character == '"' || character == '\\' || character == '$' || character == '`')
            out.push_back('\\');
        out.push_back(character);
    }
    out += "\"";
    return out;
}

std::string quote(const path &value) { return quote(value.string()); }

std::string read_optional(const path &file) {
    std::ifstream input(file, std::ios::binary);
    if (!input) return {};
    return std::string(std::istreambuf_iterator<char>(input), {});
}

void write_text(const path &file, const std::string &text) {
    std::ofstream output(file, std::ios::binary | std::ios::trunc);
    assert(output);
    output.write(text.data(), static_cast<std::streamsize>(text.size()));
    assert(output);
}

std::string unique_suffix() {
    static const std::string suffix = [] {
        std::random_device device;
        const auto stamp = static_cast<unsigned long long>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        const auto bits = (static_cast<unsigned long long>(device()) << 32) ^
                          static_cast<unsigned long long>(device());
        return std::to_string(stamp) + "-" + std::to_string(bits);
    }();
    return suffix;
}

path unique_directory(const char *prefix) {
    const auto base = temp_directory_path();
    for (unsigned attempt = 0; attempt < 64; ++attempt) {
        const auto candidate =
            base / (std::string(prefix) + "-" + unique_suffix() + "-" + std::to_string(attempt));
        std::error_code error;
        if (create_directories(candidate, error) && !error) return candidate;
    }
    throw std::runtime_error("cannot create unique test directory");
}

void write_synthetic_weights(std::ofstream &out, const std::string &name,
                             std::uint64_t offset, std::uint64_t elements) {
    (void) offset;
    const auto fill = [&](auto &&generate) {
        std::vector<float> values(static_cast<std::size_t>(elements));
        for (std::size_t i = 0; i < values.size(); ++i)
            values[i] = generate(static_cast<std::uint64_t>(i));
        out.write(reinterpret_cast<const char *>(values.data()),
                  static_cast<std::streamsize>(values.size() * sizeof(float)));
    };
    const auto ends_with = [&](std::string_view suffix) {
        return std::string_view(name).ends_with(suffix);
    };
    if (ends_with("input_linear.weight")) {
        fill([](std::uint64_t i) {
            return 0.01f * static_cast<float>(static_cast<int>((i * 13 + 7) % 19) - 9);
        });
    } else if (ends_with("output_linear.weight")) {
        fill([](std::uint64_t i) {
            return 0.02f * static_cast<float>(static_cast<int>((i * 7 + 2) % 11) - 5);
        });
    } else if (ends_with("output_linear.bias")) {
        fill([](std::uint64_t i) {
            return 0.05f * static_cast<float>(static_cast<int>((i * 3 + 1) % 7) - 3);
        });
    } else if (ends_with("embed_text.weight")) {
        fill([](std::uint64_t i) {
            return 0.0005f * static_cast<float>(static_cast<int>((i * 11 + 5) % 23) - 11);
        });
    } else if (ends_with("embed_text.bias")) {
        fill([](std::uint64_t i) {
            return 0.005f * static_cast<float>(static_cast<int>(i % 13) - 6);
        });
    } else if (ends_with("embed_timestep.time_embed.0.weight") ||
               ends_with("embed_timestep.time_embed.2.weight")) {
        fill([](std::uint64_t i) {
            return 0.002f * static_cast<float>(static_cast<int>((i * 19 + 3) % 29) - 14);
        });
    } else if (ends_with("embed_timestep.time_embed.0.bias") ||
               ends_with("embed_timestep.time_embed.2.bias")) {
        fill([](std::uint64_t i) {
            return 0.003f * static_cast<float>(static_cast<int>(i % 17) - 8);
        });
    } else if (ends_with("linear_first_heading_angle.weight")) {
        fill([](std::uint64_t i) {
            return 0.004f * static_cast<float>(static_cast<int>((i * 5 + 1) % 11) - 5);
        });
    } else if (ends_with("linear_first_heading_angle.bias")) {
        fill([](std::uint64_t i) {
            return 0.002f * static_cast<float>(static_cast<int>(i % 5) - 2);
        });
    } else if (ends_with("layers.0.self_attn.in_proj_weight")) {
        fill([](std::uint64_t i) {
            return 0.002f * static_cast<float>(static_cast<int>((i * 17 + 3) % 23) - 11);
        });
    } else if (ends_with("layers.0.self_attn.out_proj.weight")) {
        fill([](std::uint64_t i) {
            return 0.002f * static_cast<float>(static_cast<int>((i * 29 + 5) % 31) - 15);
        });
    } else if (ends_with("norm1.weight") || ends_with("norm2.weight")) {
        fill([](std::uint64_t) { return 1.0f; });
    } else if (ends_with("self_attn.in_proj_bias") ||
               ends_with("self_attn.out_proj.bias") || ends_with("linear1.bias") ||
               ends_with("linear2.bias") || ends_with("norm1.bias") ||
               ends_with("norm2.bias")) {
        fill([](std::uint64_t i) {
            return 0.001f * static_cast<float>(static_cast<int>(i % 9) - 4);
        });
    }
}

bool contains(const std::string &text, const char *needle) {
    return text.find(needle) != std::string::npos;
}

std::size_t count_occurrences(const std::string &text, const char *needle) {
    std::size_t count = 0;
    std::size_t position = 0;
    const std::string_view needle_view(needle);
    while ((position = text.find(needle_view, position)) != std::string::npos) {
        ++count;
        position += needle_view.size();
    }
    return count;
}

struct run_snapshot {
    int status = 0;
    std::string stdout_text;
    std::string stderr_text;
    std::map<std::string, std::string> files;
};

void collect_files(const path &directory, const path &base,
                   std::map<std::string, std::string> &files) {
    if (!is_directory(directory)) return;
    for (const auto &entry : recursive_directory_iterator(directory)) {
        if (!entry.is_regular_file()) continue;
        files[entry.path().lexically_relative(base).generic_string()] =
            read_optional(entry.path());
    }
}

run_snapshot execute_generation(const path &cli, const path &scratch, unsigned &counter,
                                const std::vector<std::string> &arguments,
                                const path &run_directory,
                                const std::optional<std::string> &progress_env) {
    create_directories(run_directory);
    const auto out_file = scratch / ("progress-out-" + std::to_string(counter) + ".txt");
    const auto err_file = scratch / ("progress-err-" + std::to_string(counter) + ".txt");
    ++counter;
    std::string command = "unset KIMODO_PROGRESS KIMODO_PROFILE; "
                          "export KIMODO_BACKEND=cpu KIMODO_THREADS=4; ";
    if (progress_env) command += "export KIMODO_PROGRESS=" + quote(*progress_env) + "; ";
    command += quote(cli);
    for (const std::string &argument : arguments) {
        command += ' ';
        command += quote(argument);
    }
    command += " > " + quote(out_file) + " 2> " + quote(err_file);
    run_snapshot snapshot;
    snapshot.status = std::system(command.c_str());
    snapshot.stdout_text = read_optional(out_file);
    snapshot.stderr_text = read_optional(err_file);
    collect_files(run_directory, run_directory, snapshot.files);
    return snapshot;
}

void require_run_ok(const run_snapshot &snapshot, const char *label) {
    if (snapshot.status != 0) {
        std::fprintf(stderr, "%s failed (status=%d)\nstderr:\n%s\nstdout:\n%s\n", label,
                     snapshot.status, snapshot.stderr_text.c_str(),
                     snapshot.stdout_text.c_str());
        assert(snapshot.status == 0);
    }
}

// All generated artifacts and stdout must be byte-for-byte identical.
void require_bit_exact(const run_snapshot &baseline, const run_snapshot &other,
                       const char *label) {
    require_run_ok(other, label);
    assert(other.stdout_text == baseline.stdout_text);
    assert(other.files == baseline.files);
}

void require_no_progress(const run_snapshot &snapshot, const char *label) {
    if (contains(snapshot.stderr_text, "progress denoise") ||
        snapshot.stderr_text.find('\r') != std::string::npos) {
        std::fprintf(stderr, "%s unexpectedly emitted progress:\n%s\n", label,
                     snapshot.stderr_text.c_str());
        assert(false);
    }
}

std::vector<std::string> standard_arguments(const path &model, const path &embedding,
                                            const path &run_directory) {
    return {model.string(), "-", "--embedding", embedding.string(), "--seed", "7",
            "--features-out", (run_directory / "features").string(), "--out",
            (run_directory / "out").string()};
}

void test_auto_off_flags_and_env_precedence(const path &cli, const path &scratch,
                                            const path &model, const path &embedding,
                                            unsigned &counter) {
    const auto run_with = [&](const char *label, const std::vector<std::string> &extra,
                              const std::optional<std::string> &env) {
        const auto run_directory = scratch / ("precedence-" + std::string(label));
        std::vector<std::string> arguments = standard_arguments(
            model, embedding, run_directory);
        arguments.insert(arguments.end(), extra.begin(), extra.end());
        arguments.insert(arguments.end(), {"--frames", "2", "--steps", "2"});
        run_snapshot snapshot =
            execute_generation(cli, scratch, counter, arguments, run_directory, env);
        require_run_ok(snapshot, label);
        return snapshot;
    };

    // Default auto on piped (non-TTY) stderr is off.
    const run_snapshot off = run_with("auto-unset", {}, std::nullopt);
    require_no_progress(off, "auto-unset");
    assert(contains(off.stdout_text, "generated 1 sample(s), frames 2"));
    assert(off.files.count("features/features.f32") == 1);
    assert(off.files.count("features/meta.json") == 1);
    assert(off.files.count("out/root_positions.f32") == 1);
    assert(off.files.count("out/local_rotations_xyzw.f32") == 1);

    const run_snapshot env_off = run_with("env-off", {}, std::string("off"));
    require_bit_exact(off, env_off, "env-off");
    require_no_progress(env_off, "env-off");

    const run_snapshot env_auto = run_with("env-auto", {}, std::string("auto"));
    require_bit_exact(off, env_auto, "env-auto");
    require_no_progress(env_auto, "env-auto");

    // --no-progress / --progress=off override KIMODO_PROGRESS=on.
    const run_snapshot flag_off = run_with("flag-off-over-env-on", {"--no-progress"},
                                           std::string("on"));
    require_bit_exact(off, flag_off, "flag-off-over-env-on");
    require_no_progress(flag_off, "flag-off-over-env-on");

    const run_snapshot flag_eq_off = run_with("flag-eq-off-over-env-on",
                                              {"--progress=off"}, std::string("on"));
    require_bit_exact(off, flag_eq_off, "flag-eq-off-over-env-on");
    require_no_progress(flag_eq_off, "flag-eq-off-over-env-on");

    // --progress=auto overrides KIMODO_PROGRESS=on; piped stderr stays off.
    const run_snapshot flag_auto = run_with("flag-auto-over-env-on",
                                            {"--progress=auto"}, std::string("on"));
    require_bit_exact(off, flag_auto, "flag-auto-over-env-on");
    require_no_progress(flag_auto, "flag-auto-over-env-on");

    // Explicit on forced even when piped; env on alone; --progress on overrides env off.
    const run_snapshot flag_on = run_with("flag-on-over-env-off", {"--progress", "on"},
                                          std::string("off"));
    require_bit_exact(off, flag_on, "flag-on-over-env-off");
    assert(contains(flag_on.stderr_text, "progress denoise 0/2 (0%) elapsed=0.0s eta=--\n"));
    assert(contains(flag_on.stderr_text, "progress denoise 1/2 (50%) elapsed="));
    assert(contains(flag_on.stderr_text, "progress denoise 2/2 (100%) elapsed="));
    assert(contains(flag_on.stderr_text, " eta=0.0s\n"));
    assert(flag_on.stderr_text.find('\r') == std::string::npos);
    assert(count_occurrences(flag_on.stderr_text, "progress denoise ") == 3);

    const run_snapshot env_on = run_with("env-on", {}, std::string("on"));
    require_bit_exact(off, env_on, "env-on");
    assert(count_occurrences(env_on.stderr_text, "progress denoise ") == 3);

    const run_snapshot flag_eq_on = run_with("flag-eq-on", {"--progress=on"},
                                             std::nullopt);
    require_bit_exact(off, flag_eq_on, "flag-eq-on");
    assert(count_occurrences(flag_eq_on.stderr_text, "progress denoise ") == 3);
}

void test_steps_one_and_condition_outputs(const path &cli, const path &scratch,
                                          const path &model, const path &embedding,
                                          unsigned &counter) {
    const auto constraints = scratch / "progress-constraints.json";
    write_text(constraints,
               "[{\"type\": \"root2d\", \"frame_indices\": [0, 2], "
               "\"smooth_root_2d\": [[0.0, 0.0], [0.5, 0.25]]}]");
    const auto make_run = [&](const char *label, const std::vector<std::string> &extra,
                              const std::optional<std::string> &env) {
        const auto run_directory = scratch / ("steps-one-" + std::string(label));
        std::vector<std::string> arguments{
            model.string(), "-", "--embedding", embedding.string(), "--frames", "3",
            "--steps", "1", "--seed", "11", "--constraints", constraints.string(),
            "--features-out", (run_directory / "features").string(), "--condition-out",
            (run_directory / "condition").string(), "--stats-out",
            (run_directory / "stats.json").string(), "--out",
            (run_directory / "out").string()};
        arguments.insert(arguments.end(), extra.begin(), extra.end());
        run_snapshot snapshot =
            execute_generation(cli, scratch, counter, arguments, run_directory, env);
        require_run_ok(snapshot, label);
        return snapshot;
    };
    const run_snapshot off = make_run("off", {"--no-progress"}, std::nullopt);
    require_no_progress(off, "steps-one-off");
    for (const char *relative : {"condition/observed.f32", "condition/mask.f32",
                                 "condition/meta.json", "features/features.f32",
                                 "features/meta.json", "stats.json",
                                 "out/root_positions.f32",
                                 "out/local_rotations_xyzw.f32"}) {
        assert(off.files.count(relative) == 1);
        assert(!off.files.at(relative).empty());
    }
    const run_snapshot on = make_run("on", {"--progress", "on"}, std::string("off"));
    require_bit_exact(off, on, "steps-one-on");
    assert(contains(on.stderr_text, "progress denoise 0/1 (0%) elapsed=0.0s eta=--\n"));
    assert(contains(on.stderr_text, "progress denoise 1/1 (100%) elapsed="));
    assert(count_occurrences(on.stderr_text, "progress denoise ") == 2);
}

void test_multi_sample_batch(const path &cli, const path &scratch, const path &model,
                             const path &embedding, unsigned &counter) {
    const auto run = [&](const char *label, const std::vector<std::string> &extra,
                         const std::optional<std::string> &env) {
        const auto run_directory = scratch / ("multi-sample-" + std::string(label));
        std::vector<std::string> arguments{
            model.string(), "-", "--embedding", embedding.string(), "--num-frames", "2,3",
            "--steps", "2", "--seed", "9", "--features-out",
            (run_directory / "features").string(), "--out",
            (run_directory / "out").string()};
        arguments.insert(arguments.end(), extra.begin(), extra.end());
        run_snapshot snapshot =
            execute_generation(cli, scratch, counter, arguments, run_directory, env);
        require_run_ok(snapshot, label);
        return snapshot;
    };
    const run_snapshot off = run("off", {"--no-progress"}, std::nullopt);
    assert(off.files.count("features/features_00.f32") == 1);
    assert(off.files.count("features/features_01.f32") == 1);
    assert(off.files.count("out/root_positions_00.f32") == 1);
    assert(off.files.count("out/root_positions_01.f32") == 1);
    const run_snapshot on = run("on", {"--progress", "on"}, std::nullopt);
    require_bit_exact(off, on, "multi-sample-on");
    assert(contains(on.stderr_text, "progress denoise 0/2 (0%)"));
    assert(contains(on.stderr_text, "samples=2"));
    assert(contains(on.stderr_text, "progress denoise 2/2 (100%)"));
    assert(count_occurrences(on.stderr_text, "progress denoise ") == 3);
}

void test_multi_prompt_sequence(const path &cli, const path &scratch, const path &model,
                                const path &embedding, unsigned &counter) {
    const auto make_run = [&](const char *label, const std::vector<std::string> &extra,
                              const std::optional<std::string> &env) {
        const auto run_directory = scratch / ("multi-prompt-" + std::string(label));
        std::vector<std::string> arguments{
            model.string(), "-", "--embedding", embedding.string(), "--multi-prompt",
            "--num-frames", "2,3", "--num-transition-frames", "1", "--num-samples", "2",
            "--steps", "1", "--seed", "9", "--features-out",
            (run_directory / "features").string(), "--out",
            (run_directory / "out").string()};
        arguments.insert(arguments.end(), extra.begin(), extra.end());
        run_snapshot snapshot =
            execute_generation(cli, scratch, counter, arguments, run_directory, env);
        require_run_ok(snapshot, label);
        return snapshot;
    };
    const run_snapshot off = make_run("off", {"--no-progress"}, std::nullopt);
    require_no_progress(off, "multi-prompt-off");
    assert(off.files.count("features/features_00.f32") == 1);
    assert(off.files.count("features/features_01.f32") == 1);
    assert(contains(off.stdout_text, "multi-prompt sample(s), frames 5"));
    const run_snapshot on = make_run("on", {"--progress", "on"}, std::nullopt);
    require_bit_exact(off, on, "multi-prompt-on");
    assert(contains(on.stderr_text, "progress denoise 0/4 (0%)"));
    assert(contains(on.stderr_text, "sample=2/2"));
    assert(contains(on.stderr_text, "segment=2/2"));
    assert(contains(on.stderr_text, "step=1/1"));
    assert(contains(on.stderr_text, "progress denoise 4/4 (100%)"));
    assert(count_occurrences(on.stderr_text, "progress denoise ") == 5);
}

#if !defined(_WIN32)
void test_library_opt_in_and_bit_exact(const path &model_path) {
    auto loaded = kimodo::model::load(model_path.string(), "");
    assert(loaded);
    kimodo::model &model = **loaded;
    std::array<float, kimodo::embedding_width> embedding{};
    for (std::size_t index = 0; index < embedding.size(); ++index)
        embedding[index] = 0.001f * static_cast<float>(index % 97) - 0.05f;
    assert(kimodo::detail::active_progress_reporter() == nullptr);
    auto base = model.generate_embedding(embedding, 2, 1, 7, 2.f, 2.f);
    assert(base);
    int fds[2] = {-1, -1};
    assert(::pipe(fds) == 0);
    {
        kimodo::detail::progress_reporter reporter(kimodo::detail::progress_mode::on, fds[1],
                                                   0);
        assert(reporter.enabled());
        kimodo::detail::set_active_progress_reporter(&reporter);
        auto with_progress = model.generate_embedding(embedding, 2, 1, 7, 2.f, 2.f);
        kimodo::detail::set_active_progress_reporter(nullptr);
        assert(with_progress);
        assert(kimodo::detail::active_progress_reporter() == nullptr);
        assert(with_progress->frames == base->frames);
        assert(with_progress->joints == base->joints);
        const auto bit_equal = [](const std::vector<float> &lhs,
                                  const std::vector<float> &rhs) {
            return lhs.size() == rhs.size() &&
                   (lhs.empty() ||
                    std::memcmp(lhs.data(), rhs.data(), lhs.size() * sizeof(float)) == 0);
        };
        assert(!base->root_positions.empty());
        assert(bit_equal(with_progress->root_positions, base->root_positions));
        assert(bit_equal(with_progress->local_rotations_xyzw,
                         base->local_rotations_xyzw));
    }
    ::close(fds[1]);
    std::string progress;
    char buffer[4096];
    for (;;) {
        const ssize_t count = ::read(fds[0], buffer, sizeof(buffer));
        if (count <= 0) break;
        progress.append(buffer, static_cast<std::size_t>(count));
    }
    ::close(fds[0]);
    assert(contains(progress, "progress denoise 0/1 (0%) elapsed=0.0s eta=--\n"));
    assert(contains(progress, "progress denoise 1/1 (100%) elapsed="));
    assert(count_occurrences(progress, "progress denoise ") == 2);
}
#endif

void test_server_quiet_by_default(const path &cli, const path &scratch, const path &model,
                                  unsigned &counter) {
    const auto root = scratch / "server-root";
    create_directories(root);
    write_text(root / "prompt.txt", "walk forward");
    const auto request_file = scratch / "server-request.txt";
    write_text(request_file,
               "1\t2\t42\t" + (root / "out").string() + "\t2\t" + (root / "prompt.txt").string() +
                   "\n");
    const auto run_server = [&](const std::optional<std::string> &env) {
        const auto out_file = scratch / ("server-out-" + std::to_string(counter) + ".txt");
        const auto err_file = scratch / ("server-err-" + std::to_string(counter) + ".txt");
        ++counter;
        std::string command = "unset KIMODO_PROGRESS KIMODO_PROFILE; "
                              "export KIMODO_BACKEND=cpu KIMODO_THREADS=4; ";
        if (env) command += "export KIMODO_PROGRESS=" + quote(*env) + "; ";
        command += "cd " + quote(root) + " && KIMODO_SERVER_ALLOWED_ROOT=\"\" " +
                   quote(cli) + " --server " + quote(model) + " - < " + quote(request_file) +
                   " > " + quote(out_file) + " 2> " + quote(err_file);
        const int status = std::system(command.c_str());
        return std::make_tuple(status, read_optional(out_file), read_optional(err_file));
    };
    const auto [status_off, stdout_off, stderr_off] = run_server(std::nullopt);
    assert(status_off == 0);
    assert(contains(stdout_off, "ERR\t"));
    assert(contains(stdout_off, "without a native text bundle"));
    assert(stderr_off.find('\r') == std::string::npos);
    assert(!contains(stderr_off, "progress denoise"));
    // Explicit KIMODO_PROGRESS=on does not alter the protocol or emit progress
    // before sampling can start (this generation fails on the missing text bundle).
    const auto [status_on, stdout_on, stderr_on] = run_server(std::string("on"));
    assert(status_on == 0);
    assert(stdout_on == stdout_off);
    assert(stderr_on == stderr_off);
}

} // namespace

int main(int argc, char **argv) try {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s KMD_GENERATE_BINARY\n", argv[0]);
        return 2;
    }
    const path cli = weakly_canonical(path(argv[1]));
    const auto scratch = unique_directory("kimodo-progress-cli");
    const auto stats = kimodo_test::default_synthetic_stats();
    auto metadata = kimodo_test::metadata_defaults();
    metadata.write_tensor = [](std::ofstream &out, const std::string &name,
                               std::uint64_t offset, std::uint64_t elements) {
        write_synthetic_weights(out, name, offset, elements);
    };
    const auto model_name = "kimodo-progress-cli-" + unique_suffix() + ".gguf";
    const path synthetic_model = kimodo_test::write_synthetic_motion_gguf(
        model_name.c_str(), metadata, &stats);
    const auto embedding = scratch / "embedding.f32";
    {
        std::vector<float> values(4096);
        for (std::size_t index = 0; index < values.size(); ++index)
            values[index] = 0.001f * static_cast<float>(index % 97) - 0.05f;
        std::ofstream output(embedding, std::ios::binary | std::ios::trunc);
        assert(output);
        output.write(reinterpret_cast<const char *>(values.data()),
                     static_cast<std::streamsize>(values.size() * sizeof(float)));
        assert(output);
    }

    unsigned counter = 0;
    test_auto_off_flags_and_env_precedence(cli, scratch, synthetic_model, embedding, counter);
    test_steps_one_and_condition_outputs(cli, scratch, synthetic_model, embedding, counter);
    test_multi_sample_batch(cli, scratch, synthetic_model, embedding, counter);
    test_multi_prompt_sequence(cli, scratch, synthetic_model, embedding, counter);
#if !defined(_WIN32)
    test_library_opt_in_and_bit_exact(synthetic_model);
#endif
    test_server_quiet_by_default(cli, scratch, synthetic_model, counter);

    remove(synthetic_model);
    remove_all(scratch);
    std::printf("progress CLI tests passed\n");
    return 0;
} catch (const std::exception &error) {
    std::fprintf(stderr, "progress CLI test failed: %s\n", error.what());
    return 1;
}
