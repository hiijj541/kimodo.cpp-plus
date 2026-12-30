// CLI parsing / early validation tests for the opt-in diffusion perturbation
// and snapshot flags.  All cases use bogus model paths so every assertion also
// proves the error is produced before any model/weight load.

#include "perturbation.hpp"

#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using std::filesystem::path;

struct command_result {
    int status = 0;
    std::string output;
    std::string error;
};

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

command_result run_command(const std::string &command, const path &scratch, unsigned &counter) {
    const auto out_file = scratch / ("capture-out-" + std::to_string(counter) + ".txt");
    const auto err_file = scratch / ("capture-err-" + std::to_string(counter) + ".txt");
    ++counter;
    const std::string full = command + " > " + quote(out_file) + " 2> " + quote(err_file);
    const int status = std::system(full.c_str());
    return {status, read_optional(out_file), read_optional(err_file)};
}

command_result run_cli(const path &cli, const std::vector<std::string> &arguments,
                       const path &scratch, unsigned &counter) {
    std::string command = quote(cli);
    for (const auto &argument : arguments) {
        command += ' ';
        command += quote(argument);
    }
    return run_command(command, scratch, counter);
}

bool contains(const std::string &text, const char *needle) {
    return text.find(needle) != std::string::npos;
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
    const auto base = std::filesystem::temp_directory_path();
    for (unsigned attempt = 0; attempt < 64; ++attempt) {
        const auto candidate =
            base / (std::string(prefix) + "-" + unique_suffix() + "-" + std::to_string(attempt));
        std::error_code error;
        if (std::filesystem::create_directories(candidate, error) && !error) return candidate;
    }
    throw std::runtime_error("cannot create unique test directory");
}

} // namespace

int main(int argc, char **argv) try {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s KMD_GENERATE_BINARY\n", argv[0]);
        return 2;
    }
    const path cli = std::filesystem::weakly_canonical(path(argv[1]));
    const path scratch = unique_directory("kimodo-perturbation-cli");
    const std::string bogus_model = "/nonexistent/kimodo-perturbation-cli-model.gguf";
    unsigned counter = 0;

    // --help advertises the full option surface.
    {
        const auto result = run_cli(cli, {bogus_model, "-", "--help"}, scratch, counter);
        assert(result.status == 0);
        assert(contains(result.error, "--perturbation-plan"));
        assert(contains(result.error, "--snapshot-steps"));
        assert(contains(result.error, "--snapshot-stage"));
        assert(contains(result.error, "--snapshot-out"));
        assert(contains(result.error, "state_after"));
    }

    const path malformed = scratch / "malformed.json";
    write_text(malformed, "{\"version\":1,");
    const path bad_kind = scratch / "bad-kind.json";
    write_text(bad_kind,
               R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"bogus","bias":1}]})");
    const path bad_target = scratch / "bad-target.json";
    write_text(bad_target,
               R"({"version":1,"perturbations":[{"step":0,"target":"bogus","kind":"bias","bias":1}]})");
    const path bad_step = scratch / "bad-step.json";
    write_text(bad_step,
               R"({"version":1,"perturbations":[{"step":5,"target":"state","kind":"bias","bias":1}]})");
    const path bad_number = scratch / "bad-number.json";
    write_text(bad_number,
               R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"bias","bias":1e39}]})");
    const path missing_noise = scratch / "missing-noise.json";
    write_text(missing_noise,
               R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"noise_file","file":"/no/such/noise.f32"}]})");
    const path snapshots = scratch / "snapshots.json";
    write_text(snapshots,
               R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"bias","bias":0.5}],"snapshots":{"steps":[0],"dir":"snap-out"}})");
    const path valid = scratch / "valid.json";
    write_text(valid,
               R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"bias","bias":0.5}]})");
    const path empty_plan = scratch / "empty.json";
    write_text(empty_plan, R"({"version":1})");

    // Plan-embedded snapshot directory conflicts / early target validation.
    const path plan_overlap_dir = scratch / "plan-overlap";
    const path plan_overlap = scratch / "plan-overlap.json";
    write_text(plan_overlap,
               "{\"version\":1,\"snapshots\":{\"steps\":[0],\"dir\":\"" +
                   plan_overlap_dir.string() + "\"}}");
    const path plan_blocker = scratch / "plan-blocker";
    write_text(plan_blocker, "x");
    const path plan_blocker_json = scratch / "plan-blocker.json";
    write_text(plan_blocker_json,
               "{\"version\":1,\"snapshots\":{\"steps\":[0],\"dir\":\"" +
                   plan_blocker.string() + "\"}}");
    const path target_dir_snaps = scratch / "target-dir-snaps";
    std::filesystem::create_directories(target_dir_snaps /
                                        "state_after_step_0.f32");
    const path target_dir_plan = scratch / "target-dir.json";
    write_text(target_dir_plan,
               "{\"version\":1,\"snapshots\":{\"steps\":[0],\"dir\":\"" +
                   target_dir_snaps.string() + "\"}}");
    const path input_collision_dir = scratch / "input-collision";
    std::filesystem::create_directories(input_collision_dir);
    const path input_collision_file =
        input_collision_dir / "state_after_step_0.f32";
    write_text(input_collision_file, "not-an-embedding");
    const path input_collision_plan = scratch / "input-collision.json";
    write_text(input_collision_plan,
               "{\"version\":1,\"snapshots\":{\"steps\":[0],\"dir\":\"" +
                   input_collision_dir.string() + "\"}}");
    const path temp_collision_dir = scratch / "temp-collision";
    std::filesystem::create_directories(temp_collision_dir);
    const path temp_collision_file =
        temp_collision_dir / "state_after_step_0.f32.tmp";
    write_text(temp_collision_file, "not-an-embedding");
    const path temp_collision_plan = scratch / "temp-collision.json";
    write_text(temp_collision_plan,
               "{\"version\":1,\"snapshots\":{\"steps\":[0],\"dir\":\"" +
                   temp_collision_dir.string() + "\"}}");
    const path noise_collision_dir = scratch / "noise-collision";
    std::filesystem::create_directories(noise_collision_dir);
    const path noise_collision_file =
        noise_collision_dir / "state_after_step_0.f32";
    {
        const float value = 0.25f;
        write_text(noise_collision_file,
                   std::string(reinterpret_cast<const char *>(&value), sizeof(value)));
    }
    const path noise_collision_plan = scratch / "noise-collision.json";
    write_text(noise_collision_plan,
               "{\"version\":1,\"perturbations\":[{\"step\":0,\"target\":\"state\","
               "\"kind\":\"noise_file\",\"file\":\"" +
                   noise_collision_file.string() +
                   "\"}],\"snapshots\":{\"steps\":[0],\"dir\":\"" +
                   noise_collision_dir.string() + "\"}}");
    const path multi_target_dir = scratch / "multi-target-dir";
    std::filesystem::create_directories(
        multi_target_dir / "state_after_sample0_segment0_step_0.f32");
    const path multi_target_plan = scratch / "multi-target.json";
    write_text(multi_target_plan,
               "{\"version\":1,\"snapshots\":{\"steps\":[0],\"dir\":\"" +
                   multi_target_dir.string() + "\"}}");
    const path huge_plan = scratch / "huge-plan.json";
    {
        std::ofstream create(huge_plan, std::ios::binary);
        create.close();
    }
    std::filesystem::resize_file(
        huge_plan, kimodo::detail::maximum_perturbation_plan_bytes + 1);

    struct failing_case {
        std::vector<std::string> extra;
        const char *expected;
    };
    const std::vector<failing_case> cases = {
        {{"--text", "x", "--frames", "2", "--perturbation-plan",
          (scratch / "missing-plan.json").string()},
         "cannot read"},
        {{"--text", "x", "--frames", "2", "--perturbation-plan", malformed.string()},
         "malformed"},
        {{"--text", "x", "--frames", "2", "--perturbation-plan", bad_kind.string()},
         "unknown"},
        {{"--text", "x", "--frames", "2", "--perturbation-plan", bad_target.string()},
         "unknown"},
        {{"--text", "x", "--frames", "2", "--steps", "4", "--perturbation-plan",
          bad_step.string()},
         "out of range"},
        {{"--text", "x", "--frames", "2", "--perturbation-plan", bad_number.string()},
         "finite F32"},
        {{"--text", "x", "--frames", "2", "--perturbation-plan", missing_noise.string()},
         "noise"},
        {{"--text", "x", "--frames", "2", "--perturbation-plan", snapshots.string(),
          "--snapshot-steps", "0", "--snapshot-out", (scratch / "snaps").string()},
         "conflict"},
        {{"--text", "x", "--frames", "2", "--perturbation-plan", snapshots.string(),
          "--snapshot-stage", "clean"},
         "--snapshot-stage requires"},
        {{"--text", "x", "--frames", "2", "--snapshot-steps", "0"},
         "--snapshot-steps and --snapshot-out"},
        {{"--text", "x", "--frames", "2", "--snapshot-out", "out"},
         "--snapshot-steps and --snapshot-out"},
        {{"--text", "x", "--frames", "2", "--snapshot-stage", "state"},
         "--snapshot-stage requires"},
        {{"--text", "x", "--frames", "2", "--steps", "3", "--snapshot-steps", "3",
          "--snapshot-out", "out"},
         "out of range"},
        {{"--text", "x", "--frames", "2", "--snapshot-steps", "0",
          "--snapshot-stage", "bogus", "--snapshot-out", "out"},
         "invalid snapshot-stage"},
        {{"--text", "x", "--frames", "2", "--snapshot-steps", "0,0",
          "--snapshot-out", "out"},
         "duplicate snapshot step"},
        {{"--condition-out", (scratch / "condition").string(), "--frames", "2",
          "--constraints", (scratch / "dummy-constraints.json").string(),
          "--perturbation-plan", empty_plan.string()},
         "require generation"},
        {{"--text", "x", "--frames", "2", "--features-out",
          (scratch / "same-out").string(), "--snapshot-out",
          (scratch / "same-out").string(), "--snapshot-steps", "0"},
         "must not overlap"},
        {{"--text", "x", "--frames", "2", "--perturbation-plan",
          plan_overlap.string(), "--features-out", plan_overlap_dir.string()},
         "must not overlap"},
        {{"--text", "x", "--frames", "2", "--perturbation-plan",
          plan_blocker_json.string()},
         "exists and is not a directory"},
        {{"--text", "x", "--frames", "2", "--perturbation-plan",
          target_dir_plan.string()},
         "existing directory"},
        {{"--frames", "2", "--perturbation-plan",
          input_collision_plan.string(), "--embedding",
          input_collision_file.string()},
         "would overwrite input"},
        {{"--frames", "2", "--perturbation-plan",
          temp_collision_plan.string(), "--embedding",
          temp_collision_file.string()},
         "temporary file"},
        {{"--text", "x", "--frames", "2", "--perturbation-plan",
          noise_collision_plan.string()},
         "would overwrite input"},
        {{"--text", "x", "--frames", "2", "--snapshot-steps", "0",
          "--snapshot-out", (scratch / "stats-cli-snaps").string(),
          "--stats-out", (scratch / "stats-cli-snaps" / "stats.json").string()},
         "must not be inside snapshot output"},
        {{"--text", "x", "--frames", "2", "--perturbation-plan",
          plan_overlap.string(), "--stats-out",
          (plan_overlap_dir / "stats.json").string()},
         "must not be inside snapshot output"},
        {{"--multi-prompt", "--embedding",
          (scratch / "missing-embedding.f32").string(), "--num-frames", "2,2",
          "--num-transition-frames", "1", "--perturbation-plan",
          multi_target_plan.string()},
         "existing directory"},
        {{"--text", "x", "--frames", "2", "--perturbation-plan",
          huge_plan.string()},
         "limit"},
    };
    for (const auto &test : cases) {
        std::vector<std::string> arguments{bogus_model, "-"};
        arguments.insert(arguments.end(), test.extra.begin(), test.extra.end());
        const auto result = run_cli(cli, arguments, scratch, counter);
        if (result.status == 0 || !contains(result.error, test.expected)) {
            std::fprintf(stderr, "case expected '%s' failed (status %d): %s\n",
                         test.expected, result.status, result.error.c_str());
        }
        assert(result.status != 0);
        assert(contains(result.error, test.expected));
        // Validation must happen before any attempt to open the motion model.
        assert(!contains(result.error, "GGUF"));
        assert(!contains(result.error, bogus_model.c_str()));
    }

    // Valid plans/snapshot flags pass CLI validation and then fail only at
    // model load (bogus model path).
    {
        const auto result = run_cli(
            cli,
            {bogus_model, "-", "--text", "x", "--frames", "2", "--steps", "4",
             "--perturbation-plan", valid.string(), "--snapshot-steps", "0,3",
             "--snapshot-stage", "state_after", "--snapshot-out",
             (scratch / "snap-valid").string()},
            scratch, counter);
        assert(result.status != 0);
        assert(contains(result.error, "GGUF"));
        assert(!contains(result.error, "perturbation"));
        assert(!contains(result.error, "snapshot"));
    }
    {
        const auto result = run_cli(
            cli,
            {bogus_model, "-", "--text", "x", "--frames", "2", "--steps", "4",
             "--perturbation-plan", snapshots.string()},
            scratch, counter);
        assert(result.status != 0);
        assert(contains(result.error, "GGUF"));
    }

    std::error_code error;
    std::filesystem::remove_all(scratch, error);
    std::printf("perturbation CLI tests passed\n");
    return 0;
} catch (const std::exception &failure) {
    std::fprintf(stderr, "perturbation CLI test failed: %s\n", failure.what());
    return 1;
}
