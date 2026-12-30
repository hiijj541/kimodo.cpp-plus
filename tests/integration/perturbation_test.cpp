// Model-free unit tests for the opt-in diffusion perturbation / snapshot plan.
//
// Covers the JSON schema validation (malformed documents, unknown kinds or
// targets, out-of-range steps, non-finite parameters/noise, bad snapshot
// configuration), exact arithmetic for every perturbation kind and broadcast
// rule, deterministic Gaussian noise, finite-result checks, and atomic raw-F32
// snapshot export.

#include "perturbation.hpp"

#include <kimodo/kimodo.hpp>

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace kimodo::detail;
using std::filesystem::path;

struct scratch_directory {
    path directory;

    explicit scratch_directory(const char *label) {
        std::random_device device;
        const auto stamp = static_cast<unsigned long long>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        const auto bits = (static_cast<unsigned long long>(device()) << 32) ^
                          static_cast<unsigned long long>(device());
        directory = std::filesystem::temp_directory_path() /
                    (std::string(label) + "-" + std::to_string(stamp) + "-" +
                     std::to_string(bits));
        std::error_code error;
        std::filesystem::create_directories(directory, error);
        if (error) throw std::runtime_error("cannot create scratch directory");
    }
    ~scratch_directory() {
        std::error_code error;
        std::filesystem::remove_all(directory, error);
    }
    scratch_directory(const scratch_directory &) = delete;
    scratch_directory &operator=(const scratch_directory &) = delete;
};

void write_bytes(const path &file, const void *data, std::size_t size) {
    std::ofstream output(file, std::ios::binary | std::ios::trunc);
    assert(output);
    if (size != 0)
        output.write(reinterpret_cast<const char *>(data),
                     static_cast<std::streamsize>(size));
    assert(output);
}

void write_f32(const path &file, const std::vector<float> &values) {
    write_bytes(file, values.data(), values.size() * sizeof(float));
}

std::vector<float> read_f32(const path &file) {
    std::ifstream input(file, std::ios::binary | std::ios::ate);
    if (!input) return {};
    const auto bytes = input.tellg();
    if (bytes <= 0 || bytes % static_cast<std::streamoff>(sizeof(float)) != 0) return {};
    std::vector<float> values(static_cast<std::size_t>(bytes) / sizeof(float));
    input.seekg(0);
    input.read(reinterpret_cast<char *>(values.data()),
               static_cast<std::streamsize>(bytes));
    return values;
}

bool parse_fails(std::string_view json, unsigned steps = 4) {
    return !parse_diffusion_perturbation_plan(json, steps);
}

std::string parse_error(std::string_view json, unsigned steps = 4) {
    auto parsed = parse_diffusion_perturbation_plan(json, steps);
    assert(!parsed);
    return parsed.error();
}

bool bits_equal(const std::vector<float> &actual, const std::vector<float> &expected) {
    if (actual.size() != expected.size()) return false;
    for (std::size_t index = 0; index < actual.size(); ++index)
        if (std::memcmp(&actual[index], &expected[index], sizeof(float)) != 0)
            return false;
    return true;
}

void test_parse_validation() {
    {
        auto parsed = parse_diffusion_perturbation_plan(
            R"({"version":1,"perturbations":[]})", 4);
        assert(parsed && parsed->empty());
    }
    {
        auto parsed = parse_diffusion_perturbation_plan(
            R"({"version":1,"perturbations":[
                 {"step":3,"target":"state","kind":"bias","bias":0.25},
                 {"step":0,"target":"clean","kind":"scale","scale":[1.0,2.0]},
                 {"step":2,"target":"state_after","kind":"affine","scale":0.5,"bias":-1},
                 {"step":1,"target":"state","kind":"gaussian","seed":42,"scale":0.1,"bias":0.2}
               ]})",
            4);
        assert(parsed);
        assert(parsed->operations.size() == 4);
        assert(parsed->operations[0].step == 3 &&
               parsed->operations[0].target == perturbation_target::state &&
               parsed->operations[0].kind == perturbation_kind::bias);
        assert(parsed->operations[1].scale.size() == 2);
        assert(parsed->operations[2].kind == perturbation_kind::affine);
        assert(parsed->operations[3].has_seed && parsed->operations[3].seed == 42);
    }
    // Malformed / wrong top-level shape.
    assert(parse_fails("{"));
    assert(parse_fails("[]"));
    assert(parse_fails("null"));
    assert(parse_fails(R"({"perturbations":[]})"));
    assert(parse_fails(R"({"version":2,"perturbations":[]})"));
    assert(parse_fails(R"({"version":0,"perturbations":[]})"));
    assert(parse_fails(R"({"version":1.0,"perturbations":[]})"));
    assert(parse_fails(R"({"version":true,"perturbations":[]})"));
    assert(parse_fails(R"({"version":1,"unknown":1})"));
    assert(parse_fails(R"({"version":1,"perturbations":{}})"));
    assert(parse_fails(R"({"version":1,"perturbations":[1]})"));
    // Step validation.
    assert(parse_fails(R"({"version":1,"perturbations":[{"target":"state","kind":"bias","bias":1}]})"));
    assert(parse_fails(R"({"version":1,"perturbations":[{"step":-1,"target":"state","kind":"bias","bias":1}]})"));
    assert(parse_fails(R"({"version":1,"perturbations":[{"step":1.5,"target":"state","kind":"bias","bias":1}]})"));
    assert(parse_fails(R"({"version":1,"perturbations":[{"step":4,"target":"state","kind":"bias","bias":1}]})"));
    assert(parse_fails(R"({"version":1,"perturbations":[{"step":0,"kind":"bias","bias":1}]})"));
    // Target / kind validation.
    assert(parse_fails(R"({"version":1,"perturbations":[{"step":0,"target":"bogus","kind":"bias","bias":1}]})"));
    assert(parse_fails(R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"bogus"}]})"));
    assert(parse_fails(R"({"version":1,"perturbations":[{"step":0,"target":"state"}]})"));
    // Unknown / misplaced fields.
    assert(parse_fails(R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"bias","bias":1,"extra":2}]})"));
    assert(parse_fails(R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"bias","scale":1}]})"));
    assert(parse_fails(R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"scale","bias":1}]})"));
    assert(parse_fails(R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"affine"}]})"));
    assert(parse_fails(R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"gaussian"}]})"));
    assert(parse_fails(R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"gaussian","seed":-1}]})"));
    assert(parse_fails(R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"gaussian","seed":1.5}]})"));
    assert(parse_fails(R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"gaussian","seed":1,"file":"x.f32"}]})"));
    // Non-finite / invalid parameter values.
    assert(parse_fails(R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"bias","bias":1e39}]})"));
    assert(parse_fails(R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"bias","bias":[]}]})"));
    assert(parse_fails(R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"bias","bias":["x"]}]})"));
    assert(parse_fails(R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"bias","bias":true}]})"));
    // noise_file validation.
    assert(parse_fails(R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"noise_file"}]})"));
    assert(parse_fails(R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"noise_file","file":""}]})"));
    assert(parse_fails(R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"noise_file","file":"/no/such/noise.f32"}]})"));
    const scratch_directory scratch("kimodo-perturbation-parse");
    const path bad_size = scratch.directory / "bad-size.f32";
    write_bytes(bad_size, "abc", 3);
    assert(parse_fails("{\"version\":1,\"perturbations\":[{\"step\":0,\"target\":\"state\","
                       "\"kind\":\"noise_file\",\"file\":\"" + bad_size.string() + "\"}]}"));
    const path empty = scratch.directory / "empty.f32";
    write_f32(empty, {});
    assert(parse_fails("{\"version\":1,\"perturbations\":[{\"step\":0,\"target\":\"state\","
                       "\"kind\":\"noise_file\",\"file\":\"" + empty.string() + "\"}]}"));
    const path nan_file = scratch.directory / "nan.f32";
    const float nan_value = std::numeric_limits<float>::quiet_NaN();
    write_bytes(nan_file, &nan_value, sizeof(float));
    const std::string nan_error = parse_error(
        "{\"version\":1,\"perturbations\":[{\"step\":0,\"target\":\"state\","
        "\"kind\":\"noise_file\",\"file\":\"" + nan_file.string() + "\"}]}");
    assert(nan_error.find("non-finite") != std::string::npos);
    // Snapshots validation.
    assert(parse_fails(R"({"version":1,"snapshots":{}})"));
    assert(parse_fails(R"({"version":1,"snapshots":{"steps":[],"dir":"out"}})"));
    assert(parse_fails(R"({"version":1,"snapshots":{"steps":[0],"dir":""}})"));
    assert(parse_fails(R"({"version":1,"snapshots":{"steps":[4],"dir":"out"}})"));
    assert(parse_fails(R"({"version":1,"snapshots":{"steps":[0,0],"dir":"out"}})"));
    assert(parse_fails(R"({"version":1,"snapshots":{"steps":[0],"dir":"out","stage":"bogus"}})"));
    assert(parse_fails(R"({"version":1,"snapshots":{"steps":[0],"dir":"out","stage":[]}})"));
    assert(parse_fails(R"({"version":1,"snapshots":{"steps":[0],"dir":"out","prefix":"../x"}})"));
    assert(parse_fails(R"({"version":1,"snapshots":{"steps":[0],"dir":"out","extra":1}})"));
    {
        auto parsed = parse_diffusion_perturbation_plan(
            R"({"version":1,"snapshots":{"steps":[0,3],"dir":"out","stage":["state","clean","state_after"],"prefix":"run"}})",
            4);
        assert(parsed && parsed->snapshots.enabled);
        assert(parsed->snapshots.steps.size() == 2);
        assert(parsed->snapshots.stage_state && parsed->snapshots.stage_clean &&
               parsed->snapshots.stage_state_after);
        assert(parsed->snapshots.prefix == "run");
    }
    {
        auto parsed = parse_diffusion_perturbation_plan(
            R"({"version":1,"snapshots":{"steps":[1],"dir":"out"}})", 4);
        assert(parsed && parsed->snapshots.stage_state_after &&
               !parsed->snapshots.stage_state && !parsed->snapshots.stage_clean);
    }
    // build_diffusion_perturbation_plan convenience snapshot options.
    {
        auto built = build_diffusion_perturbation_plan(
            R"({"version":1,"perturbations":[]})", 4, {0, 2}, "clean", "out");
        assert(built && built->snapshots.enabled && built->snapshots.stage_clean);
        assert(built->snapshots.steps.size() == 2);
    }
    {
        auto built = build_diffusion_perturbation_plan("", 4, {1}, "", "out");
        assert(built && built->snapshots.enabled && built->snapshots.stage_state_after);
    }
    assert(!build_diffusion_perturbation_plan("", 4, {1}, "", ""));
    assert(!build_diffusion_perturbation_plan("", 4, {}, "state", "out"));
    assert(!build_diffusion_perturbation_plan("", 4, {1}, "bogus", "out"));
    assert(!build_diffusion_perturbation_plan("", 4, {4}, "", "out"));
    assert(!build_diffusion_perturbation_plan("", 4, {1, 1}, "", "out"));
    assert(!build_diffusion_perturbation_plan(
        R"({"version":1,"snapshots":{"steps":[0],"dir":"plan-out"}})", 4, {1}, "", "out"));
    // Public model-free validator.
    {
        auto summary = kimodo::validate_diffusion_perturbation_plan(
            R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"bias","bias":1}],
                "snapshots":{"steps":[0,1],"dir":"out"}})",
            4);
        assert(summary);
        assert(summary->has_perturbations && summary->perturbation_count == 1);
        assert(summary->has_snapshots && summary->snapshot_count == 2);
        assert(summary->snapshot_dir == "out");
        assert(summary->snapshot_prefix.empty());
        assert(summary->snapshot_steps.size() == 2 && summary->snapshot_steps[0] == 0 &&
               summary->snapshot_steps[1] == 1);
        assert(summary->snapshot_stages.size() == 1 &&
               summary->snapshot_stages[0] == "state_after");
        assert(!kimodo::validate_diffusion_perturbation_plan("{", 4));
        assert(!kimodo::validate_diffusion_perturbation_plan(R"({"version":1})", 0));
        assert(!kimodo::validate_diffusion_perturbation_plan("", 4));
    }
    {
        // The feature is disabled by default on the public C++ options.
        const kimodo::feature_options defaults;
        assert(defaults.perturbation_plan_json.empty());
        assert(defaults.snapshot_steps.empty());
        assert(defaults.snapshot_stage.empty());
        assert(defaults.snapshot_dir.empty());
    }
    // Additional parser / validation edge cases.
    assert(parse_fails(R"({"version":1})", 0));
    assert(parse_fails(R"({"version":1})", 1001));
    assert(parse_fails(R"({"version":1,})"));
    assert(parse_fails(R"({"version":1} trailing"));
    assert(parse_fails(R"({"version":"1"})"));
    {
        const std::string deep = std::string(300, '[') + std::string(300, ']');
        const std::string error = parse_error(deep);
        assert(error.find("nested too deeply") != std::string::npos);
    }
    assert(parse_fails(R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"bias","bias":[1,1e39]}]})"));
    assert(parse_fails(R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"scale","scale":[1,-1e39]}]})"));
    assert(parse_fails(R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"affine","scale":1e39,"bias":0}]})"));
    assert(parse_fails(R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"gaussian","seed":1,"scale":1e39}]})"));
    assert(parse_fails(R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"gaussian","seed":1,"bias":[1,1e39]}]})"));
    assert(parse_fails(R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"gaussian","seed":18446744073709551616}]})"));
    assert(parse_fails(R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"noise_file","file":"x","seed":1}]})"));
    assert(parse_fails(R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"scale","scale":1,"extra":2}]})"));
    assert(parse_fails(R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"affine","scale":1,"file":"x"}]})"));
    assert(parse_fails(R"({"version":1,"snapshots":{"steps":"0","dir":"out"}})"));
    assert(parse_fails(R"({"version":1,"snapshots":{"steps":[0],"dir":"out","stage":["state","state"]}})"));
    assert(parse_fails(R"({"version":1,"snapshots":{"steps":[0],"dir":"out","stage":[1]}})"));
    assert(parse_fails(R"({"version":1,"snapshots":{"steps":[0],"dir":"out","prefix":"."}})"));
    assert(parse_fails(R"({"version":1,"snapshots":{"steps":[0],"dir":"out","prefix":".."}})"));
    {
        auto parsed = parse_diffusion_perturbation_plan(
            R"({"version":1,"snapshots":{"steps":[0],"dir":"out","prefix":"run-1.x"}})", 4);
        assert(parsed && parsed->snapshots.prefix == "run-1.x");
    }
    {
        auto parsed = parse_diffusion_perturbation_plan(
            R"({"version":1,"snapshots":{"steps":[0],"dir":"out","prefix":""}})", 4);
        assert(parsed && parsed->snapshots.prefix.empty());
    }
    // Duplicate object fields are rejected at every nesting level, while the
    // same field names in sibling objects remain valid.
    assert(parse_fails(R"({"version":1,"version":1})"));
    assert(parse_fails(R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"bias","bias":1,"bias":2}]})"));
    assert(parse_fails(R"({"version":1,"snapshots":{"steps":[0],"steps":[1],"dir":"out"}})"));
    assert(parse_fails(R"({"version":1,"snapshots":{"steps":[0],"dir":"out","dir":"other"}})"));
    {
        auto siblings = parse_diffusion_perturbation_plan(
            R"({"version":1,"perturbations":[
                 {"step":0,"target":"state","kind":"bias","bias":1},
                 {"step":1,"target":"state","kind":"bias","bias":2}
               ]})",
            4);
        assert(siblings && siblings->operations.size() == 2);
    }
    {
        const std::string oversized(kimodo::detail::maximum_perturbation_plan_bytes + 1, ' ');
        const std::string error = parse_error(oversized, 4);
        assert(error.find("limit") != std::string::npos);
    }
    assert(!build_diffusion_perturbation_plan("", 4, {}, "", "out"));
    assert(!build_diffusion_perturbation_plan("", 4, {1}, "state", ""));
    {
        const scratch_directory scratch("kimodo-perturbation-validate-files");
        const path inf_file = scratch.directory / "inf.f32";
        const float infinity = std::numeric_limits<float>::infinity();
        write_bytes(inf_file, &infinity, sizeof(float));
        const std::string inf_error = parse_error(
            "{\"version\":1,\"perturbations\":[{\"step\":0,\"target\":\"state\","
            "\"kind\":\"noise_file\",\"file\":\"" + inf_file.string() + "\"}]}");
        assert(inf_error.find("non-finite") != std::string::npos);
        const path directory_path = scratch.directory / "noise-dir";
        std::filesystem::create_directories(directory_path);
        assert(parse_fails(
            "{\"version\":1,\"perturbations\":[{\"step\":0,\"target\":\"state\","
            "\"kind\":\"noise_file\",\"file\":\"" + directory_path.string() + "\"}]}"));
        // A readable file with a non-broadcast length parses but fails at bind.
        const path short_noise = scratch.directory / "noise-two.f32";
        write_f32(short_noise, {0.5f, -0.5f});
        const std::string short_json =
            "{\"version\":1,\"perturbations\":[{\"step\":0,\"target\":\"state\","
            "\"kind\":\"noise_file\",\"file\":\"" + short_noise.string() + "\"}]}";
        auto short_plan = parse_diffusion_perturbation_plan(short_json, 4);
        assert(short_plan);
        assert(!bind_diffusion_perturbation_plan(*short_plan, 4, 2, 3, 4));
        auto short_summary = kimodo::validate_diffusion_perturbation_plan(short_json, 4);
        assert(short_summary && short_summary->noise_files.size() == 1 &&
               short_summary->noise_files[0] == short_noise.string());
        // Per-file and aggregate noise payload caps are enforced from file
        // sizes before any payload is read (sparse files keep the test cheap).
        const path huge_noise = scratch.directory / "huge-sparse.f32";
        {
            std::ofstream create(huge_noise, std::ios::binary);
            create.close();
        }
        std::filesystem::resize_file(
            huge_noise, kimodo::detail::maximum_noise_file_bytes + 4);
        const std::string huge_error = parse_error(
            "{\"version\":1,\"perturbations\":[{\"step\":0,\"target\":\"state\","
            "\"kind\":\"noise_file\",\"file\":\"" + huge_noise.string() + "\"}]}",
            4);
        assert(huge_error.find("per-file limit") != std::string::npos);
        const path agg_a = scratch.directory / "aggregate-a.f32";
        const path agg_b = scratch.directory / "aggregate-b.f32";
        const path agg_c = scratch.directory / "aggregate-c.f32";
        for (const path &file : {agg_a, agg_b, agg_c}) {
            std::ofstream create(file, std::ios::binary);
            create.close();
            std::filesystem::resize_file(file, 48u * 1024u * 1024u);
        }
        const std::string aggregate_json =
            "{\"version\":1,\"perturbations\":["
            "{\"step\":0,\"target\":\"state\",\"kind\":\"noise_file\",\"file\":\"" +
            agg_a.string() + "\"},"
            "{\"step\":1,\"target\":\"state\",\"kind\":\"noise_file\",\"file\":\"" +
            agg_b.string() + "\"},"
            "{\"step\":2,\"target\":\"state\",\"kind\":\"noise_file\",\"file\":\"" +
            agg_c.string() + "\"}]}";
        const std::string aggregate_error = parse_error(aggregate_json, 4);
        assert(aggregate_error.find("total plan noise") != std::string::npos);
        // Invalid broadcast lengths for scale / affine parameters.
        auto bad_affine = parse_diffusion_perturbation_plan(
            R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"affine","scale":[1,2]}]})",
            4);
        assert(bad_affine);
        assert(!bind_diffusion_perturbation_plan(*bad_affine, 4, 2, 3, 4));
        auto bad_scale = parse_diffusion_perturbation_plan(
            R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"scale","scale":[1,2]}]})",
            4);
        assert(bad_scale);
        assert(!bind_diffusion_perturbation_plan(*bad_scale, 4, 2, 3, 4));
        // Unsafe snapshot labels are rejected at bind time.
        auto label_plan = parse_diffusion_perturbation_plan(
            "{\"version\":1,\"snapshots\":{\"steps\":[0],\"dir\":\"" +
                (scratch.directory / "snaps").string() + "\"}}",
            4);
        assert(label_plan);
        assert(bind_diffusion_perturbation_plan(*label_plan, 4, 2, 3, 4, "ok_label"));
        assert(!bind_diffusion_perturbation_plan(*label_plan, 4, 2, 3, 4, "../bad"));
        assert(!bind_diffusion_perturbation_plan(*label_plan, 4, 2, 3, 4, "bad/label"));
    }
}

std::vector<float> base_values(std::size_t count) {
    std::vector<float> values(count);
    for (std::size_t index = 0; index < count; ++index)
        values[index] = static_cast<float>(static_cast<int>(index % 17) - 8) * 0.25f;
    return values;
}

void test_apply_math() {
    const std::size_t batch = 2, frames = 3, dim = 4;
    const std::size_t total = batch * frames * dim;
    const scratch_directory scratch("kimodo-perturbation-apply");

    // bias scalar and broadcast vector/full-tensor forms.
    {
        auto plan = parse_diffusion_perturbation_plan(
            R"({"version":1,"perturbations":[
                 {"step":0,"target":"state","kind":"bias","bias":1.5},
                 {"step":0,"target":"clean","kind":"bias","bias":9.0}
               ]})",
            4);
        assert(plan);
        auto binding = bind_diffusion_perturbation_plan(*plan, 4, batch, frames, dim);
        assert(binding);
        auto values = base_values(total);
        auto expected = values;
        for (float &value : expected) value = value + 1.5f;
        auto applied = apply_diffusion_perturbations(*binding, 0, perturbation_target::state,
                                                     values.data(), values.size());
        assert(applied);
        assert(bits_equal(values, expected));
        // clean entry was not applied to state; step 1 is a no-op.
        auto applied_clean = apply_diffusion_perturbations(
            *binding, 0, perturbation_target::clean, values.data(), values.size());
        assert(applied_clean);
        for (std::size_t index = 0; index < values.size(); ++index)
            assert(values[index] == expected[index] + 9.0f);
        auto step1 = values;
        assert(apply_diffusion_perturbations(*binding, 1, perturbation_target::state,
                                             step1.data(), step1.size()));
        assert(bits_equal(step1, values));
        // Invalid step is a structured error.
        assert(!apply_diffusion_perturbations(*binding, 4, perturbation_target::state,
                                              step1.data(), step1.size()));
    }
    {
        auto plan = parse_diffusion_perturbation_plan(
            R"({"version":1,"perturbations":[
                 {"step":2,"target":"state_after","kind":"bias","bias":[1.0,-2.0,0.5,3.0]},
                 {"step":2,"target":"state_after","kind":"scale","scale":2.0}
               ]})",
            4);
        assert(plan);
        auto binding = bind_diffusion_perturbation_plan(*plan, 4, batch, frames, dim);
        assert(binding);
        auto values = base_values(total);
        auto expected = values;
        for (std::size_t index = 0; index < total; ++index) {
            const float added = expected[index] + static_cast<float>(
                (static_cast<int>(index % dim) == 0) ? 1.0 :
                (static_cast<int>(index % dim) == 1) ? -2.0 :
                (static_cast<int>(index % dim) == 2) ? 0.5 : 3.0);
            expected[index] = 2.0f * added;
        }
        assert(apply_diffusion_perturbations(*binding, 2, perturbation_target::state_after,
                                             values.data(), values.size()));
        assert(bits_equal(values, expected));
    }
    // Full-length array and invalid broadcast length at bind.
    {
        std::string array = "[";
        for (std::size_t index = 0; index < total; ++index) {
            if (index) array += ',';
            array += std::to_string(static_cast<double>(index) * 0.125);
        }
        array += "]";
        auto plan = parse_diffusion_perturbation_plan(
            R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"bias","bias":)" +
                array + "}]}",
            4);
        assert(plan);
        auto binding = bind_diffusion_perturbation_plan(*plan, 4, batch, frames, dim);
        assert(binding);
        auto values = base_values(total);
        auto expected = values;
        for (std::size_t index = 0; index < total; ++index)
            expected[index] = expected[index] + static_cast<float>(index) * 0.125f;
        assert(apply_diffusion_perturbations(*binding, 0, perturbation_target::state,
                                             values.data(), values.size()));
        assert(bits_equal(values, expected));
    }
    {
        auto plan = parse_diffusion_perturbation_plan(
            R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"bias","bias":[1,2,3,4,5]}]})",
            4);
        assert(plan);
        assert(!bind_diffusion_perturbation_plan(*plan, 4, batch, frames, dim));
    }
    // affine: separately rounded multiply then add (no FMA contraction).
    {
        auto plan = parse_diffusion_perturbation_plan(
            R"({"version":1,"perturbations":[
                 {"step":1,"target":"clean","kind":"affine",
                  "scale":[0.75,-1.25,2.0,0.5],"bias":[0.125,0.25,-0.5,1.0]}
               ]})",
            4);
        assert(plan);
        auto binding = bind_diffusion_perturbation_plan(*plan, 4, batch, frames, dim);
        assert(binding);
        auto values = base_values(total);
        auto expected = values;
        const float scales[4] = {0.75f, -1.25f, 2.0f, 0.5f};
        const float biases[4] = {0.125f, 0.25f, -0.5f, 1.0f};
        for (std::size_t index = 0; index < total; ++index) {
            const std::size_t feature = index % dim;
            const volatile float product = scales[feature] * expected[index];
            expected[index] = static_cast<float>(product) + biases[feature];
        }
        assert(apply_diffusion_perturbations(*binding, 1, perturbation_target::clean,
                                             values.data(), values.size()));
        assert(bits_equal(values, expected));
        // scale-only affine and bias-only affine.
        auto scale_only = parse_diffusion_perturbation_plan(
            R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"affine","scale":0.5}]})",
            4);
        assert(scale_only);
        auto scale_binding = bind_diffusion_perturbation_plan(*scale_only, 4, batch, frames, dim);
        assert(scale_binding);
        auto scaled = base_values(total);
        auto expected_scaled = scaled;
        for (float &value : expected_scaled) value = 0.5f * value;
        assert(apply_diffusion_perturbations(*scale_binding, 0, perturbation_target::state,
                                             scaled.data(), scaled.size()));
        assert(bits_equal(scaled, expected_scaled));
    }
    // noise_file with scalar/vector/full payloads and scale + bias.
    {
        const path noise_file = scratch.directory / "noise-vector.f32";
        const std::vector<float> noise = {0.5f, -1.0f, 2.0f, -0.25f};
        write_f32(noise_file, noise);
        const std::string json =
            "{\"version\":1,\"perturbations\":[{\"step\":3,\"target\":\"state\","
            "\"kind\":\"noise_file\",\"file\":\"" + noise_file.string() +
            "\",\"scale\":[0.5,2.0,1.0,0.25],\"bias\":0.125}]}";
        auto plan = parse_diffusion_perturbation_plan(json, 4);
        assert(plan);
        auto binding = bind_diffusion_perturbation_plan(*plan, 4, batch, frames, dim);
        assert(binding);
        auto values = base_values(total);
        auto expected = values;
        const float scales[4] = {0.5f, 2.0f, 1.0f, 0.25f};
        for (std::size_t index = 0; index < total; ++index) {
            const std::size_t feature = index % dim;
            const volatile float term = scales[feature] * noise[feature];
            const volatile float sum = expected[index] + static_cast<float>(term);
            expected[index] = static_cast<float>(sum) + 0.125f;
        }
        assert(apply_diffusion_perturbations(*binding, 3, perturbation_target::state,
                                             values.data(), values.size()));
        assert(bits_equal(values, expected));
    }
    {
        const path noise_file = scratch.directory / "noise-full.f32";
        const std::vector<float> noise = base_values(total);
        write_f32(noise_file, noise);
        const std::string json =
            "{\"version\":1,\"perturbations\":[{\"step\":0,\"target\":\"clean\","
            "\"kind\":\"noise_file\",\"file\":\"" + noise_file.string() + "\"}]}";
        auto plan = parse_diffusion_perturbation_plan(json, 4);
        assert(plan);
        auto binding = bind_diffusion_perturbation_plan(*plan, 4, batch, frames, dim);
        assert(binding);
        auto values = base_values(total);
        auto expected = values;
        for (std::size_t index = 0; index < total; ++index)
            expected[index] = expected[index] + noise[index];
        assert(apply_diffusion_perturbations(*binding, 0, perturbation_target::clean,
                                             values.data(), values.size()));
        assert(bits_equal(values, expected));
    }
    // deterministic Gaussian noise: same seed => same bits; seed/scale math.
    {
        auto plan = parse_diffusion_perturbation_plan(
            R"({"version":1,"perturbations":[
                 {"step":0,"target":"state_after","kind":"gaussian","seed":12345,
                  "scale":0.25,"bias":0.5}
               ]})",
            4);
        assert(plan);
        auto binding = bind_diffusion_perturbation_plan(*plan, 4, batch, frames, dim);
        assert(binding);
        std::vector<float> normal_values(total);
        std::mt19937_64 rng(12345);
        std::normal_distribution<float> normal(0.f, 1.f);
        for (std::size_t index = 0; index < total; ++index)
            normal_values[index] = normal(rng);
        auto expected = base_values(total);
        for (std::size_t index = 0; index < total; ++index) {
            const volatile float term = 0.25f * normal_values[index];
            const volatile float sum = expected[index] + static_cast<float>(term);
            expected[index] = static_cast<float>(sum) + 0.5f;
        }
        auto first = base_values(total);
        auto second = base_values(total);
        assert(apply_diffusion_perturbations(*binding, 0, perturbation_target::state_after,
                                             first.data(), first.size()));
        assert(apply_diffusion_perturbations(*binding, 0, perturbation_target::state_after,
                                             second.data(), second.size()));
        assert(bits_equal(first, expected));
        assert(bits_equal(first, second));
    }
    // Non-finite result is rejected instead of corrupting the state.
    {
        auto plan = parse_diffusion_perturbation_plan(
            R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"bias","bias":1e38}]})",
            4);
        assert(plan);
        auto binding = bind_diffusion_perturbation_plan(*plan, 4, batch, frames, dim);
        assert(binding);
        std::vector<float> values(total, std::numeric_limits<float>::max());
        auto applied = apply_diffusion_perturbations(*binding, 0, perturbation_target::state,
                                                     values.data(), values.size());
        assert(!applied);
        assert(applied.error().find("non-finite") != std::string::npos);
    }
    // Empty plan binding is a no-op.
    {
        auto plan = parse_diffusion_perturbation_plan(R"({"version":1})", 4);
        assert(plan);
        auto binding = bind_diffusion_perturbation_plan(*plan, 4, batch, frames, dim);
        assert(binding && !binding->active());
        auto values = base_values(total);
        auto expected = values;
        assert(apply_diffusion_perturbations(*binding, 0, perturbation_target::state,
                                             values.data(), values.size()));
        assert(bits_equal(values, expected));
    }
}

void test_kind_target_matrix() {
    const std::size_t batch = 2, frames = 3, dim = 4;
    const std::size_t total = batch * frames * dim;
    const scratch_directory scratch("kimodo-perturbation-matrix");
    const path noise_file = scratch.directory / "noise-dim.f32";
    const std::vector<float> noise = {0.5f, -0.75f, 1.25f, -0.125f};
    write_f32(noise_file, noise);
    const std::vector<float> scales = {0.5f, -1.25f, 2.0f, 0.25f};
    const std::vector<float> biases = {0.125f, -0.5f, 1.0f, 0.0f};
    std::vector<float> gaussian(total);
    {
        std::mt19937_64 rng(777);
        std::normal_distribution<float> normal(0.f, 1.f);
        for (float &value : gaussian) value = normal(rng);
    }
    const char *const target_names[3] = {"state", "clean", "state_after"};
    const perturbation_target targets[3] = {perturbation_target::state,
                                            perturbation_target::clean,
                                            perturbation_target::state_after};
    const char *const kinds[5] = {"bias", "scale", "affine", "noise_file", "gaussian"};

    for (int target_index = 0; target_index < 3; ++target_index) {
        for (int kind_index = 0; kind_index < 5; ++kind_index) {
            std::string entry = "{\"step\":1,\"target\":\"" +
                                std::string(target_names[target_index]) +
                                "\",\"kind\":\"" + kinds[kind_index] + "\"";
            if (kind_index == 0) {
                entry += ",\"bias\":[0.125,-0.5,1.0,0.0]";
            } else if (kind_index == 1) {
                entry += ",\"scale\":[0.5,-1.25,2.0,0.25]";
            } else if (kind_index == 2) {
                entry += ",\"scale\":[0.5,-1.25,2.0,0.25],"
                         "\"bias\":[0.125,-0.5,1.0,0.0]";
            } else if (kind_index == 3) {
                entry += ",\"file\":\"" + noise_file.string() +
                         "\",\"scale\":[0.5,-1.25,2.0,0.25],"
                         "\"bias\":[0.125,-0.5,1.0,0.0]";
            } else {
                entry += ",\"seed\":777,\"scale\":[0.5,-1.25,2.0,0.25],"
                         "\"bias\":[0.125,-0.5,1.0,0.0]";
            }
            entry += "}";
            auto plan = parse_diffusion_perturbation_plan(
                "{\"version\":1,\"perturbations\":[" + entry + "]}", 4);
            assert(plan);
            auto binding = bind_diffusion_perturbation_plan(*plan, 4, batch, frames, dim);
            assert(binding);
            const auto base = base_values(total);
            auto expected = base;
            for (std::size_t index = 0; index < total; ++index) {
                const std::size_t feature = index % dim;
                const float x = base[index];
                switch (kind_index) {
                    case 0:
                        expected[index] = x + biases[feature];
                        break;
                    case 1:
                        expected[index] = scales[feature] * x;
                        break;
                    case 2: {
                        const volatile float product = scales[feature] * x;
                        expected[index] = static_cast<float>(product) + biases[feature];
                        break;
                    }
                    case 3: {
                        const volatile float term = scales[feature] * noise[feature];
                        const volatile float sum = x + static_cast<float>(term);
                        expected[index] = static_cast<float>(sum) + biases[feature];
                        break;
                    }
                    case 4: {
                        const volatile float term = scales[feature] * gaussian[index];
                        const volatile float sum = x + static_cast<float>(term);
                        expected[index] = static_cast<float>(sum) + biases[feature];
                        break;
                    }
                }
            }
            auto values = base;
            const perturbation_target wrong_target = targets[(target_index + 1) % 3];
            assert(apply_diffusion_perturbations(*binding, 1, wrong_target, values.data(),
                                                 values.size()));
            assert(bits_equal(values, base));
            auto other_step = base;
            assert(apply_diffusion_perturbations(*binding, 0, targets[target_index],
                                                 other_step.data(), other_step.size()));
            assert(bits_equal(other_step, base));
            assert(apply_diffusion_perturbations(*binding, 1, targets[target_index],
                                                 values.data(), values.size()));
            assert(bits_equal(values, expected));
        }
    }
    // Scalar noise_file payload (length 1) broadcasts to every element.
    {
        const path scalar_file = scratch.directory / "noise-scalar.f32";
        write_f32(scalar_file, {0.25f});
        auto plan = parse_diffusion_perturbation_plan(
            "{\"version\":1,\"perturbations\":[{\"step\":0,\"target\":\"state\","
            "\"kind\":\"noise_file\",\"file\":\"" + scalar_file.string() + "\"}]}",
            4);
        assert(plan);
        auto binding = bind_diffusion_perturbation_plan(*plan, 4, batch, frames, dim);
        assert(binding);
        auto values = base_values(total);
        auto expected = values;
        for (float &value : expected) value = value + 0.25f;
        assert(apply_diffusion_perturbations(*binding, 0, perturbation_target::state,
                                             values.data(), values.size()));
        assert(bits_equal(values, expected));
    }
}

void test_step_semantics_and_errors() {
    const std::size_t batch = 2, frames = 3, dim = 4;
    const std::size_t total = batch * frames * dim;
    auto plan = parse_diffusion_perturbation_plan(
        R"({"version":1,"perturbations":[
             {"step":3,"target":"state","kind":"bias","bias":0.5},
             {"step":2,"target":"clean","kind":"scale","scale":0.5},
             {"step":1,"target":"state_after","kind":"bias","bias":[1.0,0.0,0.0,0.0]},
             {"step":0,"target":"state","kind":"bias","bias":1.0},
             {"step":0,"target":"state","kind":"scale","scale":2.0},
             {"step":0,"target":"state","kind":"bias","bias":0.5},
             {"step":0,"target":"clean","kind":"bias","bias":4.0},
             {"step":0,"target":"clean","kind":"affine","scale":0.5},
             {"step":0,"target":"state_after","kind":"bias","bias":10.0},
             {"step":0,"target":"state_after","kind":"affine","bias":-2.0}
           ]})",
        4);
    assert(plan);
    auto binding = bind_diffusion_perturbation_plan(*plan, 4, batch, frames, dim);
    assert(binding && binding->has_operations());
    assert(binding->step_operations.size() == 4);
    assert(binding->step_operations[3].size() == 1);
    assert(binding->step_operations[2].size() == 1);
    assert(binding->step_operations[1].size() == 1);
    assert(binding->step_operations[0].size() == 7);
    {
        const perturbation_target expected_targets[7] = {
            perturbation_target::state, perturbation_target::state,
            perturbation_target::state, perturbation_target::clean,
            perturbation_target::clean, perturbation_target::state_after,
            perturbation_target::state_after};
        const perturbation_kind expected_kinds[7] = {
            perturbation_kind::bias, perturbation_kind::scale,
            perturbation_kind::bias, perturbation_kind::bias,
            perturbation_kind::affine, perturbation_kind::bias,
            perturbation_kind::affine};
        for (std::size_t index = 0; index < 7; ++index) {
            assert(binding->step_operations[0][index].target == expected_targets[index]);
            assert(binding->step_operations[0][index].kind == expected_kinds[index]);
        }
    }
    const auto base = base_values(total);
    // Repeated same-step operations on one target compose in plan order:
    // state: ((x + 1) * 2) + 0.5.
    {
        auto values = base;
        auto expected = base;
        for (float &value : expected) {
            const volatile float added = value + 1.0f;
            const volatile float scaled = 2.0f * static_cast<float>(added);
            value = static_cast<float>(scaled) + 0.5f;
        }
        assert(apply_diffusion_perturbations(*binding, 0, perturbation_target::state,
                                             values.data(), values.size()));
        assert(bits_equal(values, expected));
    }
    // clean: (x + 4) * 0.5.
    {
        auto values = base;
        auto expected = base;
        for (float &value : expected) {
            const volatile float added = value + 4.0f;
            value = 0.5f * static_cast<float>(added);
        }
        assert(apply_diffusion_perturbations(*binding, 0, perturbation_target::clean,
                                             values.data(), values.size()));
        assert(bits_equal(values, expected));
    }
    // state_after: (x + 10) - 2.
    {
        auto values = base;
        auto expected = base;
        for (float &value : expected) {
            const volatile float added = value + 10.0f;
            value = static_cast<float>(added) - 2.0f;
        }
        assert(apply_diffusion_perturbations(*binding, 0, perturbation_target::state_after,
                                             values.data(), values.size()));
        assert(bits_equal(values, expected));
    }
    // Different steps execute only their own operations.
    {
        auto values = base;
        auto expected = base;
        for (std::size_t index = 0; index < total; ++index)
            expected[index] = expected[index] + ((index % dim == 0) ? 1.0f : 0.0f);
        assert(apply_diffusion_perturbations(*binding, 1, perturbation_target::state_after,
                                             values.data(), values.size()));
        assert(bits_equal(values, expected));
        auto unchanged = base;
        assert(apply_diffusion_perturbations(*binding, 1, perturbation_target::state,
                                             unchanged.data(), unchanged.size()));
        assert(bits_equal(unchanged, base));
    }
    {
        auto values = base;
        auto expected = base;
        for (float &value : expected) value = 0.5f * value;
        assert(apply_diffusion_perturbations(*binding, 2, perturbation_target::clean,
                                             values.data(), values.size()));
        assert(bits_equal(values, expected));
        auto unchanged = base;
        assert(apply_diffusion_perturbations(*binding, 2, perturbation_target::state,
                                             unchanged.data(), unchanged.size()));
        assert(bits_equal(unchanged, base));
    }
    {
        auto values = base;
        auto expected = base;
        for (float &value : expected) value = value + 0.5f;
        assert(apply_diffusion_perturbations(*binding, 3, perturbation_target::state,
                                             values.data(), values.size()));
        assert(bits_equal(values, expected));
    }
    // Structured error checks.
    {
        auto values = base;
        assert(!apply_diffusion_perturbations(*binding, 0, perturbation_target::state,
                                              nullptr, total));
        assert(!apply_diffusion_perturbations(*binding, 0, perturbation_target::state,
                                              values.data(), total - 1));
        // A non-finite result in a later element must not leave earlier
        // elements partially modified.
        auto overflow = parse_diffusion_perturbation_plan(
            R"({"version":1,"perturbations":[{"step":0,"target":"state","kind":"bias","bias":1e38}]})",
            4);
        assert(overflow);
        auto overflow_binding =
            bind_diffusion_perturbation_plan(*overflow, 4, batch, frames, dim);
        assert(overflow_binding);
        auto overflow_values = base;
        overflow_values[1] = std::numeric_limits<float>::max();
        const auto original_overflow = overflow_values;
        auto overflow_result = apply_diffusion_perturbations(
            *overflow_binding, 0, perturbation_target::state, overflow_values.data(),
            overflow_values.size());
        assert(!overflow_result);
        assert(bits_equal(overflow_values, original_overflow));
        auto empty_plan = parse_diffusion_perturbation_plan(R"({"version":1})", 4);
        assert(empty_plan);
        auto empty_binding = bind_diffusion_perturbation_plan(*empty_plan, 4, batch, frames, dim);
        assert(empty_binding && !empty_binding->has_operations());
        assert(apply_diffusion_perturbations(*empty_binding, 0, perturbation_target::state,
                                             values.data(), values.size()));
        assert(bits_equal(values, base));
    }
    // Snapshot writer validates its tensor buffer before creating any directory
    // or file.
    {
        const scratch_directory scratch("kimodo-perturbation-snapshot-errors");
        const path directory = scratch.directory / "snaps-error";
        auto snapshot_plan = parse_diffusion_perturbation_plan(
            "{\"version\":1,\"snapshots\":{\"steps\":[0],\"dir\":\"" +
                directory.string() + "\"}}",
            4);
        assert(snapshot_plan);
        auto snapshot_binding =
            bind_diffusion_perturbation_plan(*snapshot_plan, 4, batch, frames, dim);
        assert(snapshot_binding);
        auto values = base;
        assert(!write_diffusion_snapshots(*snapshot_binding, 0,
                                          perturbation_target::state_after, nullptr, total));
        assert(!write_diffusion_snapshots(*snapshot_binding, 0,
                                          perturbation_target::state_after, values.data(),
                                          total - 1));
        assert(!std::filesystem::exists(directory));
    }
}

void test_snapshots() {
    const scratch_directory scratch("kimodo-perturbation-snapshot");
    const path output = scratch.directory / "nested" / "snapshots";
    const std::size_t batch = 1, frames = 2, dim = 3;
    const std::size_t total = batch * frames * dim;
    auto plan = parse_diffusion_perturbation_plan(
        "{\"version\":1,\"snapshots\":{\"steps\":[0,2],"
        "\"stage\":[\"state\",\"state_after\"],\"dir\":\"" + output.string() +
        "\",\"prefix\":\"run\"}}",
        4);
    assert(plan);
    auto binding = bind_diffusion_perturbation_plan(*plan, 4, batch, frames, dim,
                                                    "sample0_segment1");
    assert(binding && binding->has_snapshots());
    auto values = base_values(total);
    auto expected = values;

    // Unselected step creates no file.
    assert(write_diffusion_snapshots(*binding, 1, perturbation_target::state_after,
                                    values.data(), values.size()));
    assert(!std::filesystem::exists(output));

    // Selected steps write exact raw-F32 bytes atomically; no .tmp remains.
    assert(write_diffusion_snapshots(*binding, 2, perturbation_target::state,
                                    values.data(), values.size()));
    assert(write_diffusion_snapshots(*binding, 2, perturbation_target::state_after,
                                    values.data(), values.size()));
    assert(write_diffusion_snapshots(*binding, 0, perturbation_target::state_after,
                                    values.data(), values.size()));
    assert(write_diffusion_snapshots(*binding, 0, perturbation_target::clean,
                                    values.data(), values.size()));
    const path state2 = output / "run_state_sample0_segment1_step_2.f32";
    const path after2 = output / "run_state_after_sample0_segment1_step_2.f32";
    const path after0 = output / "run_state_after_sample0_segment1_step_0.f32";
    assert(std::filesystem::exists(state2));
    assert(std::filesystem::exists(after2));
    assert(std::filesystem::exists(after0));
    assert(!std::filesystem::exists(output / "run_clean_sample0_segment1_step_0.f32"));
    assert(bits_equal(read_f32(state2), expected));
    assert(bits_equal(read_f32(after2), expected));
    assert(bits_equal(read_f32(after0), expected));
    // Exporting does not mutate the in-memory state.
    assert(bits_equal(values, expected));
    for (const auto &entry : std::filesystem::directory_iterator(output)) {
        assert(entry.path().filename().string().find(".tmp") == std::string::npos);
    }

    // Existing target is atomically replaced with the new content.
    auto changed = base_values(total);
    for (float &value : changed) value = value + 7.0f;
    assert(write_diffusion_snapshots(*binding, 2, perturbation_target::state,
                                    changed.data(), changed.size()));
    assert(bits_equal(read_f32(state2), changed));

    // Default filename without prefix or snapshot label.
    {
        const scratch_directory plain_scratch("kimodo-perturbation-snapshot-plain");
        const path plain_output = plain_scratch.directory / "plain";
        auto plain_plan = parse_diffusion_perturbation_plan(
            "{\"version\":1,\"snapshots\":{\"steps\":[0,2],\"dir\":\"" +
                plain_output.string() + "\"}}",
            4);
        assert(plain_plan);
        auto plain_binding =
            bind_diffusion_perturbation_plan(*plain_plan, 4, batch, frames, dim);
        assert(plain_binding && plain_binding->has_snapshots());
        const auto payload = base_values(total);
        assert(write_diffusion_snapshots(*plain_binding, 2,
                                         perturbation_target::state_after, payload.data(),
                                         payload.size()));
        assert(write_diffusion_snapshots(*plain_binding, 0, perturbation_target::clean,
                                         payload.data(), payload.size()));
        assert(bits_equal(read_f32(plain_output / "state_after_step_2.f32"), payload));
        assert(!std::filesystem::exists(plain_output / "clean_step_0.f32"));
        assert(bits_equal(payload, base_values(total)));
    }

    // A directory at the target path makes the rename fail cleanly and removes
    // the staged temp file.
    const path blocked = output / "run_state_after_sample0_segment1_step_2.f32";
    std::filesystem::remove(blocked);
    std::filesystem::create_directories(blocked);
    auto failed = write_diffusion_snapshots(*binding, 2, perturbation_target::state_after,
                                            changed.data(), changed.size());
    assert(!failed);
    for (const auto &entry : std::filesystem::directory_iterator(output)) {
        assert(entry.path().filename().string().find(
                   "run_state_after_sample0_segment1_step_2.f32.tmp") == std::string::npos);
    }

    // Disabled snapshot binding writes nothing even when a directory/steps are
    // configured (the enabled flag is the guard).
    diffusion_perturbation_binding disabled;
    disabled.batch = batch;
    disabled.frames = frames;
    disabled.dim = dim;
    disabled.total = total;
    disabled.snapshots.enabled = false;
    disabled.snapshots.directory = (scratch.directory / "untouched").string();
    disabled.snapshots.steps = {0};
    disabled.snapshots.stage_state = true;
    const path untouched = scratch.directory / "untouched";
    assert(write_diffusion_snapshots(disabled, 0, perturbation_target::state,
                                     values.data(), values.size()));
    assert(!std::filesystem::exists(untouched));

    // Snapshot directory path that is a regular file is rejected at bind time.
    const path blocker = scratch.directory / "blocker";
    write_bytes(blocker, "x", 1);
    auto bad_dir_plan = parse_diffusion_perturbation_plan(
        "{\"version\":1,\"snapshots\":{\"steps\":[0],\"dir\":\"" + blocker.string() + "\"}}",
        4);
    assert(bad_dir_plan);
    auto bad_binding = bind_diffusion_perturbation_plan(*bad_dir_plan, 4, batch, frames, dim);
    assert(!bad_binding);
    assert(bad_binding.error().find("not a directory") != std::string::npos);

    // A directory appearing at the target path after bind still fails cleanly
    // at write time and leaves no temporary file behind.
    auto late_plan = parse_diffusion_perturbation_plan(
        "{\"version\":1,\"snapshots\":{\"steps\":[0],\"dir\":\"" +
            (scratch.directory / "late-out").string() + "\"}}",
        4);
    assert(late_plan);
    auto late_binding =
        bind_diffusion_perturbation_plan(*late_plan, 4, batch, frames, dim);
    assert(late_binding);
    const path late_target = scratch.directory / "late-out" / "state_after_step_0.f32";
    std::filesystem::create_directories(late_target);
    auto late_write = write_diffusion_snapshots(*late_binding, 0,
                                                perturbation_target::state_after,
                                                values.data(), values.size());
    assert(!late_write);
    for (const auto &entry :
         std::filesystem::directory_iterator(scratch.directory / "late-out")) {
        assert(entry.path().filename().string().find(".tmp") == std::string::npos);
    }
}

} // namespace

int main() {
    test_parse_validation();
    test_apply_math();
    test_kind_target_matrix();
    test_step_semantics_and_errors();
    test_snapshots();
    std::printf("perturbation tests passed\n");
    return 0;
}
