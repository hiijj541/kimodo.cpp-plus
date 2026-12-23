// Gated real-weight end-to-end test for the T8b multi-prompt (segment) flag
// mode: repeatable --text/--embedding, --num-frames per segment,
// --num-transition-frames, per-segment --constraints cropping, features + meta
// output and --out decoding.
//
// Network/weights independent parts (public API validation) always run; the
// generation section SKIPS (ctest SKIP_RETURN_CODE 77) when the SOMA motion GGUF
// is not available.  An optional fourth argument (SMPLX motion GGUF) enables the
// single-prompt batch=1 bit-identity regression against the checked-in golden
// feature file (tests/integration/data/single_prompt_regression.f32).
//
// argv: KMD_GENERATE SOMA_MOTION_GGUF DATA_DIR [SMPLX_MOTION_GGUF]
//
// Expected numbers for the documented case (docs/USAGE.md section 9, T8b):
//   2 segments x 30 frames, 5 transition frames, steps 2, SOMA somaskel30
//   features.f32 = 60 * 369 * 4 = 88560 bytes, stitched length = sum(segments).
//   C++ does NOT run post_process_motion (Python-only), so the conditioning
//   guides the motion but the strict keyframe compliance comes from the Python
//   postprocess pass: check the constraint INFLUENCE (constrained vs
//   unconstrained) and root continuity, not millimetre compliance.

#include "synthetic_model.hpp"

#include <kimodo/kimodo.hpp>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr unsigned kSomaMotionDim = 369;
constexpr unsigned kSomaJoints = 30;
constexpr unsigned kSegmentFrames = 30;
constexpr unsigned kTransitionFrames = 5;
constexpr unsigned kTotalFrames = 2 * kSegmentFrames;  // stitched = sum of segments

const char *kConstraintsJson =
    "[{\"type\": \"root2d\", \"frame_indices\": [0, 20, 50], "
    "\"smooth_root_2d\": [[0.0, 0.0], [1.0, 0.5], [2.0, -0.5]]}]";
const char *kSmallConstraintsJson =
    "[{\"type\": \"root2d\", \"frame_indices\": [0, 10, 19], "
    "\"smooth_root_2d\": [[0.0, 0.0], [0.5, 0.2], [1.0, -0.4]]}]";

// Conflicting fullbody vs root2d targets on frame 0 (30 joints): upstream
// last-JSON-entry selects root2d, deterministic priority selects fullbody.
std::string conflict_constraints_json() {
    std::string local = "[[";
    for (unsigned joint = 0; joint < kSomaJoints; ++joint) {
        if (joint != 0) local += ",";
        local += "[0.0,0.0,0.0]";
    }
    local += "]]";
    return "[{\"type\":\"fullbody\",\"frame_indices\":[0],\"local_joints_rot\":" + local +
           ",\"root_positions\":[[0.1,0.9,0.2]],\"smooth_root_2d\":[[0.1,0.2]]},"
           "{\"type\":\"root2d\",\"frame_indices\":[0],\"smooth_root_2d\":[[0.6,0.7]]}]";
}

std::string quote(const std::filesystem::path &path) { return "\"" + path.string() + "\""; }

std::vector<unsigned char> read_bytes(const std::filesystem::path &path) {
    std::ifstream input(path, std::ios::binary);
    assert(input);
    return std::vector<unsigned char>(std::istreambuf_iterator<char>(input), {});
}

std::vector<float> read_f32(const std::filesystem::path &path) {
    const auto bytes = read_bytes(path);
    assert(bytes.size() % sizeof(float) == 0);
    std::vector<float> values(bytes.size() / sizeof(float));
    if (!values.empty()) std::memcpy(values.data(), bytes.data(), bytes.size());
    return values;
}

std::string read_text(const std::filesystem::path &path) {
    std::ifstream input(path, std::ios::binary);
    assert(input);
    return std::string(std::istreambuf_iterator<char>(input), {});
}

void write_text(const std::filesystem::path &path, const std::string &text) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    assert(output);
    output.write(text.data(), static_cast<std::streamsize>(text.size()));
    assert(output);
}

int run_command(const std::string &command) {
    std::printf("+ %s\n", command.c_str());
    std::fflush(stdout);
    return std::system(command.c_str());
}

bool all_finite(const std::vector<float> &values) {
    for (const float value : values)
        if (!std::isfinite(value)) return false;
    return true;
}

// Root (smooth_root_pos x/z) frame-to-frame step sizes, the seam continuity
// probe for the blended transition window.
float max_root_step(const std::vector<float> &features, unsigned motion_dim,
                    unsigned first_frame, unsigned last_frame) {
    float maximum = 0.f;
    for (unsigned frame = first_frame; frame < last_frame; ++frame) {
        const float *previous = features.data() + static_cast<std::size_t>(frame) * motion_dim;
        const float *current = features.data() + static_cast<std::size_t>(frame + 1) * motion_dim;
        const float dx = current[0] - previous[0];
        const float dz = current[2] - previous[2];
        maximum = std::max(maximum, std::sqrt(dx * dx + dz * dz));
    }
    return maximum;
}

float root_distance(const std::vector<float> &features, unsigned motion_dim, unsigned frame,
                    float target_x, float target_z) {
    const float *row = features.data() + static_cast<std::size_t>(frame) * motion_dim;
    const float dx = row[0] - target_x;
    const float dz = row[2] - target_z;
    return std::sqrt(dx * dx + dz * dz);
}

struct run_output {
    std::vector<float> features;
    nlohmann::json meta;
};

nlohmann::json parse_meta(const std::filesystem::path &directory) {
    return nlohmann::json::parse(read_text(directory / "meta.json"));
}

// This test may run concurrently with other instances of itself: two build
// trees of the same commit can execute the gated ctest in parallel on one host
// (e.g. the development build and the final-integration build).  Every scratch
// file/directory must therefore be unique per PROCESS.  A bare timestamp is not
// enough: two processes started in the same clock tick would share a working
// directory and the first one's cleanup would delete the other's inputs (this
// was observed as "cannot read <tmp>/constraints.json" in Run C).  Combine a
// random_device seed (non-deterministic per process on Linux) with the clock.
std::string unique_suffix() {
    static const std::string suffix = [] {
        std::random_device device;
        const auto stamp = static_cast<unsigned long long>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        const auto random_bits =
            (static_cast<unsigned long long>(device()) << 32) ^
            static_cast<unsigned long long>(device());
        return std::to_string(stamp) + "-" + std::to_string(random_bits);
    }();
    return suffix;
}

// ---- public API validation (no real weights; synthetic motion GGUF) --------
void test_api_validation() {
    const auto stats = kimodo_test::default_synthetic_stats();
    const std::string synthetic_name =
        "kimodo-multiprompt-e2e-" + unique_suffix() + ".gguf";
    const auto model_path = kimodo_test::write_synthetic_motion_gguf(
        synthetic_name.c_str(), kimodo_test::metadata_defaults(), &stats);
    auto loaded = kimodo::model::load(model_path.string());
    assert(loaded);
    kimodo::model &model = **loaded;
    assert(model.info().motion_dim == 273);

    std::array<float, kimodo::embedding_width> embedding{};
    kimodo::feature_options options;
    options.num_samples = 1;
    options.diffusion_steps = 2;
    const std::vector<std::array<float, kimodo::embedding_width>> one(1, embedding);
    const std::vector<std::array<float, kimodo::embedding_width>> two(2, embedding);

    // 1 segment / per-segment frame counts are required.
    {
        const std::vector<unsigned> no_segments;
        assert(!model.generate_embedding_features_sequence(one, no_segments, 5, options));
    }
    {
        const unsigned frames[] = {10};
        assert(!model.generate_embedding_features_sequence(two, frames, 5, options));
    }
    {
        const unsigned frames[] = {10, 20};
        const std::vector<std::array<float, kimodo::embedding_width>> too_few(1, embedding);
        assert(!model.generate_embedding_features_sequence(too_few, frames, 5, options));
    }
    // Segment length / transition / total validations match the sampler.
    {
        const unsigned frames[] = {10, 1};
        assert(!model.generate_embedding_features_sequence(two, frames, 5, options));
    }
    {
        const unsigned frames[] = {10, 20, 5};
        const std::vector<std::array<float, kimodo::embedding_width>> three(3, embedding);
        assert(!model.generate_embedding_features_sequence(three, frames, 5, options));
    }
    {
        const unsigned frames[] = {10};
        // L-058: a single-segment sequence ignores the transition length
        // (upstream only validates it for following segments).  Verify the
        // transition=0 request passes the sequence transition validation by
        // pairing it with an invalid diffusion_steps value that fails next.
        kimodo::feature_options invalid_steps = options;
        invalid_steps.diffusion_steps = 0;
        auto single_zero_transition =
            model.generate_embedding_features_sequence(one, frames, 0, invalid_steps);
        assert(!single_zero_transition);
        assert(single_zero_transition.error().find("num_transition_frames") == std::string::npos);
        assert(single_zero_transition.error().find("diffusion_steps") != std::string::npos);
        const unsigned two_frames[] = {10, 20};
        auto multi_zero_transition =
            model.generate_embedding_features_sequence(two, two_frames, 0, options);
        assert(!multi_zero_transition);
        assert(multi_zero_transition.error().find("num_transition_frames") != std::string::npos);
        // L-053: the first segment is validated too (transition == its frames).
        const unsigned short_first[] = {5, 20};
        auto first_segment_transition =
            model.generate_embedding_features_sequence(two, short_first, 5, options);
        assert(!first_segment_transition);
        assert(first_segment_transition.error().find("every sequence segment") != std::string::npos);
        assert(!model.generate_embedding_features_sequence(one, frames, 61, options));
        kimodo::feature_options bad = options;
        bad.num_samples = 0;
        assert(!model.generate_embedding_features_sequence(one, frames, 5, bad));
        bad = options;
        bad.num_samples = 257;
        assert(!model.generate_embedding_features_sequence(one, frames, 5, bad));
        bad = options;
        bad.initial_noise.assign(kimodo::embedding_width, 0.f);
        assert(!model.generate_embedding_features_sequence(one, frames, 5, bad));
        bad = options;
        bad.cfg = kimodo::cfg_type::regular;
        bad.text_cfg_weight = 2.f;
        bad.constraint_cfg_weight = 1.f;
        assert(!model.generate_embedding_features_sequence(one, frames, 5, bad));
        bad = options;
        bad.first_heading_angle = std::numeric_limits<float>::quiet_NaN();
        assert(!model.generate_embedding_features_sequence(one, frames, 5, bad));
        bad = options;
        bad.conflict_policy = static_cast<kimodo::constraint_conflict_policy>(7);
        auto bad_policy = model.generate_embedding_features_sequence(one, frames, 5, bad);
        assert(!bad_policy && bad_policy.error().find("conflict policy") != std::string::npos);
    }
    // The full-sequence constraint document is parsed before any sampling; a
    // malformed document is a loud error, not an unconstrained fallback.
    {
        const unsigned frames[] = {10, 20};
        const std::string bad_constraints = "{\"type\": \"root2d\"}";
        assert(!model.generate_embedding_features_sequence(two, frames, 5, options, bad_constraints));
        // Frame indices outside every segment window are cropped away before
        // the condition is built (upstream crop_move semantics); a document of
        // only out-of-range entries is therefore harmless.  This call reaches
        // the lazy weight load of the synthetic GGUF, which is still an error
        // (the synthetic file has no real tensors) - so only the malformed
        // document above is asserted as a pre-sampling validation failure.
    }
    // Empty prompts are rejected (upstream zeroes the embedding, the C++ API
    // keeps the legacy loud rejection).
    {
        const kimodo::prompt_segment segments[] = {{"", 10}};
        assert(!model.generate_text_features_sequence(
            std::span<const kimodo::prompt_segment>(segments, 1), 5, options));
        const kimodo::prompt_segment short_segment[] = {{"walk", 1}};
        assert(!model.generate_text_features_sequence(
            std::span<const kimodo::prompt_segment>(short_segment, 1), 5, options));
    }
    std::filesystem::remove(model_path);
    std::printf("public API validation passed\n");
}

std::filesystem::path unique_temporary_directory() {
    const auto base = std::filesystem::temp_directory_path();
    for (unsigned attempt = 0; attempt < 64; ++attempt) {
        const auto candidate = base / ("kimodo-multiprompt-e2e-" + unique_suffix() +
                                       "-" + std::to_string(attempt));
        std::error_code error;
        if (std::filesystem::create_directories(candidate, error) && !error)
            return candidate;
        if (error)
            throw std::runtime_error("cannot create a unique multi-prompt temporary "
                                     "directory: " + error.message());
        // The name already existed (process-random suffix collision, practically
        // impossible); try the next attempt index instead of reusing it.
    }
    throw std::runtime_error("cannot create a unique multi-prompt temporary directory");
}

int real_e2e(const std::filesystem::path &cli, const std::filesystem::path &soma,
             const std::filesystem::path &data_dir, const std::filesystem::path &smplx) {
    const auto temporary = unique_temporary_directory();
    const auto embedding_path = data_dir / "multiprompt_embedding.f32";
    assert(std::filesystem::exists(embedding_path));
    const auto constraints_path = temporary / "constraints.json";
    const auto small_constraints_path = temporary / "constraints20.json";
    // Idempotent input (re)write: the test may run concurrently with other
    // instances on a shared host, so never rely on a scratch input file that
    // has been sitting around since process start.
    const auto prepare_inputs = [&] {
        std::error_code ignored;
        std::filesystem::create_directories(temporary, ignored);
        write_text(constraints_path, kConstraintsJson);
        write_text(small_constraints_path, kSmallConstraintsJson);
    };
    prepare_inputs();

    const std::string base = quote(cli) + " " + quote(soma) + " - --embedding " +
                             quote(embedding_path) + " --steps 2 --seed 7";

    // ---- Run A: documented constrained multi-prompt case -------------------
    prepare_inputs();
    const auto constrained_dir = temporary / "constrained";
    const auto decoded_dir = temporary / "decoded";
    std::string command = base +
        " --multi-prompt --num-frames 30,30 --num-transition-frames 5"
        " --constraints " + quote(constraints_path) +
        " --features-out " + quote(constrained_dir) + " --out " + quote(decoded_dir);
    assert(run_command(command) == 0);
    const auto constrained_features_path = constrained_dir / "features.f32";
    const auto constrained_features = read_f32(constrained_features_path);
    assert(constrained_features.size() ==
           static_cast<std::size_t>(kTotalFrames) * kSomaMotionDim);  // 88560 bytes
    assert(all_finite(constrained_features));
    const auto meta = parse_meta(constrained_dir);
    assert(meta["format"].get<std::string>() == "kimodo-motion-features-v1");
    assert(meta["frames"].get<unsigned>() == kTotalFrames);
    assert(meta["motion_dim"].get<unsigned>() == kSomaMotionDim);
    assert(meta["joints"].get<unsigned>() == kSomaJoints);
    assert(meta["skeleton"].get<std::string>() == "somaskel30");
    assert(meta["fps"].get<float>() == 30.f);
    assert(meta["is_normalized"].get<bool>() == false);
    assert(meta["num_samples"].get<unsigned>() == 1);
    assert(meta["seed"].get<unsigned>() == 7);
    assert(meta["diffusion_steps"].get<unsigned>() == 2);
    assert(meta["multi_prompt"].get<bool>() == true);
    assert(meta["prompts"].empty());  // embedding mode has no prompt strings
    assert(meta["segment_frames"].size() == 2);
    assert(meta["segment_frames"][0].get<unsigned>() == kSegmentFrames);
    assert(meta["segment_frames"][1].get<unsigned>() == kSegmentFrames);
    assert(meta["num_transition_frames"].get<unsigned>() == kTransitionFrames);
    assert(meta["cfg"]["type"].get<std::string>() == "separated");
    assert(meta["cfg"]["text_weight"].get<float>() == 2.f);
    assert(meta["cfg"]["constraint_weight"].get<float>() == 2.f);
    assert(meta.contains("constraints"));
    assert(meta["constraints"]["path"].get<std::string>() == constraints_path.string());
    assert(!meta["constraints"]["sha256"].get<std::string>().empty());
    // --out decode: root_positions [T,3], local_rotations_xyzw [T,30,4].
    const auto root_positions = read_f32(decoded_dir / "root_positions.f32");
    const auto local_rotations = read_f32(decoded_dir / "local_rotations_xyzw.f32");
    assert(root_positions.size() == static_cast<std::size_t>(kTotalFrames) * 3);
    assert(local_rotations.size() ==
           static_cast<std::size_t>(kTotalFrames) * kSomaJoints * 4);
    assert(all_finite(root_positions));
    assert(all_finite(local_rotations));
    // The blended transition window must not introduce a root discontinuity
    // (the second segment is translated back to the first segment's frame
    // -nb; a sign/origin error shows up as a metre-scale step at the seam).
    const float seam_step =
        max_root_step(constrained_features, kSomaMotionDim, kSegmentFrames - 8,
                      kSegmentFrames + 6);
    std::printf("constrained run: %zu features, seam max root step %.4f m\n",
                constrained_features.size(), static_cast<double>(seam_step));
    assert(seam_step < 0.5f);

    // ---- Run A2: conflict policy propagation through multi-prompt cropping --
    {
        const auto conflict_path = temporary / "conflict_constraints.json";
        write_text(conflict_path, conflict_constraints_json());
        const auto priority_dir = temporary / "conflict_priority";
        const auto upstream_dir = temporary / "conflict_upstream";
        const std::string tiny_base = quote(cli) + " " + quote(soma) + " - --embedding " +
                                      quote(embedding_path) + " --steps 1 --seed 11"
                                      " --multi-prompt --num-frames 4,4 --num-transition-frames 1"
                                      " --constraints " + quote(conflict_path);
        const auto priority_stderr = temporary / "conflict_priority.err";
        const auto upstream_stderr = temporary / "conflict_upstream.err";
        assert(run_command(tiny_base + " --constraint-conflict-policy priority --features-out " +
                           quote(priority_dir) + " 2> " + quote(priority_stderr)) == 0);
        assert(run_command(tiny_base + " --constraint-conflict-policy upstream --features-out " +
                           quote(upstream_dir) + " 2> " + quote(upstream_stderr)) == 0);
        const auto priority_features = read_f32(priority_dir / "features.f32");
        const auto upstream_features = read_f32(upstream_dir / "features.f32");
        assert(priority_features.size() == 8u * kSomaMotionDim);
        assert(upstream_features.size() == 8u * kSomaMotionDim);
        assert(all_finite(priority_features) && all_finite(upstream_features));
        assert(priority_features != upstream_features);
        const auto priority_meta = parse_meta(priority_dir);
        const auto upstream_meta = parse_meta(upstream_dir);
        assert(priority_meta["constraint_conflict_policy"].get<std::string>() ==
               "deterministic_priority");
        assert(upstream_meta["constraint_conflict_policy"].get<std::string>() ==
               "upstream_last_wins");
        const std::string priority_errors = read_text(priority_stderr);
        const std::string upstream_errors = read_text(upstream_stderr);
        assert(priority_errors.find("overlapping constraint targets") == std::string::npos);
        assert(upstream_errors.find("overlapping constraint targets") != std::string::npos &&
               upstream_errors.find("--constraint-conflict-policy priority") != std::string::npos);
    }

    // ---- Run B: same seed/prompts without constraints ----------------------
    // The root2d conditioning must measurably change the motion and pull the
    // constrained frames towards the JSON targets (loose bounds: the strict
    // millimetre compliance is the Python postprocess step, not C++).
    const auto unconstrained_dir = temporary / "unconstrained";
    command = base + " --multi-prompt --num-frames 30,30 --num-transition-frames 5" +
              " --features-out " + quote(unconstrained_dir);
    assert(run_command(command) == 0);
    const auto unconstrained_features = read_f32(unconstrained_dir / "features.f32");
    assert(unconstrained_features.size() == constrained_features.size());
    assert(all_finite(unconstrained_features));
    float max_difference = 0.f;
    for (std::size_t i = 0; i < constrained_features.size(); ++i)
        max_difference = std::max(max_difference,
                                  std::abs(constrained_features[i] - unconstrained_features[i]));
    // Joined frame 20 = segment 1 frame 20; joined frame 50 = segment 2 frame 20
    // (segment 2 frame k lives at joined 30 + k; see the sampler's
    // "blend then append current[nb:]" layout and segment starts at 0, 30).
    const float constrained20 =
        root_distance(constrained_features, kSomaMotionDim, 20, 1.f, 0.5f);
    const float unconstrained20 =
        root_distance(unconstrained_features, kSomaMotionDim, 20, 1.f, 0.5f);
    const float constrained50 =
        root_distance(constrained_features, kSomaMotionDim, 50, 2.f, -0.5f);
    const float unconstrained50 =
        root_distance(unconstrained_features, kSomaMotionDim, 50, 2.f, -0.5f);
    std::printf("constraint influence: max_abs_diff=%.4f root_err frame20 %.4f vs %.4f, "
                "frame50 %.4f vs %.4f\n",
                static_cast<double>(max_difference), static_cast<double>(constrained20),
                static_cast<double>(unconstrained20), static_cast<double>(constrained50),
                static_cast<double>(unconstrained50));
    assert(max_difference > 1.f);
    assert(constrained20 + 0.1f < unconstrained20);
    assert(constrained50 + 0.3f < unconstrained50);

    // ---- Run C: nb == 1 (upstream alpha = linspace(1,0,1) = [1]) -----------
    // The pre-T8b 0.5/0.5 special case produced a visible root step/pop at the
    // seam; upstream keeps the previous frames.  This is the end-to-end cover
    // for the pure alpha unit test.
    const auto nb1_dir = temporary / "transition1";
    prepare_inputs();
    command = base + " --multi-prompt --num-frames 30,30 --num-transition-frames 1" +
              " --constraints " + quote(constraints_path) + " --features-out " + quote(nb1_dir);
    assert(run_command(command) == 0);
    const auto nb1_features = read_f32(nb1_dir / "features.f32");
    assert(nb1_features.size() == static_cast<std::size_t>(kTotalFrames) * kSomaMotionDim);
    assert(all_finite(nb1_features));
    const auto nb1_meta = parse_meta(nb1_dir);
    assert(nb1_meta["num_transition_frames"].get<unsigned>() == 1);
    assert(nb1_meta["segment_frames"].size() == 2);
    const float nb1_seam_step =
        max_root_step(nb1_features, kSomaMotionDim, kSegmentFrames - 8, kSegmentFrames + 6);
    std::printf("transition=1 run: seam max root step %.4f m\n",
                static_cast<double>(nb1_seam_step));
    assert(nb1_seam_step < 0.5f);

    // ---- Run D: one-segment multi-prompt == single-prompt constrained ------
    // Same seed/noise draw order/condition build: the segment path must be
    // bit-identical to the single-prompt path (crop_move over [0, T) is a
    // no-op, raw+sampler normalization matches the pre-normalized condition).
    prepare_inputs();
    const auto single_dir = temporary / "single_equivalent";
    const auto one_segment_dir = temporary / "one_segment_equivalent";
    command = quote(cli) + " " + quote(soma) + " - --embedding " + quote(embedding_path) +
              " --frames 20 --steps 2 --seed 7 --constraints " + quote(small_constraints_path) +
              " --features-out " + quote(single_dir);
    assert(run_command(command) == 0);
    command = quote(cli) + " " + quote(soma) + " - --embedding " + quote(embedding_path) +
              " --multi-prompt --num-frames 20 --steps 2 --seed 7 --constraints " +
              quote(small_constraints_path) + " --features-out " + quote(one_segment_dir);
    assert(run_command(command) == 0);
    const auto single_features = read_f32(single_dir / "features.f32");
    const auto one_segment_features = read_f32(one_segment_dir / "features.f32");
    assert(single_features.size() == 20u * kSomaMotionDim);
    assert(one_segment_features.size() == single_features.size());
    assert(std::memcmp(single_features.data(), one_segment_features.data(),
                       single_features.size() * sizeof(float)) == 0);
    std::printf("1-segment multi-prompt is bit-identical to single-prompt\n");

    // ---- Run F: num_samples > 1 multi-prompt (per-sample stacking) ---------
    // Two segments x 20 frames, two independent samples: exercises the
    // segment-major/sample-major noise layout and the features_XX/meta_XX
    // per-sample output convention.
    const auto samples_dir = temporary / "samples2";
    command = base + " --multi-prompt --num-frames 20,20 --num-transition-frames 5" +
              " --num-samples 2 --features-out " + quote(samples_dir);
    assert(run_command(command) == 0);
    const auto sample0 = read_f32(samples_dir / "features_00.f32");
    const auto sample1 = read_f32(samples_dir / "features_01.f32");
    const std::size_t expected_sample_values = 40u * kSomaMotionDim;
    assert(sample0.size() == expected_sample_values);
    assert(sample1.size() == expected_sample_values);
    assert(all_finite(sample0));
    assert(all_finite(sample1));
    assert(std::memcmp(sample0.data(), sample1.data(),
                       sample0.size() * sizeof(float)) != 0);  // independent noise
    // Per-sample meta files describe one sliced batch sample, exactly like the
    // single-prompt multi-sample convention (motion_features_sample sets
    // num_samples = 1); the multi-prompt fields are still present.
    const auto sample_meta = nlohmann::json::parse(read_text(samples_dir / "meta_00.json"));
    const auto sample_meta1 = nlohmann::json::parse(read_text(samples_dir / "meta_01.json"));
    assert(sample_meta["num_samples"].get<unsigned>() == 1);
    assert(sample_meta["multi_prompt"].get<bool>() == true);
    assert(sample_meta["segment_frames"].size() == 2);
    assert(sample_meta["frames"].get<unsigned>() == 40);
    assert(sample_meta1["multi_prompt"].get<bool>() == true);
    assert(sample_meta1["num_transition_frames"].get<unsigned>() == 5);
    std::printf("num_samples=2 multi-prompt: per-sample files finite and independent\n");

    // ---- Run E: single-prompt batch=1 bit-identity regression (SMPLX) ------
    if (!smplx.empty() && std::filesystem::exists(smplx)) {
        const auto golden_path = data_dir / "single_prompt_regression.f32";
        assert(std::filesystem::exists(golden_path));
        const auto regression_dir = temporary / "single_regression";
        command = quote(cli) + " " + quote(smplx) + " - --embedding " +
                  quote(embedding_path) + " --frames 16 --steps 2 --seed 7 --features-out " +
                  quote(regression_dir);
        assert(run_command(command) == 0);
        const auto regression_features = read_f32(regression_dir / "features.f32");
        const auto golden_features = read_f32(golden_path);
        assert(regression_features.size() == 16u * 273u);  // smplx22
        assert(golden_features.size() == regression_features.size());
        float regression_max_abs = 0.f;
        for (std::size_t i = 0; i < regression_features.size(); ++i)
            regression_max_abs = std::max(regression_max_abs,
                                          std::abs(regression_features[i] - golden_features[i]));
        std::printf("single-prompt regression: max_abs=%.3g (%s)\n",
                    static_cast<double>(regression_max_abs),
                    regression_max_abs == 0.f
                        ? "BIT-IDENTICAL, sha256 4acdbf8b17d7bc53109f6848eb09122d1117e6026a41311fa790a80d2777458e"
                        : "TOLERATED");
        // T8 pre-release hardening (m5/m6) changed the DDIM schedule/step
        // numerics to the exact upstream formulas, so the checked-in golden was
        // regenerated (old hash b5b0a0d9...).  The deterministic single-prompt
        // path itself is unchanged; allow only cross-build f32 noise (the exact
        // sha256 above is checked by the release-build acceptance run).
        assert(regression_max_abs <= 1.e-5f);
    } else {
        std::printf("single-prompt regression: SKIPPED (no SMPLX model path)\n");
    }
    std::filesystem::remove_all(temporary);
    return 0;
}

} // namespace

int main(int argc, char **argv) try {
    if (argc < 4) {
        std::fprintf(stderr,
                     "usage: %s KMD_GENERATE SOMA_MOTION_GGUF DATA_DIR [SMPLX_MOTION_GGUF]\n",
                     argv[0]);
        return 2;
    }
    test_api_validation();
    const std::filesystem::path soma = argv[2];
    if (!std::filesystem::exists(soma)) {
        std::printf("SKIP: SOMA motion GGUF not found: %s\n", soma.string().c_str());
        return 77;
    }
    const std::filesystem::path smplx = argc >= 5 ? std::filesystem::path(argv[4])
                                                  : std::filesystem::path();
    return real_e2e(argv[1], soma, argv[3], smplx);
} catch (const std::exception &error) {
    std::fprintf(stderr, "multiprompt e2e error: %s\n", error.what());
    return 1;
}
