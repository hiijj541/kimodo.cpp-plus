// Unit tests for the pure (weight-free) parts of the T8 motion-feature
// contract: the normalization-stats JSON (spec 9.3), the mandatory meta.json
// (spec 9.4) and per-sample feature slicing.  The JSON is parsed with the
// vendored nlohmann/json single header so formatting regressions are caught.

#include <kimodo/kimodo.hpp>

#include <nlohmann/json.hpp>

#include <cassert>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {
kimodo::motion_stats make_stats() {
    kimodo::motion_stats stats;
    stats.global_root_mean = {0.1f, -0.2f, 0.3f, 0.25f, -0.05f};
    stats.global_root_std = {1.f, 0.5f, 2.f, 0.25f, 3.f};
    stats.local_root_mean = {0.01f, -0.02f, 0.03f, 0.04f};
    stats.local_root_std = {1.f, 2.f, 0.5f, 4.f};
    stats.body_mean = {1.f, 2.f, 3.f};
    stats.body_std = {0.5f, 1.5f, 2.5f};
    return stats;
}

kimodo::motion_features make_features() {
    kimodo::motion_features features;
    features.num_samples = 2;
    features.max_frames = 3;
    features.motion_dim = 3;
    features.joints = 22;
    features.skeleton = "smplx22";
    features.fps = 30.f;
    features.frames = {2, 3};
    features.data.resize(2 * 3 * 3);
    for (std::size_t i = 0; i < features.data.size(); ++i)
        features.data[i] = 0.5f * static_cast<float>(i) - 1.f;
    return features;
}

void test_stats_json() {
    const auto stats = make_stats();
    const std::string text = kimodo::motion_stats_json(stats);
    const auto parsed = nlohmann::json::parse(text);
    assert(parsed.contains("global_root"));
    assert(parsed.contains("local_root"));
    assert(parsed.contains("body"));
    const auto &global = parsed["global_root"];
    assert(global["mean"].size() == 5);
    assert(global["std"].size() == 5);
    assert(global["mean"][0].get<float>() == 0.1f);
    assert(parsed["local_root"]["mean"].size() == 4);
    assert(parsed["body"]["mean"].size() == 3);
    assert(parsed["body"]["std"][2].get<float>() == 2.5f);
    // Deterministic formatting: object closes with a newline and has no
    // dangling comma before the closing brace.
    assert(!text.empty() && text.back() == '\n');
    assert(text.find(",}") == std::string::npos);
}

void test_meta_json() {
    const auto features = make_features();
    kimodo::motion_features_meta meta;
    meta.prompt = "A person \"walking\" fast,\nover \\ two lines.";
    meta.seed = 123456789012ULL;
    meta.diffusion_steps = 100;
    meta.cfg = kimodo::cfg_type::separated;
    meta.text_cfg_weight = 2.f;
    meta.constraint_cfg_weight = 0.5f;
    meta.first_heading_angle = 0.25f;
    meta.constraints_path = "constraints.json";
    meta.constraints_sha256 = "deadbeef";
    meta.include_stats = true;
    meta.stats = make_stats();
    const std::string text = kimodo::motion_features_meta_json(features, meta);
    assert(!text.empty() && text.back() == '\n');
    assert(text.find(",}") == std::string::npos);
    const auto parsed = nlohmann::json::parse(text);
    assert(parsed["format"].get<std::string>() == "kimodo-motion-features-v1");
    assert(parsed["frames"].get<unsigned>() == 3);
    assert(parsed["motion_dim"].get<unsigned>() == 3);
    assert(parsed["joints"].get<unsigned>() == 22);
    assert(parsed["skeleton"].get<std::string>() == "smplx22");
    assert(parsed["fps"].get<float>() == 30.f);
    assert(parsed["is_normalized"].get<bool>() == false);
    // Escaping round-trips through the JSON parser.
    assert(parsed["prompt"].get<std::string>() == meta.prompt);
    assert(parsed["seed"].get<unsigned long long>() == meta.seed);
    assert(parsed["diffusion_steps"].get<unsigned>() == 100);
    assert(parsed["cfg"]["type"].get<std::string>() == "separated");
    assert(parsed["cfg"]["text_weight"].get<float>() == 2.f);
    assert(parsed["cfg"]["constraint_weight"].get<float>() == 0.5f);
    assert(parsed["first_heading_angle"].get<float>() == 0.25f);
    assert(parsed["num_samples"].get<unsigned>() == 2);
    assert(parsed["frames_per_sample"].size() == 2);
    assert(parsed["frames_per_sample"][0].get<unsigned>() == 2);
    assert(parsed["frames_per_sample"][1].get<unsigned>() == 3);
    assert(parsed["stats"]["global_root"]["mean"].size() == 5);
    assert(parsed["constraints"]["path"].get<std::string>() == "constraints.json");
    assert(parsed["constraints"]["sha256"].get<std::string>() == "deadbeef");
    // Optional blocks are omitted when absent.
    kimodo::motion_features_meta minimal;
    minimal.cfg = kimodo::cfg_type::nocfg;
    const auto minimal_text = kimodo::motion_features_meta_json(features, minimal);
    const auto minimal_parsed = nlohmann::json::parse(minimal_text);
    assert(!minimal_parsed.contains("stats"));
    assert(!minimal_parsed.contains("constraints"));
    assert(minimal_parsed["cfg"]["type"].get<std::string>() == "nocfg");
}

void test_meta_json_multiprompt() {
    // Multi-prompt (segment) generation: the stitched total is the sum of the
    // segment frame counts and the writer adds the multi_prompt block
    // (docs/CONSTRAINT_INPUT_SPEC.md section 9.4, T8b).
    kimodo::motion_features features;
    features.num_samples = 1;
    features.max_frames = 50;
    features.motion_dim = 3;
    features.joints = 30;
    features.skeleton = "somaskel30";
    features.fps = 30.f;
    features.frames = {50};
    features.data.resize(50 * 3);
    kimodo::motion_features_meta meta;
    meta.prompt = "A person walks forward.";
    meta.prompts = {"A person walks forward.", "A person jumps."};
    meta.segment_frames = {30, 20};
    meta.num_transition_frames = 5;
    meta.seed = 7;
    meta.diffusion_steps = 2;
    const std::string text = kimodo::motion_features_meta_json(features, meta);
    assert(!text.empty() && text.back() == '\n');
    assert(text.find(",}") == std::string::npos);
    const auto parsed = nlohmann::json::parse(text);
    assert(parsed["frames"].get<unsigned>() == 50);  // stitched total
    assert(parsed["multi_prompt"].get<bool>() == true);
    assert(parsed["prompts"].size() == 2);
    assert(parsed["prompts"][0].get<std::string>() == "A person walks forward.");
    assert(parsed["prompts"][1].get<std::string>() == "A person jumps.");
    assert(parsed["segment_frames"].size() == 2);
    assert(parsed["segment_frames"][0].get<unsigned>() == 30);
    assert(parsed["segment_frames"][1].get<unsigned>() == 20);
    assert(parsed["num_transition_frames"].get<unsigned>() == 5);
    // "prompt" stays the first segment prompt for single-prompt readers.
    assert(parsed["prompt"].get<std::string>() == meta.prompts.front());

    // Embedding-driven multi-prompt: no prompt strings, but the segment layout
    // is still emitted (prompts is an empty array).
    kimodo::motion_features_meta embedding_meta;
    embedding_meta.segment_frames = {30, 20};
    embedding_meta.num_transition_frames = 2;
    const auto embedding_parsed =
        nlohmann::json::parse(kimodo::motion_features_meta_json(features, embedding_meta));
    assert(embedding_parsed["multi_prompt"].get<bool>() == true);
    assert(embedding_parsed["prompts"].empty());
    assert(embedding_parsed["num_transition_frames"].get<unsigned>() == 2);

    // Single-prompt meta must stay byte-compatible: no multiprompt keys at all.
    kimodo::motion_features_meta single;
    single.prompt = "walk";
    const auto single_parsed =
        nlohmann::json::parse(kimodo::motion_features_meta_json(features, single));
    assert(!single_parsed.contains("multi_prompt"));
    assert(!single_parsed.contains("prompts"));
    assert(!single_parsed.contains("segment_frames"));
    assert(!single_parsed.contains("num_transition_frames"));
}

void test_json_utf8_and_non_finite_stats() {
    // L-034: invalid UTF-8 in prompt/meta strings must not be passed through
    // as malformed JSON; each invalid byte becomes the U+FFFD replacement
    // escape, while the document stays valid UTF-8 and parseable.
    const auto features = make_features();
    kimodo::motion_features_meta meta;
    std::string invalid_prompt = "bad ";
    invalid_prompt.push_back(static_cast<char>(0xff));
    invalid_prompt += " and ";
    invalid_prompt.push_back(static_cast<char>(0xc0));
    invalid_prompt += " end";
    meta.prompt = invalid_prompt;
    const std::string escaped_text = kimodo::motion_features_meta_json(features, meta);
    const auto escaped_parsed = nlohmann::json::parse(escaped_text);
    const std::string decoded = escaped_parsed["prompt"].get<std::string>();
    assert(decoded.find("\xEF\xBF\xBD") != std::string::npos);
    assert(decoded.find("bad ") == 0);

    // Non-finite statistics cannot be represented as JSON numbers; write
    // null instead of silently turning NaN/Inf into 0.0.
    kimodo::motion_stats stats = make_stats();
    stats.global_root_std[0] = std::numeric_limits<float>::quiet_NaN();
    stats.body_mean[1] = std::numeric_limits<float>::infinity();
    const std::string stats_text = kimodo::motion_stats_json(stats);
    const auto stats_parsed = nlohmann::json::parse(stats_text);
    assert(stats_parsed["global_root"]["std"][0].is_null());
    assert(stats_parsed["body"]["mean"][1].is_null());
    assert(stats_parsed["global_root"]["mean"][0].get<float>() == 0.1f);
}

void test_feature_slicing() {
    const auto features = make_features();
    auto sample0 = kimodo::motion_features_sample(features, 0);
    assert(sample0);
    assert(sample0->num_samples == 1 && sample0->max_frames == 2);
    assert(sample0->frames.size() == 1 && sample0->frames[0] == 2);
    assert(sample0->motion_dim == 3 && sample0->joints == 22);
    assert(sample0->skeleton == "smplx22");
    assert(sample0->data.size() == 2 * 3);
    for (std::size_t i = 0; i < sample0->data.size(); ++i)
        assert(sample0->data[i] == features.data[i]);
    auto sample1 = kimodo::motion_features_sample(features, 1);
    assert(sample1 && sample1->max_frames == 3);
    assert(sample1->data.size() == 3 * 3);
    for (std::size_t i = 0; i < sample1->data.size(); ++i)
        assert(sample1->data[i] == features.data[3 * 3 + i]);
    assert(!kimodo::motion_features_sample(features, 2));
    kimodo::motion_features invalid;
    assert(!kimodo::motion_features_sample(invalid, 0));
}
} // namespace

int main() {
    test_stats_json();
    test_meta_json();
    test_meta_json_multiprompt();
    test_json_utf8_and_non_finite_stats();
    test_feature_slicing();
    std::printf("features/json tests passed\n");
    return 0;
}
