// Unit tests for the multi-prompt / sequence transition blend math (T8b).
//
// The transition blend is the upstream kimodo/model/kimodo_model.py
// _multiprompt step:
//     alpha = torch.linspace(1, 0, nb_transition_frames)
//     new_transition = previous_frames * alpha + (1 - alpha) * predicted
// and the joined sequence appends current[nb:] after blending the overlap, so
// the stitched length is exactly sum(segment_frame_counts) - there are no extra
// transition rows.
//
// The pre-T8b C++ baseline special-cased nb == 1 to a 0.5/0.5 blend.  Upstream
// linspace(1, 0, 1) is [1.0] (keeps the previous frames), which is the parity
// fix pinned here.  This test is pure (no GGML, no weights): it includes the
// inline helper from src/denoiser.hpp and replays the same array math.

#include "denoiser.hpp"
#include "ggml_weights.hpp"
#include "skeleton.hpp"

#include <array>
#include <expected>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <utility>
#include <vector>

namespace kimodo::detail {

// Test doubles for the production sequence.cpp dependencies.  A tiny in-test
// motion_graph_cache definition makes the unique_ptr member destructible
// without linking the GGML weight backend.
struct motion_graph_cache {};

std::expected<std::unique_ptr<ggml_motion_weights>, std::string>
ggml_motion_weights::load(std::string_view path) {
    if (path != "stub") return std::unexpected("stub weights only");
    auto value = std::unique_ptr<ggml_motion_weights>(new ggml_motion_weights());
    value->skeleton_ = "smplx22";
    value->motion_dim_ = 22 * 12 + 9;
    value->body_dim_ = value->motion_dim_ - 5;
    return value;
}

ggml_motion_weights::~ggml_motion_weights() = default;

std::expected<std::vector<float>, std::string>
ggml_motion_weights::f32_values(std::string_view name) const {
    const std::size_t body = body_dim_;
    if (name == "stats.global_root.mean")
        return std::vector<float>{0.1f, -0.2f, 0.3f, 0.25f, -0.05f};
    if (name == "stats.global_root.std")
        return std::vector<float>{1.f, 0.5f, 2.f, 0.25f, 3.f};
    if (name == "stats.body.mean") {
        std::vector<float> values(body);
        for (std::size_t d = 0; d < body; ++d)
            values[d] = 0.02f * static_cast<float>(static_cast<int>(d % 7) - 3);
        return values;
    }
    if (name == "stats.body.std") {
        std::vector<float> values(body);
        for (std::size_t d = 0; d < body; ++d)
            values[d] = 0.5f + 0.01f * static_cast<float>(d % 11);
        return values;
    }
    return std::unexpected("stub statistics do not provide " + std::string(name));
}

unsigned stub_sampler_calls = 0;

std::expected<std::vector<float>, std::string>
sample_motion_from_noise(const ggml_motion_weights &weights,
                         std::span<const float> initial_noise,
                         std::span<const float>,
                         std::size_t frames, unsigned,
                         float, float, progress_reporter *) {
    ++stub_sampler_calls;
    if (initial_noise.size() != frames * weights.motion_dim())
        return std::unexpected("stub sampler noise size mismatch");
    return std::vector<float>(frames * weights.motion_dim(), 0.f);
}

std::expected<std::vector<float>, std::string>
sample_motion_from_noise_conditioned_batch(
    const ggml_motion_weights &weights, std::span<const float> initial_noise,
    std::span<const float>, std::span<const float> observed,
    std::span<const float> observed_mask, std::span<const float> headings,
    std::span<const float>, std::size_t batch, std::size_t frames, unsigned,
    cfg_type, float, float, progress_reporter *) {
    ++stub_sampler_calls;
    if (batch == 0 || initial_noise.size() != batch * frames * weights.motion_dim())
        return std::unexpected("stub sampler noise size mismatch");
    if (!observed.empty() && observed.size() != batch * frames * weights.motion_dim())
        return std::unexpected("stub sampler observed size mismatch");
    if (!observed_mask.empty() && observed_mask.size() != batch * frames * weights.motion_dim())
        return std::unexpected("stub sampler observed mask size mismatch");
    if (headings.size() != batch)
        return std::unexpected("stub sampler heading size mismatch");
    return std::vector<float>(batch * frames * weights.motion_dim(), 0.f);
}

// Perturbation/snapshot overloads (vector-only stubs; the production sequence
// sampler only selects them when a non-null plan is supplied).
std::expected<std::vector<float>, std::string>
sample_motion_from_noise(
    const ggml_motion_weights &weights, std::span<const float> initial_noise,
    std::span<const float> embedding, std::size_t frames, unsigned steps,
    float text_weight, float constraint_weight, progress_reporter *progress,
    const diffusion_perturbation_plan *, std::string_view) {
    return sample_motion_from_noise(weights, initial_noise, embedding, frames, steps,
                                    text_weight, constraint_weight, progress);
}

std::expected<std::vector<float>, std::string>
sample_motion_from_noise_conditioned_batch(
    const ggml_motion_weights &weights, std::span<const float> initial_noise,
    std::span<const float> embeddings, std::span<const float> observed,
    std::span<const float> observed_mask, std::span<const float> headings,
    std::span<const float> pad_mask, std::size_t batch, std::size_t frames,
    unsigned steps, cfg_type mode, float text_weight, float constraint_weight,
    progress_reporter *progress, const diffusion_perturbation_plan *,
    std::string_view) {
    return sample_motion_from_noise_conditioned_batch(
        weights, initial_noise, embeddings, observed, observed_mask, headings, pad_mask,
        batch, frames, steps, mode, text_weight, constraint_weight, progress);
}

} // namespace kimodo::detail

namespace {

// torch.linspace(1, 0, nb) in float32, computed independently of the C++
// helper: endpoint-exact linear interpolation.  For nb == 1 PyTorch returns
// exactly [1.0].
std::vector<float> torch_linspace_10(std::size_t nb) {
    std::vector<float> values(nb, 1.f);
    if (nb < 2) return values;
    const double step = -1.0 / static_cast<double>(nb - 1);
    for (std::size_t i = 0; i < nb; ++i)
        values[i] = static_cast<float>(1.0 + step * static_cast<double>(i));
    return values;
}

void test_alpha_values() {
    using kimodo::detail::sequence_transition_alpha;
    // nb == 1: the parity fix.  Upstream linspace(1, 0, 1) == [1.0] keeps the
    // previous segment frames; the old 0.5/0.5 special case is wrong.
    assert(sequence_transition_alpha(0, 1) == 1.0f);
    // nb == 2: [1, 0].
    assert(sequence_transition_alpha(0, 2) == 1.0f);
    assert(sequence_transition_alpha(1, 2) == 0.0f);
    // nb == 3: [1, 0.5, 0].
    assert(sequence_transition_alpha(0, 3) == 1.0f);
    assert(sequence_transition_alpha(1, 3) == 0.5f);
    assert(sequence_transition_alpha(2, 3) == 0.0f);
    // nb == 5 (the upstream default): exact 1/0.75/0.5/0.25/0.
    const std::array<float, 5> expected5{1.f, 0.75f, 0.5f, 0.25f, 0.f};
    for (std::size_t frame = 0; frame < expected5.size(); ++frame)
        assert(sequence_transition_alpha(frame, 5) == expected5[frame]);
    // nb == 7 and 60: matches torch.linspace(1, 0, nb) up to f32 rounding.
    for (const std::size_t nb : {std::size_t{7}, std::size_t{60}}) {
        const auto expected = torch_linspace_10(nb);
        for (std::size_t frame = 0; frame < nb; ++frame) {
            const float actual = sequence_transition_alpha(frame, nb);
            assert(std::abs(actual - expected[frame]) <= 1.e-6f);
        }
        // Monotonically decreasing, endpoint exact.
        assert(sequence_transition_alpha(0, nb) == 1.f);
        assert(sequence_transition_alpha(nb - 1, nb) == 0.f);
    }
}

// Replay the sampler's stitched-sequence math on tiny [frame][2] arrays:
//   previous tail  = joined[len-nb:len]
//   current        = [current_0 ... current_{nb+Li-1}]  (transition prefix)
//   join = previous[0:len-nb] + blended + current[nb:]
// The blend is entirely inside the previous joined buffer (frames len-nb..len-1
// are overwritten and then current[nb:] is appended), so
//   stitched_length = previous_length + current_length - nb
// and no transition rows are ever added.
struct tiny_sequence {
    std::vector<std::array<float, 2>> frames;

    void blend_and_append(const std::vector<std::array<float, 2>> &previous,
                          const std::vector<std::array<float, 2>> &current,
                          std::size_t overlap) {
        frames = previous;
        assert(overlap >= 1 && overlap <= previous.size() && overlap <= current.size());
        const std::size_t start = frames.size() - overlap;
        for (std::size_t frame = 0; frame < overlap; ++frame) {
            const float alpha = kimodo::detail::sequence_transition_alpha(frame, overlap);
            for (std::size_t d = 0; d < 2; ++d)
                frames[start + frame][d] = alpha * frames[start + frame][d] +
                                           (1.f - alpha) * current[frame][d];
        }
        frames.insert(frames.end(), current.begin() + static_cast<std::ptrdiff_t>(overlap),
                      current.end());
    }
};

std::vector<std::array<float, 2>> make_frames(std::size_t count, float base) {
    std::vector<std::array<float, 2>> frames(count);
    for (std::size_t i = 0; i < count; ++i)
        frames[i] = {base + static_cast<float>(i), base - 0.5f * static_cast<float>(i)};
    return frames;
}

void test_nb_one_keeps_previous_frames() {
    // nb == 1: alpha == [1], so the overlap frame is the previous frame exactly
    // (upstream behaviour; the old 0.5/0.5 blend would move it halfway).
    tiny_sequence sequence;
    const auto previous = make_frames(6, 10.f);
    const auto current = make_frames(1 + 4, -100.f);  // 1 transition + 4 new
    sequence.blend_and_append(previous, current, 1);
    assert(sequence.frames.size() == previous.size() + current.size() - 1);
    // Prefix untouched.
    for (std::size_t i = 0; i < previous.size() - 1; ++i)
        assert(sequence.frames[i] == previous[i]);
    // The reused frame is the previous tail frame, not a blend.
    assert(sequence.frames[previous.size() - 1] == previous.back());
    // The first appended frame is current[1] (current[0] was the only blend
    // candidate and is dropped from the output).
    assert(sequence.frames[previous.size()] == current[1]);
}

void test_nb_two_and_five_endpoints() {
    // nb == 2: frame 0 keeps the previous frame, frame 1 takes the new one.
    {
        tiny_sequence sequence;
        const auto previous = make_frames(5, 1.f);
        const auto current = make_frames(2 + 3, 50.f);
        sequence.blend_and_append(previous, current, 2);
        assert(sequence.frames.size() == 5 + 5 - 2);
        assert(sequence.frames[3] == previous[3]);  // alpha 1
        assert(sequence.frames[4] == current[1]);    // alpha 0
        assert(sequence.frames[5] == current[2]);
    }
    // nb == 5: blended values are the exact convex combination.
    {
        tiny_sequence sequence;
        const auto previous = make_frames(9, 0.f);
        const auto current = make_frames(5 + 6, 100.f);
        sequence.blend_and_append(previous, current, 5);
        assert(sequence.frames.size() == 9 + 11 - 5);
        for (std::size_t frame = 0; frame < 5; ++frame) {
            const float alpha = kimodo::detail::sequence_transition_alpha(frame, 5);
            for (std::size_t d = 0; d < 2; ++d) {
                const float expected =
                    alpha * previous[4 + frame][d] + (1.f - alpha) * current[frame][d];
                assert(sequence.frames[4 + frame][d] == expected);
            }
        }
        for (std::size_t frame = 0; frame < 6; ++frame)
            assert(sequence.frames[9 + frame] == current[5 + frame]);
    }
}

void test_stitched_length_is_sum_of_segments() {
    // Chained segments: stitched length == sum(segment frames) for any
    // transition length, including nb == 1.
    // Every following segment must be longer than the transition overlap and
    // the first segment must be long enough to supply the overlap tail.
    const std::array<std::size_t, 4> segments{300, 200, 90, 70};
    for (const std::size_t overlap : {std::size_t{1}, std::size_t{2}, std::size_t{5},
                                      std::size_t{60}}) {
        assert(overlap < segments[1] && overlap < segments[2] &&
               overlap < segments[3] && overlap <= segments[0]);
        std::vector<std::array<float, 2>> joined;
        std::size_t total = 0;
        for (std::size_t index = 0; index < segments.size(); ++index) {
            total += segments[index];
            const auto current = make_frames(segments[index] + (index ? overlap : 0),
                                             static_cast<float>(index) * 1000.f);
            if (index == 0) {
                joined = current;
            } else {
                tiny_sequence sequence;
                sequence.blend_and_append(joined, current, overlap);
                joined = std::move(sequence.frames);
            }
            assert(joined.size() == total);
        }
    }
}


void test_sequence_production_paths() {
    using namespace kimodo::detail;
    auto weights_result = ggml_motion_weights::load("stub");
    assert(weights_result);
    const ggml_motion_weights &weights = **weights_result;
    const std::size_t dim = weights.motion_dim();
    const std::array<float, 4096> embedding{};
    std::vector<float> noise(10 * dim, 0.f);
    sampled_sequence_segment segment{std::span<const float>(embedding.data(), embedding.size()),
                                     std::span<const float>(noise.data(), noise.size()), 10};

    // Empty segment list and invalid parameters fail with structured errors.
    assert(!sample_motion_sequence_from_noise(weights, std::span<const sampled_sequence_segment>(), 5, 2, 2.f, 2.f));
    {
        auto result = sample_motion_sequence_from_noise(weights, std::span<const sampled_sequence_segment>(&segment, 1), 0, 2, 2.f, 2.f);
        // L-058: a single segment ignores the transition length (0 allowed).
        assert(result);
        assert(result->size() == 10 * dim);
        // Stub sampler returns normalized zeros; unnormalize(0) is the mean.
        for (std::size_t frame = 0; frame < 10; ++frame) {
            const float *row = result->data() + frame * dim;
            assert(std::abs(row[0] - 0.1f) < 1e-6f);
            assert(std::abs(row[4] + 0.05f) < 1e-6f);
            assert(std::abs(row[5] + 0.06f) < 1e-6f);
        }
    }
    {
        const std::array<sampled_sequence_segment, 2> two{segment, segment};
        auto result = sample_motion_sequence_from_noise(weights, std::span<const sampled_sequence_segment>(two), 0, 2, 2.f, 2.f);
        assert(!result && result.error().find("transition") != std::string::npos);
        auto too_long = sample_motion_sequence_from_noise(weights, std::span<const sampled_sequence_segment>(&segment, 1), 61, 2, 2.f, 2.f);
        assert(!too_long && too_long.error().find("transition") != std::string::npos);
        auto bad_heading = sample_motion_sequence_from_noise(
            weights, std::span<const sampled_sequence_segment>(&segment, 1), 5, 2, 2.f, 2.f, cfg_type::separated,
            std::numeric_limits<float>::quiet_NaN());
        assert(!bad_heading && bad_heading.error().find("heading") != std::string::npos);
    }
    // L-057: segment lengths share the 2..10000 bound.
    {
        std::vector<float> short_noise(dim, 0.f);
        sampled_sequence_segment too_short{std::span<const float>(embedding.data(), embedding.size()),
                                           std::span<const float>(short_noise.data(), short_noise.size()), 1};
        auto result = sample_motion_sequence_from_noise(weights, std::span<const sampled_sequence_segment>(&too_short, 1), 5, 2, 2.f, 2.f);
        assert(!result && result.error().find("2..10000") != std::string::npos);
    }
    // L-056: observed values and masks must be finite.
    {
        std::vector<float> observed(10 * dim, 0.f), mask(10 * dim, 1.f);
        observed[3] = std::numeric_limits<float>::quiet_NaN();
        sampled_sequence_segment bad{std::span<const float>(embedding.data(), embedding.size()),
                                     std::span<const float>(noise.data(), noise.size()), 10,
                                     std::span<const float>(observed.data(), observed.size()),
                                     std::span<const float>(mask.data(), mask.size())};
        auto result = sample_motion_sequence_from_noise(weights, std::span<const sampled_sequence_segment>(&bad, 1), 5, 2, 2.f, 2.f);
        assert(!result && result.error().find("observed contains a non-finite") != std::string::npos);
        mask[3] = std::numeric_limits<float>::infinity();
        observed[3] = 0.f;
        auto mask_bad = sample_motion_sequence_from_noise(weights, std::span<const sampled_sequence_segment>(&bad, 1), 5, 2, 2.f, 2.f);
        assert(!mask_bad && mask_bad.error().find("observed_mask contains a non-finite") != std::string::npos);
    }
    // L-054: prepare_sequence_transition clears every mask=0 cell and keeps
    // the transition mask finite 0/1 values.
    {
        std::vector<float> previous(10 * dim, 0.f);
        const std::size_t rotation_begin = 5 + 3 * 22;
        for (std::size_t frame = 0; frame < 10; ++frame) {
            float *row = previous.data() + frame * dim;
            row[0] = 0.5f * static_cast<float>(frame);
            row[1] = 1.0f;
            row[2] = -0.25f * static_cast<float>(frame);
            row[3] = 1.f;
            row[4] = 0.f;
            for (std::size_t joint = 0; joint < 22; ++joint) {
                float *rotation = row + rotation_begin + joint * 6;
                rotation[0] = 1.f;
                rotation[1] = 0.f;
                rotation[2] = 0.f;
                rotation[3] = 0.f;
                rotation[4] = 1.f;
                rotation[5] = 0.f;
            }
        }
        auto transition = prepare_sequence_transition(weights, previous, 10, 5);
        assert(transition);
        assert(transition->observed.size() == 15 * dim);
        assert(transition->observed_mask.size() == 15 * dim);
        std::size_t masked = 0, present = 0;
        for (std::size_t frame = 0; frame < 5; ++frame) {
            for (std::size_t d = 0; d < dim; ++d) {
                const std::size_t index = frame * dim + d;
                const float mask = transition->observed_mask[index];
                assert(mask == 0.f || mask == 1.f);
                if (mask == 0.f) {
                    assert(transition->observed[index] == 0.f);
                    ++masked;
                } else {
                    assert(std::isfinite(transition->observed[index]));
                    ++present;
                }
            }
        }
        assert(masked > 0 && present > 0);
        assert(std::isfinite(transition->first_heading));
        // Padded continuation rows are empty until filled by the caller.
        for (std::size_t frame = 5; frame < 15; ++frame)
            assert(transition->observed_mask[frame * dim] == 0.f);
    }
}

} // namespace

int main() {
    test_alpha_values();
    test_nb_one_keeps_previous_frames();
    test_nb_two_and_five_endpoints();
    test_stitched_length_is_sum_of_segments();
    test_sequence_production_paths();
    std::printf("sequence transition tests passed\n");
    return 0;
}
