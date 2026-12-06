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

#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <utility>
#include <vector>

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

} // namespace

int main() {
    test_alpha_values();
    test_nb_one_keeps_previous_frames();
    test_nb_two_and_five_endpoints();
    test_stitched_length_is_sum_of_segments();
    std::printf("sequence transition tests passed\n");
    return 0;
}
