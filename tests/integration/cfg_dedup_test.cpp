// Model-free unit tests for deduplicate_cfg_rows (P1-1 / audit 74d63db).
//
// The CFG batch deduplication collapses byte-identical rows before the costly
// two-stage transformer pass and expands the predictions back.  These tests
// pin the mapping (first-occurrence order, row_to_unique), the byte-exact row
// identity rules (including signed zero / NaN payload conservatism), and the
// default separated/regular/nocfg shapes built by build_cfg_batch.

#include "cfg_dedup.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using kimodo::cfg_type;
using kimodo::detail::build_cfg_batch;
using kimodo::detail::cfg_batch;
using kimodo::detail::cfg_row_dedup;
using kimodo::detail::deduplicate_cfg_rows;

void require(bool condition, const std::string &message) {
    if (!condition) throw std::runtime_error(message);
}

template <class T>
void require_expected(const std::expected<T, std::string> &value, const char *label) {
    if (!value) throw std::runtime_error(std::string(label) + ": " + value.error());
}

cfg_batch blank_batch(std::size_t rows, std::size_t frames, std::size_t dim) {
    cfg_batch prepared;
    prepared.type = cfg_type::separated;
    prepared.multiplier = 1;
    prepared.batch = rows;
    prepared.frames = frames;
    prepared.dim = dim;
    prepared.motion_and_mask.assign(rows * frames * 2 * dim, 0.f);
    prepared.text.assign(rows * 4096, 0.f);
    prepared.headings.assign(rows, 0.f);
    prepared.pad_mask.assign(rows * frames, 1.f);
    return prepared;
}

std::vector<float> smooth_timesteps(std::size_t rows) {
    std::vector<float> timesteps(rows);
    for (std::size_t row = 0; row < rows; ++row) timesteps[row] = 100.f * static_cast<float>(row);
    return timesteps;
}

cfg_row_dedup dedup_with(const cfg_batch &prepared, std::initializer_list<float> timesteps,
                         std::size_t rows, std::size_t frames, std::size_t dim) {
    const std::vector<float> values(timesteps);
    return deduplicate_cfg_rows(prepared, values, rows, frames, dim);
}

void expect_mapping(const cfg_row_dedup &dedup, const std::vector<std::size_t> &unique,
                    const std::vector<std::size_t> &mapping, const std::string &label) {
    require(dedup.unique_rows == unique, label + ": unique_rows mismatch");
    require(dedup.row_to_unique == mapping, label + ": row_to_unique mismatch");
    require(dedup.unique_rows.size() == unique.size(), label + ": unique size mismatch");
}

void test_identity_and_single_row() {
    cfg_batch one = blank_batch(1, 2, 3);
    auto times = smooth_timesteps(1);
    expect_mapping(deduplicate_cfg_rows(one, times, 1, 2, 3), {0}, {0}, "single row");

    cfg_batch identical = blank_batch(4, 2, 3);
    times = smooth_timesteps(4);
    std::fill(times.begin(), times.end(), 7.f);
    expect_mapping(deduplicate_cfg_rows(identical, times, 4, 2, 3), {0}, {0, 0, 0, 0},
                   "four identical rows");

    // Two interleaved duplicate classes: A, A, B, A, B.
    cfg_batch interleaved = blank_batch(5, 2, 3);
    times = smooth_timesteps(5);
    std::fill(times.begin(), times.end(), 7.f);
    for (std::size_t row : {2u, 4u}) interleaved.text[row * 4096 + 5] = 3.f;
    expect_mapping(deduplicate_cfg_rows(interleaved, times, 5, 2, 3), {0, 2}, {0, 0, 1, 0, 1},
                   "interleaved duplicate classes");
}

void test_every_row_field_is_part_of_the_key() {
    const std::size_t rows = 2, frames = 2, dim = 3;
    auto base_rows = [] {
        cfg_batch batch = blank_batch(2, 2, 3);
        const std::size_t motion_stride = 2 * 2 * 3;
        for (std::size_t i = 0; i < motion_stride; ++i) {
            const float value = 0.01f * static_cast<float>(i);
            batch.motion_and_mask[i] = value;
            batch.motion_and_mask[motion_stride + i] = value;
        }
        for (std::size_t i = 0; i < 4096; ++i) {
            const float value = 0.02f * static_cast<float>(i % 41);
            batch.text[i] = value;
            batch.text[4096 + i] = value;
        }
        batch.headings = {0.25f, 0.25f};
        batch.pad_mask = {1.f, 0.f, 1.f, 0.f};
        return batch;
    };
    auto base_times = std::vector<float>{10.f, 10.f};

    auto check_difference = [&](const cfg_batch &batch, const std::vector<float> &times,
                                const std::string &label) {
        const auto dedup = deduplicate_cfg_rows(batch, times, rows, frames, dim);
        expect_mapping(dedup, {0, 1}, {0, 1}, label + " must not collapse");
    };

    {
        auto batch = base_rows();
        batch.motion_and_mask[frames * 2 * dim + 1] += 1.f;
        check_difference(batch, base_times, "motion_and_mask");
    }
    {
        auto batch = base_rows();
        batch.text[4096 + 7] += 1.f;
        check_difference(batch, base_times, "text embedding");
    }
    {
        auto batch = base_rows();
        batch.headings[1] = 0.5f;
        check_difference(batch, base_times, "heading");
    }
    {
        auto batch = base_rows();
        batch.pad_mask[frames + 0] = 0.f;
        check_difference(batch, base_times, "pad_mask");
    }
    {
        auto batch = base_rows();
        auto times = base_times;
        times[1] = 11.f;
        check_difference(batch, times, "timestep");
    }
    {
        // Byte identity is deliberately conservative: -0.0f vs +0.0f is not
        // collapsed even though the numeric values compare equal.
        auto reference = base_rows();
        for (std::size_t i = 0; i < frames * 2 * dim; ++i) {
            reference.motion_and_mask[i] = 0.f;
            reference.motion_and_mask[frames * 2 * dim + i] = 0.f;
        }
        reference.motion_and_mask[0] = 0.f;
        reference.motion_and_mask[frames * 2 * dim] = -0.0f;
        check_difference(reference, base_times, "signed zero");
    }
    {
        auto batch = base_rows();
        for (std::size_t row : {0u, 1u})
            for (std::size_t i = 0; i < frames * 2 * dim; ++i)
                batch.motion_and_mask[row * frames * 2 * dim + i] = 0.f;
        const float nan_a = std::numeric_limits<float>::quiet_NaN();
        batch.motion_and_mask[0] = nan_a;
        batch.motion_and_mask[frames * 2 * dim] = nan_a;
        // Same NaN bytes => identical; a different quiet-NaN payload differs.
        expect_mapping(deduplicate_cfg_rows(batch, base_times, rows, frames, dim), {0}, {0, 0},
                       "same NaN payload");
        std::uint32_t bits = 0;
        std::memcpy(&bits, &nan_a, sizeof(bits));
        bits |= 1u;
        float nan_b = 0.f;
        std::memcpy(&nan_b, &bits, sizeof(nan_b));
        batch.motion_and_mask[frames * 2 * dim] = nan_b;
        expect_mapping(deduplicate_cfg_rows(batch, base_times, rows, frames, dim), {0, 1}, {0, 1},
                       "different NaN payload");
    }
}

void test_build_cfg_batch_separated_default_shape() {
    const std::size_t frames = 2, dim = 3;
    std::vector<float> motion(1 * frames * dim);
    for (std::size_t i = 0; i < motion.size(); ++i) motion[i] = 0.1f * static_cast<float>(i + 1);
    std::vector<float> embedding(4096);
    for (std::size_t i = 0; i < embedding.size(); ++i) embedding[i] = 0.001f * static_cast<float>(i % 97);
    std::vector<float> headings{0.75f};
    auto built = build_cfg_batch(cfg_type::separated, motion, embedding, {}, {}, headings, {}, 1, frames, dim);
    require_expected(built, "build_cfg_batch separated failed: ");
    require(built->multiplier == 3 && built->motion_and_mask.size() == 3 * frames * 2 * dim,
            "separated batch shape");
    require(std::memcmp(built->motion_and_mask.data() + frames * 2 * dim,
                        built->motion_and_mask.data() + 2 * frames * 2 * dim,
                        frames * 2 * dim * sizeof(float)) == 0,
            "constraint and unconditional branches should share motion/mask when unconstrained");
    require(std::memcmp(built->text.data() + 4096, built->text.data() + 2 * 4096,
                        4096 * sizeof(float)) == 0,
            "constraint and unconditional branches should share zero text");
    const auto times = std::vector<float>{123.f, 123.f, 123.f};
    const auto dedup = deduplicate_cfg_rows(*built, times, 3, frames, dim);
    expect_mapping(dedup, {0, 1}, {0, 1, 1}, "separated unconstrained 3->2");
}

void test_build_cfg_batch_shapes() {
    const std::size_t frames = 2, dim = 3;
    auto make_motion = [&](std::size_t batch) {
        std::vector<float> values(batch * frames * dim);
        for (std::size_t i = 0; i < values.size(); ++i)
            values[i] = 0.05f * static_cast<float>((i * 7 + 3) % 23) - 0.4f;
        return values;
    };
    auto make_embedding = [&](std::size_t batch) {
        std::vector<float> values(batch * 4096);
        for (std::size_t i = 0; i < values.size(); ++i)
            values[i] = 0.001f * static_cast<float>((i * 13 + 5) % 31 - 15);
        return values;
    };

    // separated batch=2 with distinct embeddings/motion: rows
    // [text0,text1, con0,con1, unc0,unc1] -> uncond duplicates constraint rows.
    {
        const std::size_t batch = 2;
        auto motion = make_motion(batch);
        auto embedding = make_embedding(batch);
        std::vector<float> headings{0.1f, -0.2f};
        std::vector<float> pad_mask{1.f, 0.f, 1.f, 1.f};
        auto built = build_cfg_batch(cfg_type::separated, motion, embedding, {}, {}, headings,
                                     pad_mask, batch, frames, dim);
        require_expected(built, "separated batch=2 failed: ");
        // The denoiser broadcasts one timestep per batch sample across CFG
        // branches: [t0, t1, t0, t1, t0, t1].
        const std::vector<float> times{10.f, 20.f, 10.f, 20.f, 10.f, 20.f};
        expect_mapping(deduplicate_cfg_rows(*built, times, 6, frames, dim),
                       {0, 1, 2, 3}, {0, 1, 2, 3, 2, 3}, "separated batch=2 distinct");
    }
    // separated batch=2 identical samples: [T0,T0,C0,C0,U0,U0] -> two classes.
    {
        const std::size_t batch = 2;
        const auto motion_once = make_motion(1);
        auto motion = motion_once;
        motion.insert(motion.end(), motion_once.begin(), motion_once.end());
        const auto embedding_once = make_embedding(1);
        auto embedding = embedding_once;
        embedding.insert(embedding.end(), embedding_once.begin(), embedding_once.end());
        std::vector<float> headings{0.1f, 0.1f};
        std::vector<float> pad_mask{1.f, 0.f, 1.f, 0.f};
        auto built = build_cfg_batch(cfg_type::separated, motion, embedding, {}, {}, headings,
                                     pad_mask, batch, frames, dim);
        require_expected(built, "separated identical batch=2 failed: ");
        // Both batch samples are identical, so the two text rows are one
        // class ([0,0]) and the constraint/unconditional rows another
        // ([1,1,1,1]); unique first occurrences are rows 0 and 2.
        const std::vector<float> times(6, 42.f);
        expect_mapping(deduplicate_cfg_rows(*built, times, 6, frames, dim), {0, 2},
                       {0, 0, 1, 1, 1, 1}, "separated batch=2 identical samples");
    }
    // regular with a non-zero embedding: conditional vs unconditional differ.
    {
        auto motion = make_motion(1);
        auto embedding = make_embedding(1);
        std::vector<float> headings{0.3f};
        auto built = build_cfg_batch(cfg_type::regular, motion, embedding, {}, {}, headings, {},
                                     1, frames, dim);
        require_expected(built, "regular failed: ");
        require(built->multiplier == 2, "regular multiplier");
        expect_mapping(dedup_with(*built, {5.f, 5.f}, 2, frames, dim), {0, 1}, {0, 1},
                       "regular non-zero embedding");
    }
    // regular with a zero embedding and no observed mask: rows coincide.
    {
        auto motion = make_motion(1);
        std::vector<float> embedding(4096, 0.f);
        std::vector<float> headings{0.3f};
        auto built = build_cfg_batch(cfg_type::regular, motion, embedding, {}, {}, headings, {},
                                     1, frames, dim);
        require_expected(built, "regular zero embedding failed: ");
        expect_mapping(dedup_with(*built, {5.f, 5.f}, 2, frames, dim), {0}, {0, 0},
                       "regular zero embedding collapses");
    }
    // nocfg preserves all rows; identical rows collapse, differing rows do not.
    {
        auto motion = make_motion(2);
        auto embedding = make_embedding(2);
        std::vector<float> headings{0.1f, 0.2f};
        auto built = build_cfg_batch(cfg_type::nocfg, motion, embedding, {}, {}, headings, {},
                                     2, frames, dim);
        require_expected(built, "nocfg failed: ");
        require(built->multiplier == 1, "nocfg multiplier");
        expect_mapping(dedup_with(*built, {5.f, 6.f}, 2, frames, dim), {0, 1}, {0, 1},
                       "nocfg distinct rows");
        const auto motion_single = make_motion(1);
        auto motion_once = motion_single;
        motion_once.insert(motion_once.end(), motion_single.begin(), motion_single.end());
        const auto embedding_single = make_embedding(1);
        auto embedding_once = embedding_single;
        embedding_once.insert(embedding_once.end(), embedding_single.begin(), embedding_single.end());
        auto duplicate = build_cfg_batch(cfg_type::nocfg, motion_once, embedding_once, {}, {},
                                         std::vector<float>{0.1f, 0.1f}, {}, 2, frames, dim);
        require_expected(duplicate, "nocfg duplicate failed");
        expect_mapping(dedup_with(*duplicate, {5.f, 5.f}, 2, frames, dim), {0}, {0, 0},
                       "nocfg identical rows collapse");
    }
    // Observed/mask constraint branch becomes distinct from text/uncond.
    {
        auto motion = make_motion(1);
        auto embedding = make_embedding(1);
        std::vector<float> observed = motion;
        for (float &value : observed) value += 0.25f;
        std::vector<float> observed_mask(frames * dim, 1.f);
        std::vector<float> headings{0.1f};
        auto built = build_cfg_batch(cfg_type::separated, motion, embedding, observed,
                                     observed_mask, headings, {}, 1, frames, dim);
        require_expected(built, "separated constrained failed: ");
        auto times = std::vector<float>(3, 9.f);
        expect_mapping(deduplicate_cfg_rows(*built, times, 3, frames, dim), {0, 1, 2}, {0, 1, 2},
                       "separated constrained keeps all three rows");
    }
}

} // namespace

int main() try {
    test_identity_and_single_row();
    test_every_row_field_is_part_of_the_key();
    test_build_cfg_batch_separated_default_shape();
    test_build_cfg_batch_shapes();
    std::printf("cfg_dedup_test: all tests passed\n");
    return 0;
} catch (const std::exception &error) {
    std::fprintf(stderr, "cfg_dedup_test FAILED: %s\n", error.what());
    return 1;
}
