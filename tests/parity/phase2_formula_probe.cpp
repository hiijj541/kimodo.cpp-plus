// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// T9 Phase-2 static formula probe: emits the numerical outputs of the C++
// diffusion/CFG/padding primitives (src/diffusion.cpp, which is GGML-free) so
// that tests/parity/verify_static_parity.py can compare them elementwise with
// an independent torch transcription of the upstream Python implementation
// (kimodo/model/diffusion.py, kimodo/model/cfg.py, kimodo/motion_rep/
// feature_utils.py::length_to_mask).
//
// Build (done by verify_static_parity.py):
//   g++ -std=c++23 -O2 -I <repo>/src phase2_formula_probe.cpp <repo>/src/diffusion.cpp -o probe
//
// Usage: probe OUT_DIR

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "diffusion.hpp"

namespace fs = std::filesystem;
using namespace kimodo::detail;

namespace {

void write_f32(const fs::path& path, const std::vector<float>& values) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(float)));
}

void write_u32(const fs::path& path, const std::vector<std::uint32_t>& values) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(std::uint32_t)));
}

void write_text(const fs::path& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << text;
}

std::string name_for(const char* prefix, std::uint32_t base, std::uint32_t sample, const char* suffix) {
    return std::string(prefix) + "_" + std::to_string(base) + "_" + std::to_string(sample) + suffix;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s OUT_DIR\n", argv[0]);
        return 2;
    }
    const fs::path out(argv[1]);
    fs::create_directories(out);

    // ---- 1. cosine schedule + space_timesteps --------------------------------
    const std::vector<std::pair<std::uint32_t, std::uint32_t>> schedules{{100, 100}, {100, 50}, {1000, 100}, {1000, 10}, {1000, 1000}};
    for (const auto& [base, sample] : schedules) {
        const auto result = make_cosine_schedule(base, sample);
        if (!result) {
            std::fprintf(stderr, "schedule(%u,%u) failed: %s\n", base, sample, result.error().c_str());
            return 1;
        }
        write_u32(out / name_for("schedule", base, sample, "_timesteps.u32"), result->use_timesteps);
        write_f32(out / name_for("schedule", base, sample, "_alpha.f32"), result->alpha_cumprod);
        write_f32(out / name_for("schedule", base, sample, "_alpha_prev.f32"), result->alpha_cumprod_prev);
    }

    // ---- 2. DDIM eta=0 step --------------------------------------------------
    {
        const auto schedule = make_cosine_schedule(100, 100);
        constexpr std::size_t values = 12;
        for (const std::uint32_t index : {0u, 1u, 7u, 50u, 99u}) {
            std::vector<float> x_t(values), prediction(values), output(values);
            for (std::size_t i = 0; i < values; ++i) {
                x_t[i] = 0.01f * static_cast<float>(static_cast<int>((i * 13 + index) % 19) - 9);
                prediction[i] = 0.02f * static_cast<float>(static_cast<int>((i * 7 + index) % 23) - 11);
            }
            const auto ok = ddim_step(*schedule, index, x_t.data(), prediction.data(), output.data(), values);
            if (!ok) {
                std::fprintf(stderr, "ddim_step(%u) failed: %s\n", index, ok.error().c_str());
                return 1;
            }
            write_f32(out / ("ddim_" + std::to_string(index) + "_out.f32"), output);
            if (index == 7u) {
                write_f32(out / "ddim_7_x.f32", x_t);
                write_f32(out / "ddim_7_pred.f32", prediction);
            }
        }
    }

    // ---- 3. CFG batch construction ------------------------------------------
    constexpr std::size_t batch = 2, frames = 4, dim = 6, embedding_width = 4096;
    std::vector<float> motion(batch * frames * dim), embeddings(batch * embedding_width);
    std::vector<float> observed(batch * frames * dim), observed_mask(batch * frames * dim);
    std::vector<float> headings(batch), pad_mask(batch * frames);
    for (std::size_t i = 0; i < motion.size(); ++i) {
        motion[i] = 0.01f * static_cast<float>(static_cast<int>(i % 23) - 11);
        observed[i] = 0.02f * static_cast<float>(static_cast<int>((i * 5) % 17) - 8);
        observed_mask[i] = (i % 3 == 0) ? 1.f : 0.f;
    }
    for (std::size_t i = 0; i < embeddings.size(); ++i)
        embeddings[i] = 0.001f * static_cast<float>(static_cast<int>((i * 11) % 29) - 14);
    headings[0] = 0.3f;
    headings[1] = -0.7f;
    for (std::size_t t = 0; t < frames; ++t) {
        pad_mask[t] = 1.f;
        pad_mask[frames + t] = (t < 3) ? 1.f : 0.f;
    }
    for (const cfg_type type : {cfg_type::nocfg, cfg_type::regular, cfg_type::separated}) {
        const auto result = build_cfg_batch(type, motion, embeddings, observed, observed_mask, headings, pad_mask, batch, frames, dim);
        if (!result) {
            std::fprintf(stderr, "build_cfg_batch failed: %s\n", result.error().c_str());
            return 1;
        }
        const std::string prefix = std::string("cfg_") + cfg_type_name(type);
        write_f32(out / (prefix + "_motion_and_mask.f32"), result->motion_and_mask);
        write_f32(out / (prefix + "_text.f32"), result->text);
        write_f32(out / (prefix + "_headings.f32"), result->headings);
        write_f32(out / (prefix + "_pad_mask.f32"), result->pad_mask);
        write_text(out / (prefix + "_dims.txt"),
                   std::to_string(result->multiplier) + " " + std::to_string(result->batch) + " " +
                       std::to_string(result->frames) + " " + std::to_string(result->dim));
    }
    write_f32(out / "cfg_input_motion.f32", motion);
    write_f32(out / "cfg_input_embeddings.f32", embeddings);
    write_f32(out / "cfg_input_observed.f32", observed);
    write_f32(out / "cfg_input_observed_mask.f32", observed_mask);
    write_f32(out / "cfg_input_headings.f32", headings);
    write_f32(out / "cfg_input_pad_mask.f32", pad_mask);

    // ---- 4. CFG reduction ----------------------------------------------------
    for (const cfg_type type : {cfg_type::nocfg, cfg_type::regular, cfg_type::separated}) {
        const std::size_t multiplier = cfg_batch_multiplier(type);
        std::vector<float> prediction(multiplier * batch * frames * dim);
        for (std::size_t i = 0; i < prediction.size(); ++i)
            prediction[i] = 0.05f * static_cast<float>(static_cast<int>((i * 3) % 31) - 15);
        const auto reduced = reduce_cfg(type, prediction, 2.5f, 3.5f, batch, frames, dim);
        if (!reduced) {
            std::fprintf(stderr, "reduce_cfg failed: %s\n", reduced.error().c_str());
            return 1;
        }
        write_f32(out / (std::string("reduce_") + cfg_type_name(type) + "_prediction.f32"), prediction);
        write_f32(out / (std::string("reduce_") + cfg_type_name(type) + "_out.f32"), *reduced);
    }

    // ---- 5. pad-mask validation ---------------------------------------------
    {
        std::string lines;
        const auto record = [&](const char* case_name, std::size_t b, std::size_t f, const std::vector<float>& mask) {
            std::vector<std::size_t> lengths;
            const auto result = validate_pad_mask(mask, b, f, &lengths);
            lines += case_name;
            lines += result ? "|OK" : "|ERR";
            if (result) {
                for (const std::size_t length : lengths) lines += "|" + std::to_string(length);
            } else {
                lines += "|" + result.error();
            }
            lines += "\n";
        };
        record("valid_prefix", 2, 4, {1, 1, 1, 1, 1, 1, 1, 0});
        record("hole", 1, 4, {1, 0, 1, 1});
        record("all_padding", 1, 4, {0, 0, 0, 0});
        record("non_finite", 1, 4, {1, 1, 1, std::numeric_limits<float>::quiet_NaN()});
        record("full", 2, 3, {1, 1, 1, 1, 1, 1});
        write_text(out / "pad_validation.txt", lines);
    }

    // ---- 6. attention padding bias ------------------------------------------
    {
        constexpr std::size_t prefix = 3;
        // m8: build_attention_padding_bias is now shape-validating and returns
        // std::expected (valid input here: pad_mask is [batch, frames]).
        const auto bias = build_attention_padding_bias(pad_mask, batch, frames, prefix);
        if (!bias) {
            std::fprintf(stderr, "build_attention_padding_bias failed: %s\n", bias.error().c_str());
            return 1;
        }
        write_f32(out / "attention_bias.f32", *bias);
        write_text(out / "attention_dims.txt", std::to_string(batch) + " " + std::to_string(frames) + " " + std::to_string(prefix));
        // L-094: the denoiser graph consumes the per-key [batch, seq] bias and
        // broadcasts it with ggml_repeat; emit it as well so the parity check
        // covers both the legacy full matrix and the production key layout.
        const auto key_bias = build_attention_padding_key_bias(pad_mask, batch, frames, prefix);
        if (!key_bias) {
            std::fprintf(stderr, "build_attention_padding_key_bias failed: %s\n", key_bias.error().c_str());
            return 1;
        }
        write_f32(out / "attention_key_bias.f32", *key_bias);
    }

    std::printf("formula probe OK\n");
    return 0;
}
