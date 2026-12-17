#include "motion_rep.hpp"

#include <cmath>
#include <vector>

namespace kimodo::detail {
std::expected<std::vector<float>, std::string> global_root_to_local_root(
    std::span<const float> root, std::span<const float> mask,
    std::size_t batch, std::size_t frames,
    std::span<const float> global_mean, std::span<const float> global_std,
    std::span<const float> local_mean, std::span<const float> local_std, float fps) {
    if (batch == 0 || frames == 0 || root.size() != batch*frames*5 || mask.size() != batch*frames ||
        global_mean.size() != 5 || global_std.size() != 5 || local_mean.size() != 4 || local_std.size() != 4 ||
        !std::isfinite(fps) || fps <= 0.f) return std::unexpected("invalid global-root conversion input");
    // L-032: zero std is allowed (sqrt(std^2 + eps) stays positive); only
    // non-finite statistics are invalid.
    for (float x : global_std) if (!std::isfinite(x)) return std::unexpected("invalid global root standard deviation");
    for (float x : local_std) if (!std::isfinite(x)) return std::unexpected("invalid local root standard deviation");
    // Match kimodo.motion_rep.stats.Stats: sqrt(std**2 + eps), eps=1e-5,
    // without FMA contraction (two separately rounded f32 operations).
    auto scale=[](float stddev) { volatile float squared = stddev*stddev; return std::sqrt(static_cast<float>(squared) + 1.e-5f); };
    std::vector<float> result(batch*frames*4);
    for (std::size_t b=0;b<batch;++b) {
        // Upstream: lengths = x_pad_mask.sum(-1); the velocity helpers use the
        // per-sample length, not the padded frame count.
        std::size_t length=0; for(std::size_t t=0;t<frames;++t) length += mask[b*frames+t] > .5f;
        if (length > frames) return std::unexpected("invalid root motion mask length");
        std::vector<float> angle(frames), x(frames), y(frames), z(frames);
        for (std::size_t t=0;t<frames;++t) {
            const auto p=(b*frames+t)*5;
            x[t]=root[p]*scale(global_std[0])+global_mean[0]; y[t]=root[p+1]*scale(global_std[1])+global_mean[1]; z[t]=root[p+2]*scale(global_std[2])+global_mean[2];
            angle[t]=std::atan2(root[p+4]*scale(global_std[4])+global_mean[4], root[p+3]*scale(global_std[3])+global_mean[3]);
        }
        for(std::size_t t=0;t<frames;++t) {
            // Upstream compute_vel_angle/compute_vel_xyz replace exactly the
            // last valid frame (t == length - 1) with the previous velocity;
            // padded frames t > length - 1 keep the raw diff at t (or the
            // trailing zero pad at t == frames - 1).  length 0/1 are valid:
            // length 0 has no replacement, length 1 zeroes frame 0.
            std::size_t next = t, previous = t;
            if (length != 0 && t == length - 1) {
                next = length >= 2 ? length - 1 : 0;
                previous = length >= 2 ? length - 2 : 0;
            } else if (t + 1 < frames) {
                next = t + 1;
                previous = t;
            }
            const float cos_diff=std::cos(angle[next])*std::cos(angle[previous])+std::sin(angle[next])*std::sin(angle[previous]);
            const float sin_diff=std::sin(angle[next])*std::cos(angle[previous])-std::cos(angle[next])*std::sin(angle[previous]);
            const float raw[]{fps*std::atan2(sin_diff,cos_diff), fps*(x[next]-x[previous]), fps*(z[next]-z[previous]), y[t]};
            for(std::size_t d=0;d<4;++d) result[(b*frames+t)*4+d]=(raw[d]-local_mean[d])/scale(local_std[d]);
        }
    }
    return result;
}

std::expected<std::vector<std::size_t>, std::string> pad_mask_lengths(
    std::span<const float> pad_mask, std::size_t batch, std::size_t frames) {
    if (batch == 0 || frames == 0 || pad_mask.size() != batch*frames)
        return std::unexpected("invalid attention padding mask dimensions");
    std::vector<std::size_t> lengths(batch, 0);
    for (std::size_t b=0;b<batch;++b) {
        bool ended = false;
        std::size_t length = 0;
        for (std::size_t t=0;t<frames;++t) {
            const float value = pad_mask[b*frames+t];
            if (!std::isfinite(value))
                return std::unexpected("attention padding mask contains a non-finite value");
            const bool valid = value > 0.5f;
            if (valid && ended)
                return std::unexpected("attention padding mask must be a contiguous prefix (sample " +
                                       std::to_string(b) + ")");
            if (valid) ++length;
            else ended = true;
        }
        if (length == 0)
            return std::unexpected("attention padding mask leaves a sample with no valid frames");
        lengths[b] = length;
    }
    return lengths;
}

namespace {
std::expected<void, std::string> affine_features_in_place(
    std::span<float> values, std::size_t rows,
    std::span<const float> mean, std::span<const float> stddevs, float eps,
    bool normalize) {
    const std::size_t width = mean.size();
    if (rows == 0 || width == 0 || stddevs.size() != mean.size() || values.size() != rows*width)
        return std::unexpected("invalid feature normalization dimensions");
    if (!std::isfinite(eps) || eps < 0.f)
        return std::unexpected("invalid feature normalization epsilon");
    std::vector<float> scale(width);
    for (std::size_t d=0;d<width;++d) {
        if (!std::isfinite(mean[d]) || !std::isfinite(stddevs[d]))
            return std::unexpected("feature normalization statistics must be finite");
        // volatile prevents FMA contraction of stddev*stddev + eps on aarch64:
        // upstream computes the square and the epsilon addition separately.
        volatile float squared = stddevs[d]*stddevs[d];
        scale[d] = std::sqrt(static_cast<float>(squared) + eps);
        if (!(scale[d] > 0.f))
            return std::unexpected("feature normalization standard deviation is invalid");
    }
    for (const float value : values)
        if (!std::isfinite(value))
            return std::unexpected("feature normalization values must be finite");
    for (std::size_t row=0;row<rows;++row)
        for (std::size_t d=0;d<width;++d) {
            const float value = values[row*width+d];
            if (normalize) {
                values[row*width+d] = (value - mean[d]) / scale[d];
            } else {
                // Separate multiply and add match the two PyTorch elementwise
                // kernels; volatile prevents FMA contraction on aarch64.
                volatile float scaled = value * scale[d];
                values[row*width+d] = static_cast<float>(scaled) + mean[d];
            }
        }
    return {};
}
} // namespace

std::expected<void, std::string> normalize_features_in_place(
    std::span<float> values, std::size_t rows,
    std::span<const float> mean, std::span<const float> stddevs, float eps) {
    return affine_features_in_place(values, rows, mean, stddevs, eps, true);
}

std::expected<void, std::string> unnormalize_features_in_place(
    std::span<float> values, std::size_t rows,
    std::span<const float> mean, std::span<const float> stddevs, float eps) {
    return affine_features_in_place(values, rows, mean, stddevs, eps, false);
}

std::expected<std::vector<float>, std::string> normalize_features(
    std::span<const float> values, std::size_t rows,
    std::span<const float> mean, std::span<const float> stddevs, float eps) {
    std::vector<float> result(values.begin(), values.end());
    const std::expected<void, std::string> applied =
        normalize_features_in_place(result, rows, mean, stddevs, eps);
    if (!applied) return std::unexpected(applied.error());
    return result;
}

std::expected<std::vector<float>, std::string> unnormalize_features(
    std::span<const float> values, std::size_t rows,
    std::span<const float> mean, std::span<const float> stddevs, float eps) {
    std::vector<float> result(values.begin(), values.end());
    const std::expected<void, std::string> applied =
        unnormalize_features_in_place(result, rows, mean, stddevs, eps);
    if (!applied) return std::unexpected(applied.error());
    return result;
}
} // namespace kimodo::detail
