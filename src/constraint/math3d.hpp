// SPDX-FileCopyrightText: Copyright (c) 2026 LocalAI authors.
// SPDX-FileCopyrightText: Portions derived from NVIDIA Kimodo, Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Small fixed-size 3D math for the Kimodo constraint-conditioning port.
//
// Exact port of the upstream rotation helpers that the constraint path uses
// (upstream kimodo/geometry.py and kimodo/motion_rep/feature_utils.py):
//
//   * axis-angle -> rotation matrix (Rodrigues form, exact upstream formula)
//   * rotation matrix -> 6D continuous representation and back
//   * quaternion <-> matrix, matrix -> axis-angle
//   * Y-axis heading rotation, hip-vector heading angle
//   * 3x3 matrix multiply / transpose / matrix-vector products
//
// PRECISION: everything is float (f32). Upstream performs these operations on
// f32 tensors in the real pipeline (the motion representation and decoded
// rotations are f32), and its geometry helpers never promote to double, so
// float is the faithful choice. The golden tests compare against upstream torch
// f32 results. Only scalar literals (pi, epsilon) are typed literally, as
// upstream does.
//
// Storage: mat3 is row-major m[r * 3 + c]. Upstream tensors are row-major too
// (matrix[..., r, c]), so 9-float buffers are directly interchangeable with the
// FK / 30<->77 conversion data layout.

#pragma once

#include <array>
#include <cmath>
#include <cstddef>

namespace kimodo::detail {

struct vec3 {
    float x = 0.0F;
    float y = 0.0F;
    float z = 0.0F;

    friend constexpr vec3 operator+(const vec3& a, const vec3& b) noexcept {
        return vec3{a.x + b.x, a.y + b.y, a.z + b.z};
    }
    friend constexpr vec3 operator-(const vec3& a, const vec3& b) noexcept {
        return vec3{a.x - b.x, a.y - b.y, a.z - b.z};
    }
    friend constexpr vec3 operator*(const vec3& a, float scale) noexcept {
        return vec3{a.x * scale, a.y * scale, a.z * scale};
    }
    friend constexpr vec3 operator*(float scale, const vec3& a) noexcept { return a * scale; }
    friend constexpr vec3 operator-(const vec3& a) noexcept { return vec3{-a.x, -a.y, -a.z}; }
};

struct quat {
    // Real part first: (w, x, y, z), matching upstream kimodo/geometry.py.
    float w = 1.0F;
    float x = 0.0F;
    float y = 0.0F;
    float z = 0.0F;
};

struct mat3 {
    // Row-major: m[r * 3 + c].
    std::array<float, 9> m{1.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.0F, 1.0F};

    [[nodiscard]] static constexpr mat3 identity() noexcept { return mat3{}; }

    [[nodiscard]] constexpr float& operator()(std::size_t row, std::size_t col) noexcept {
        return m[row * 3 + col];
    }
    [[nodiscard]] constexpr float operator()(std::size_t row, std::size_t col) const noexcept {
        return m[row * 3 + col];
    }
    [[nodiscard]] constexpr const float* data() const noexcept { return m.data(); }
    [[nodiscard]] constexpr float* data() noexcept { return m.data(); }

    // Flat span-style access used by the FK / conversion buffers: the 9 floats are
    // the row-major matrix elements.
    [[nodiscard]] static constexpr mat3 from_row_major(const float* values) noexcept {
        mat3 result{};
        for (std::size_t index = 0; index < 9; ++index) {
            result.m[index] = values[index];
        }
        return result;
    }
    constexpr void store_row_major(float* out) const noexcept {
        for (std::size_t index = 0; index < 9; ++index) {
            out[index] = m[index];
        }
    }
};

// ---------------------------------------------------------------------------
// Basic vector / matrix algebra (f32, no promotion to double).
// ---------------------------------------------------------------------------

[[nodiscard]] constexpr float dot(const vec3& a, const vec3& b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

[[nodiscard]] constexpr vec3 cross(const vec3& a, const vec3& b) noexcept {
    return vec3{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

[[nodiscard]] inline float norm(const vec3& v) noexcept {
    // torch.norm on an f32 3-vector: sqrt(x*x + y*y + z*z), f32 throughout.
    return std::sqrt(dot(v, v));
}

// Matrix product a @ b (row-major).
[[nodiscard]] constexpr mat3 mat3_mul(const mat3& a, const mat3& b) noexcept {
    mat3 result{};
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t col = 0; col < 3; ++col) {
            result(row, col) = a(row, 0) * b(0, col) + a(row, 1) * b(1, col) + a(row, 2) * b(2, col);
        }
    }
    return result;
}

// Matrix-vector product m @ v.
[[nodiscard]] constexpr vec3 mat3_vec3_mul(const mat3& m, const vec3& v) noexcept {
    return vec3{
        m(0, 0) * v.x + m(0, 1) * v.y + m(0, 2) * v.z,
        m(1, 0) * v.x + m(1, 1) * v.y + m(1, 2) * v.z,
        m(2, 0) * v.x + m(2, 1) * v.y + m(2, 2) * v.z,
    };
}

[[nodiscard]] constexpr mat3 transpose(const mat3& m) noexcept {
    mat3 result{};
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t col = 0; col < 3; ++col) {
            result(col, row) = m(row, col);
        }
    }
    return result;
}

// ---------------------------------------------------------------------------
// Rotation conversions (upstream kimodo/geometry.py, exact formulas).
// ---------------------------------------------------------------------------

// Y-axis rotation matrix from an angle in radians:
//   row-major [[cos, 0, sin], [0, 1, 0], [-sin, 0, cos]]
// (upstream geometry.angle_to_Y_rotation_matrix). This is also the world-frame
// heading rotation used by the motion representation.
[[nodiscard]] inline mat3 angle_to_Y_rotation_matrix(float angle) noexcept {
    const float cos_angle = std::cos(angle);
    const float sin_angle = std::sin(angle);
    mat3 rotation{};
    rotation(0, 0) = cos_angle;
    rotation(0, 1) = 0.0F;
    rotation(0, 2) = sin_angle;
    rotation(1, 0) = 0.0F;
    rotation(1, 1) = 1.0F;
    rotation(1, 2) = 0.0F;
    rotation(2, 0) = -sin_angle;
    rotation(2, 1) = 0.0F;
    rotation(2, 2) = cos_angle;
    return rotation;
}

// Axis-angle -> rotation matrix via Rodrigues' formula, exact upstream
// kimodo/geometry.py axis_angle_to_matrix:
//     angle = ||aa||;  axis = aa / (angle + 1e-6)
//     R = I + sin(angle) * [axis]_x + (1 - cos(angle)) * [axis]_x^2
// Note the upstream 1e-6 epsilon in the axis normalisation is intentionally
// preserved (it makes the map slightly non-invariant at tiny angles, and parity
// with upstream requires reproducing that).
[[nodiscard]] inline mat3 axis_angle_to_matrix(const vec3& axis_angle) noexcept {
    constexpr float kEps = 1e-6F;
    const float angle = norm(axis_angle);
    const float scale = angle + kEps;
    const vec3 axis{axis_angle.x / scale, axis_angle.y / scale, axis_angle.z / scale};

    const float x = axis.x;
    const float y = axis.y;
    const float z = axis.z;

    // Skew-symmetric cross-product matrix.
    mat3 skew{};
    skew(0, 0) = 0.0F;
    skew(0, 1) = -z;
    skew(0, 2) = y;
    skew(1, 0) = z;
    skew(1, 1) = 0.0F;
    skew(1, 2) = -x;
    skew(2, 0) = -y;
    skew(2, 1) = x;
    skew(2, 2) = 0.0F;

    const mat3 skew_squared = mat3_mul(skew, skew);
    const float sin_angle = std::sin(angle);
    const float one_minus_cos = 1.0F - std::cos(angle);

    mat3 rotation = mat3::identity();
    for (std::size_t index = 0; index < 9; ++index) {
        rotation.m[index] = rotation.m[index] + sin_angle * skew.m[index] + one_minus_cos * skew_squared.m[index];
    }
    return rotation;
}

// Rotation matrix -> 6D continuous representation: the first two COLUMNS
// (upstream geometry.matrix_to_cont6d concatenates matrix[..., 0] and
// matrix[..., 1], and torch's last-dim index selects columns).
[[nodiscard]] constexpr std::array<float, 6> matrix_to_cont6d(const mat3& rotation) noexcept {
    return std::array<float, 6>{
        rotation(0, 0), rotation(1, 0), rotation(2, 0),
        rotation(0, 1), rotation(1, 1), rotation(2, 1),
    };
}

// 6D continuous representation -> rotation matrix, Gram-Schmidt on the two
// columns (upstream geometry.cont6d_to_matrix).
[[nodiscard]] inline mat3 cont6d_to_matrix(const std::array<float, 6>& cont6d) noexcept {
    vec3 x_raw{cont6d[0], cont6d[1], cont6d[2]};
    const vec3 y_raw{cont6d[3], cont6d[4], cont6d[5]};

    // Direct division matches upstream torch elementwise `x / torch.norm(x)`
    // bit-for-bit; multiplying by a precomputed reciprocal rounds differently.
    const float x_length = norm(x_raw);
    vec3 x{x_raw.x / x_length, x_raw.y / x_length, x_raw.z / x_length};
    vec3 z = cross(x, y_raw);
    const float z_length = norm(z);
    z = vec3{z.x / z_length, z.y / z_length, z.z / z_length};
    const vec3 y = cross(z, x);

    mat3 rotation{};
    rotation(0, 0) = x.x;
    rotation(1, 0) = x.y;
    rotation(2, 0) = x.z;
    rotation(0, 1) = y.x;
    rotation(1, 1) = y.y;
    rotation(2, 1) = y.z;
    rotation(0, 2) = z.x;
    rotation(1, 2) = z.y;
    rotation(2, 2) = z.z;
    return rotation;
}

// Quaternion (w, x, y, z) -> rotation matrix (upstream geometry.quaternion_to_matrix).
[[nodiscard]] constexpr mat3 quaternion_to_matrix(const quat& q) noexcept {
    const float r = q.w;
    const float i = q.x;
    const float j = q.y;
    const float k = q.z;
    const float two_s = 2.0F / (r * r + i * i + j * j + k * k);

    mat3 rotation{};
    rotation(0, 0) = 1.0F - two_s * (j * j + k * k);
    rotation(0, 1) = two_s * (i * j - k * r);
    rotation(0, 2) = two_s * (i * k + j * r);
    rotation(1, 0) = two_s * (i * j + k * r);
    rotation(1, 1) = 1.0F - two_s * (i * i + k * k);
    rotation(1, 2) = two_s * (j * k - i * r);
    rotation(2, 0) = two_s * (i * k - j * r);
    rotation(2, 1) = two_s * (j * k + i * r);
    rotation(2, 2) = 1.0F - two_s * (i * i + j * j);
    return rotation;
}

// Rotation matrix -> quaternion, exact upstream geometry.matrix_to_quaternion
// (Herter-style branch selection: build four candidates from the matrix and
// pick the one indexed by argmax(q_abs), with the 0.1 divisor floor).
[[nodiscard]] inline quat matrix_to_quaternion(const mat3& rotation) noexcept {
    const float m00 = rotation(0, 0);
    const float m01 = rotation(0, 1);
    const float m02 = rotation(0, 2);
    const float m10 = rotation(1, 0);
    const float m11 = rotation(1, 1);
    const float m12 = rotation(1, 2);
    const float m20 = rotation(2, 0);
    const float m21 = rotation(2, 1);
    const float m22 = rotation(2, 2);

    // q_abs = sqrt(max(0, .)) of the four diagonal combinations.
    auto sqrt_positive_part = [](float value) noexcept {
        // Upstream _sqrt_positive_part: torch.sqrt(x * (x > 0)).  The
        // multiplication preserves NaN (NaN * 0 = NaN) instead of clamping
        // NaN to zero and silently producing a finite quaternion.
        return std::sqrt(value * (value > 0.0F ? 1.0F : 0.0F));
    };
    std::array<float, 4> q_abs{
        sqrt_positive_part(1.0F + m00 + m11 + m22),
        sqrt_positive_part(1.0F + m00 - m11 - m22),
        sqrt_positive_part(1.0F - m00 + m11 - m22),
        sqrt_positive_part(1.0F - m00 - m11 + m22),
    };

    std::array<std::array<float, 4>, 4> candidates{};
    candidates[0] = {q_abs[0] * q_abs[0], m21 - m12, m02 - m20, m10 - m01};
    candidates[1] = {m21 - m12, q_abs[1] * q_abs[1], m10 + m01, m02 + m20};
    candidates[2] = {m02 - m20, m10 + m01, q_abs[2] * q_abs[2], m12 + m21};
    candidates[3] = {m10 - m01, m20 + m02, m21 + m12, q_abs[3] * q_abs[3]};

    // torch.argmax returns the first maximal index.
    std::size_t best = 0;
    for (std::size_t index = 1; index < 4; ++index) {
        if (q_abs[index] > q_abs[best]) {
            best = index;
        }
    }
    // max(flr) with flr = 0.1 floors the divisor.
    float divisor = q_abs[best];
    if (divisor < 0.1F) {
        divisor = 0.1F;
    }
    const float two_divisor = 2.0F * divisor;

    return quat{
        candidates[best][0] / two_divisor,
        candidates[best][1] / two_divisor,
        candidates[best][2] / two_divisor,
        candidates[best][3] / two_divisor,
    };
}

// Quaternion -> axis-angle with upstream's sign canonicalisation and small-angle
// branch (upstream geometry.quaternion_to_axis_angle).
[[nodiscard]] inline vec3 quaternion_to_axis_angle(const quat& input) noexcept {
    constexpr float kEps = 1e-6F;
    quat q = input;

    // Canonical form: prefer w > 0; when w is ~0 prefer the first xyz component > 0.
    const bool w_negative = q.w < -kEps;
    const bool w_tiny = std::fabs(q.w) <= kEps;
    const bool should_flip = w_negative || (w_tiny && q.x < 0.0F);
    if (should_flip) {
        q = quat{-q.w, -q.x, -q.y, -q.z};
    }

    const vec3 xyz{q.x, q.y, q.z};
    const float sin_half_angle = norm(xyz);
    const float angle = 2.0F * std::atan2(sin_half_angle, q.w);

    const bool small_angle = std::fabs(sin_half_angle) < kEps;
    const float clamped = sin_half_angle < kEps ? kEps : sin_half_angle;
    const float scale = small_angle ? 2.0F : angle / clamped;
    return xyz * scale;
}

// Rotation matrix -> axis-angle (upstream matrix_to_axis_angle goes through the
// quaternion for numerical stability).
[[nodiscard]] inline vec3 matrix_to_axis_angle(const mat3& rotation) noexcept {
    return quaternion_to_axis_angle(matrix_to_quaternion(rotation));
}

// ---------------------------------------------------------------------------
// Heading helpers (upstream kimodo/motion_rep/feature_utils.py
// compute_heading_angle: atan2(diff[z], -diff[x]) for diff = right_hip - left_hip).
// ---------------------------------------------------------------------------

[[nodiscard]] inline float heading_angle(const vec3& right_hip_position, const vec3& left_hip_position) noexcept {
    const vec3 diff = right_hip_position - left_hip_position;
    return std::atan2(diff.z, -diff.x);
}

// (cos(heading), sin(heading)) as used by the upstream global_root_heading feature.
[[nodiscard]] inline std::array<float, 2> heading_cos_sin(const vec3& right_hip_position,
                                                          const vec3& left_hip_position) noexcept {
    const float angle = heading_angle(right_hip_position, left_hip_position);
    return std::array<float, 2>{std::cos(angle), std::sin(angle)};
}

} // namespace kimodo::detail
