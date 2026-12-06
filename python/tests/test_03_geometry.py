"""Smoke test 03: rotation/representation conversions in kimodo.geometry."""
import numpy as np
import pytest
import torch

from kimodo.geometry import (
    angle_to_Y_rotation_matrix,
    axis_angle_to_matrix,
    cont6d_to_matrix,
    matrix_to_axis_angle,
    matrix_to_cont6d,
    matrix_to_quaternion,
    quaternion_to_axis_angle,
    quaternion_to_matrix,
)


def _random_axis_angle(num: int, seed: int = 0, scale: float = 2.5) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    axis = torch.nn.functional.normalize(torch.randn(num, 3, generator=g), dim=-1)
    angle = torch.rand(num, 1, generator=g) * scale
    return axis * angle


def test_angle_to_Y_rotation_matrix():
    angle = torch.tensor(np.pi / 2, dtype=torch.float32)
    mat = angle_to_Y_rotation_matrix(angle)
    assert tuple(mat.shape) == (3, 3)
    x_axis = torch.tensor([1.0, 0.0, 0.0])
    rotated = mat @ x_axis
    assert torch.allclose(rotated, torch.tensor([0.0, 0.0, -1.0]), atol=1e-6)

    batch = angle_to_Y_rotation_matrix(torch.tensor([0.0, np.pi / 2]))
    assert tuple(batch.shape) == (2, 3, 3)
    assert torch.allclose(batch[0], torch.eye(3), atol=1e-6)
    assert torch.allclose(batch[1], mat, atol=1e-6)


def test_axis_angle_matrix_roundtrip():
    aa = _random_axis_angle(64)
    mat = axis_angle_to_matrix(aa)
    assert tuple(mat.shape) == (64, 3, 3)
    # orthonormal rotation matrices
    eye = torch.eye(3).expand(64, 3, 3)
    assert torch.allclose(mat.transpose(-1, -2) @ mat, eye, atol=1e-5)
    assert torch.allclose(torch.linalg.det(mat), torch.ones(64), atol=1e-5)
    # matrix -> axis-angle -> matrix reproduces the rotation
    aa2 = matrix_to_axis_angle(mat)
    assert torch.allclose(axis_angle_to_matrix(aa2), mat, atol=1e-5)
    # axis-angle <-> matrix is exact away from the pi boundary
    assert torch.allclose(aa2, aa, atol=1e-4), float((aa2 - aa).abs().max())


def test_quaternion_matrix_roundtrip():
    aa = _random_axis_angle(32, seed=3)
    mat = axis_angle_to_matrix(aa)
    quat = matrix_to_quaternion(mat)
    assert tuple(quat.shape) == (32, 4)
    assert torch.allclose(torch.linalg.norm(quat, dim=-1), torch.ones(32), atol=1e-5)
    assert torch.allclose(quaternion_to_matrix(quat), mat, atol=1e-5)
    # w-first convention: identity -> (1, 0, 0, 0)
    identity_quat = matrix_to_quaternion(torch.eye(3))
    assert torch.allclose(identity_quat, torch.tensor([1.0, 0.0, 0.0, 0.0]), atol=1e-6)


def test_quaternion_to_axis_angle():
    assert torch.allclose(quaternion_to_axis_angle(torch.tensor([1.0, 0.0, 0.0, 0.0])), torch.zeros(3), atol=1e-6)
    half = np.pi / 4
    quat = torch.tensor([np.cos(half), np.sin(half), 0.0, 0.0], dtype=torch.float32)
    assert torch.allclose(quaternion_to_axis_angle(quat), torch.tensor([np.pi / 2, 0.0, 0.0]), atol=1e-5)


def test_cont6d_matrix_roundtrip():
    aa = _random_axis_angle(16, seed=5)
    mat = axis_angle_to_matrix(aa)
    cont = matrix_to_cont6d(mat)
    assert tuple(cont.shape) == (16, 6)
    # first two columns of the rotation matrix, in order
    assert torch.allclose(cont[..., :3], mat[..., :, 0])
    assert torch.allclose(cont[..., 3:], mat[..., :, 1])
    assert torch.allclose(cont6d_to_matrix(cont), mat, atol=1e-5)


def test_rotation_conversion_chain():
    """axis-angle -> matrix -> quat -> matrix -> cont6d -> matrix stays consistent."""
    aa = _random_axis_angle(8, seed=7)
    mat = axis_angle_to_matrix(aa)
    mat2 = quaternion_to_matrix(matrix_to_quaternion(mat))
    mat3 = cont6d_to_matrix(matrix_to_cont6d(mat2))
    assert torch.allclose(mat3, mat, atol=1e-5)
