"""Batched point/vector transforms and nearest-neighbour queries on torch tensors.

The reward function in :mod:`src.tasks.reverse_grasp` needs to know, for
every predefined point on the hand, how far away the object surface is and in
which direction.  Everything here is batched over the leading ``(B, ...)`` axes.
"""

from typing import Tuple

import torch


def transform_points(homogeneous_matrix: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """Apply ``homogeneous_matrix`` to ``points``.

    Two shapes are accepted: one matrix per point (``(A, B, C, 4, 4)`` with
    ``(A, B, C, 3)`` points) or one matrix per batch entry (``(A, B, 4, 4)`` with
    ``(A, B, C, 3)`` points).

    Args:
        homogeneous_matrix: ``(A, B, C, 4, 4)`` or ``(A, B, 4, 4)`` transforms.
        points: ``(A, B, C, 3)`` points.

    Returns:
        Transformed points with the same shape as ``points``.
    """
    shape_points = points.shape[:-1]
    shape_matrix = homogeneous_matrix.shape[:-2]
    if shape_points == shape_matrix:
        new_points = (points.unsqueeze(-2) @ homogeneous_matrix[..., :3, :3].transpose(-1, -2)).squeeze(-2) + homogeneous_matrix[..., :3, 3]
    elif shape_points[:-1] == shape_matrix:
        new_points = (points @ homogeneous_matrix[..., :3, :3].transpose(-1, -2)) + homogeneous_matrix[..., :3, 3].unsqueeze(-2)
    else:
        raise ValueError(f"The shape of points and matrix are not compatible with {points.shape} and {homogeneous_matrix.shape}")
    return new_points


def transform_vectors(rotation_matrix: torch.Tensor, vectors: torch.Tensor) -> torch.Tensor:
    """Rotate ``vectors`` by ``rotation_matrix`` (no translation).

    Accepts the same two layouts as :func:`transform_points`.
    """
    shape_vectors = vectors.shape[:-1]
    shape_matrix = rotation_matrix.shape[:-2]
    if shape_vectors == shape_matrix:
        new_vectors = (vectors.unsqueeze(-2) @ rotation_matrix.transpose(-1, -2)).squeeze(-2)
    elif shape_vectors[:-1] == shape_matrix:
        new_vectors = vectors @ rotation_matrix.transpose(-1, -2)
    else:
        raise ValueError(f"The shape of vectors and matrix are not compatible with {vectors.shape} and {rotation_matrix.shape}")
    return new_vectors


def compute_angles(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Angle between ``a`` and ``b`` in ``[0, pi]`` radians, reduced over the last axis."""
    a_norm = torch.norm(a, dim=-1)
    b_norm = torch.norm(b, dim=-1)
    dot_product = (a * b).sum(dim=-1)
    cos_theta = dot_product / (a_norm * b_norm + 1e-8)
    cos_theta.clamp_(-1.0, 1.0)
    return torch.acos(cos_theta)


def chamfer_direction_distance(p1: torch.Tensor, p2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """For every point of ``p1``, find the nearest point of ``p2``.

    Args:
        p1: ``(B, N, 3)`` query points.
        p2: ``(B, M, 3)`` candidate points.

    Returns:
        ``(direction, distance)`` where ``direction`` is ``(B, N, 3)`` pointing
        from each ``p1`` point to its nearest ``p2`` point and ``distance`` is
        ``(B, N)``.
    """
    dist = torch.cdist(p1, p2)
    distance_p1_to_p2, idx_p1 = dist.min(dim=2)
    nearest_p2 = torch.gather(p2, 1, idx_p1.unsqueeze(-1).expand(-1, -1, 3))
    direction_p1_to_p2 = nearest_p2 - p1
    return direction_p1_to_p2, distance_p1_to_p2
