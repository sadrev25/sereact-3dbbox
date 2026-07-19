"""
geometry.py
-----------
Pure geometric utilities for 3D oriented bounding boxes.

This module is deliberately framework-agnostic (build by numpy only, no torch) and
has no dependency on the dataset or model code, so the math can be unit-
tested in complete isolation from training. If corner ordering or rotation
conventions are wrong here, everything downstream (loss, metrics,
visualization) is silently wrong too -- this is the first thing to get
right and the first thing to test.

IMPORTANT DATA FINDING (verified against a real sample from the dataset,
scene 859074c2..., object 0): the three box axes recovered from the 8
corners are mutually orthogonal to within 1e-4 degrees, confirming these
are valid rectangular cuboids -- but a single "heading" angle about the
world z-axis is NOT sufficient to describe their orientation. An initial
implementation using only a z-axis heading produced ~0.18m corner
reconstruction error on real data. The boxes are tilted in full 3D,
consistent with an RGB-D camera coordinate frame where z is depth-from-
camera rather than a gravity-aligned "up" -- objects at different
positions/orientations in the room do not share a common "vertical" axis
in this coordinate system.

Consequently this module parameterizes orientation as a full 3x3 rotation
matrix (an orthonormal frame built directly from the corner geometry), NOT
a single yaw angle. This is a deliberate, data-driven architecture decision
worth calling out explicitly in the assignment writeup: the model's
regression head must predict a full 3D rotation, not just sin/cos of one
angle. For the *predicted* rotation we recommend the 6D continuous
representation of Zhou et al. 2019 ("On the Continuity of Rotation
Representations in Neural Networks"), recovered into an orthonormal matrix
via Gram-Schmidt -- raw 3x3 or Euler-angle regression is known to be harder
to train due to discontinuities. `rotation_6d_to_matrix` below implements
the model-facing half of that; `corners_to_box` / `box_to_corners` handle
the ground-truth/geometry half.

Box parameterization used throughout this project:
    center: (3,)    -- (x, y, z) in meters, box centroid
    dims:   (3,)    -- full extents in meters (not half-extents) along the
                       box's own local axes (order matches `rot` columns)
    rot:    (3, 3)  -- orthonormal rotation matrix; columns are the box's
                       local x/y/z axes expressed in world coordinates

Corner convention (matches the dataset's bbox3d.npy layout):
    8 corners, given as two parallel quadrilateral faces of 4 points each:
        corners[0:4] -- one face
        corners[4:8] -- the parallel opposite face
    Within each face, corners 0,1,2,3 go around the perimeter (0-1 and 0-3
    are edges, 0-2 is the face diagonal) -- verified against real data via
    pairwise corner distances.
"""

from __future__ import annotations

import numpy as np


def corners_to_box(corners: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert 8 oriented box corners into (center, dims, rotation_matrix).

    Parameters
    ----------
    corners : np.ndarray, shape (8, 3)
        Box corners as stored in bbox3d.npy for a single object.

    Returns
    -------
    center : np.ndarray, shape (3,)
    dims   : np.ndarray, shape (3,)    -- always positive
    rot    : np.ndarray, shape (3, 3)  -- orthonormal, columns = local axes

    Notes
    -----
    We recover the box's local frame directly from corner geometry rather
    than assuming any fixed axis order:
      - axis connecting the two parallel faces' centroids -> one axis
      - two edges within a face (0->1, 0->3) -> the other two axes
    All three are verified (in tests) to be mutually orthogonal on real
    data, so we normalize each independently rather than force orthogonality
    -- if a given dataset sample is slightly non-orthogonal due to
    annotation noise, we still want the closest-fit box, so we fall back to
    a small Gram-Schmidt correction to guarantee a valid rotation matrix.
    """
    corners = np.asarray(corners, dtype=np.float64)
    assert corners.shape == (8, 3), f"expected (8,3), got {corners.shape}"

    face_a = corners[0:4]
    face_b = corners[4:8]

    center = corners.mean(axis=0)

    axis_depth = face_b.mean(axis=0) - face_a.mean(axis=0)
    edge_1 = face_a[1] - face_a[0]
    edge_2 = face_a[3] - face_a[0]

    len_depth = np.linalg.norm(axis_depth)
    len_1 = np.linalg.norm(edge_1)
    len_2 = np.linalg.norm(edge_2)
    if min(len_depth, len_1, len_2) < 1e-8:
        raise ValueError("Degenerate box: zero-length axis.")

    dims = np.array([len_1, len_2, len_depth], dtype=np.float64)

    u1 = edge_1 / len_1
    u2 = edge_2 / len_2
    u3 = axis_depth / len_depth

    # Gram-Schmidt orthonormalization -- guards against small annotation
    # noise so we always return a strictly valid rotation matrix, even if
    # u1/u2/u3 aren't perfectly orthogonal on some sample.
    u1 = u1 / np.linalg.norm(u1)
    u2 = u2 - np.dot(u2, u1) * u1
    u2 = u2 / np.linalg.norm(u2)
    u3 = u3 - np.dot(u3, u1) * u1 - np.dot(u3, u2) * u2
    u3 = u3 / np.linalg.norm(u3)

    rot = np.stack([u1, u2, u3], axis=1)  # columns are local axes

    # Ensure a proper rotation (det=+1), not a reflection (det=-1), by
    # flipping the last axis if needed.
    if np.linalg.det(rot) < 0:
        u3 = -u3
        rot = np.stack([u1, u2, u3], axis=1)

    return center.astype(np.float32), dims.astype(np.float32), rot.astype(np.float32)


def box_to_corners(center: np.ndarray, dims: np.ndarray, rot: np.ndarray) -> np.ndarray:
    """
    Construct 8 box corners from (center, dims, rotation matrix).

    Parameters
    ----------
    center : (3,) array-like
    dims   : (3,) array-like
    rot    : (3, 3) array-like -- orthonormal rotation matrix

    Returns
    -------
    corners : np.ndarray, shape (8, 3)
    """
    center = np.asarray(center, dtype=np.float64)
    rot = np.asarray(rot, dtype=np.float64)
    x, y, z = np.asarray(dims, dtype=np.float64) / 2.0

    # Local-frame half-extents, axis-aligned, matching corners_to_box's
    # edge_1/edge_2/axis_depth -> u1/u2/u3 assignment.
    local_corners = np.array([
        [-x, -y, -z],
        [ x, -y, -z],
        [ x,  y, -z],
        [-x,  y, -z],
        [-x, -y,  z],
        [ x, -y,  z],
        [ x,  y,  z],
        [-x,  y,  z],
    ], dtype=np.float64)

    world_corners = local_corners @ rot.T + center
    return world_corners.astype(np.float32)


def rotation_6d_to_matrix(rot_6d: np.ndarray) -> np.ndarray:
    """
    Convert a 6D continuous rotation representation (refernced by reserach paper)
    into a valid 3x3 orthonormal rotation matrix via Gram-Schmidt.

    This is the representation the MODEL predicts (a plain 6-vector, no
    constraints needed at the output layer) -- we only need this conversion
    at evaluation/inference/loss time, not inside the network itself.

    Parameters
    ----------
    rot_6d : np.ndarray, shape (6,) -- two raw 3-vectors concatenated

    Returns
    -------
    rot : np.ndarray, shape (3, 3)
    """
    rot_6d = np.asarray(rot_6d, dtype=np.float64)
    a1, a2 = rot_6d[0:3], rot_6d[3:6]

    b1 = a1 / np.linalg.norm(a1)
    a2_proj = a2 - np.dot(b1, a2) * b1
    b2 = a2_proj / np.linalg.norm(a2_proj)
    b3 = np.cross(b1, b2)

    return np.stack([b1, b2, b3], axis=1).astype(np.float32)


def box_volume(dims: np.ndarray) -> float:
    """Volume of an oriented box given its (w, h, l)-style dimensions."""
    w, h, l = dims
    return float(w * h * l)


def iou_3d_approx(
    center_a: np.ndarray, dims_a: np.ndarray, rot_a: np.ndarray,
    center_b: np.ndarray, dims_b: np.ndarray, rot_b: np.ndarray,
    n_samples: int = 20000,
    rng: np.random.Generator | None = None,
) -> float:
    """
    Monte-Carlo approximate 3D IoU between two arbitrarily-oriented boxes.

    Exact analytical 3D IoU for arbitrarily oriented boxes requires 3D
    polyhedron clipping, which is correct but fiddly to get numerically
    right under time pressure. Monte-Carlo sampling is a defensible,
    easy-to-verify alternative for a take-home-scale project: sample points
    in the union's bounding volume, test membership in each oriented box
    via inverse rotation, and estimate IoU from the point counts. This
    tradeoff is documented explicitly here and in the writeup.

    Returns
    -------
    iou : float in [0, 1]
    """
    if rng is None:
        rng = np.random.default_rng(0)

    corners_a = box_to_corners(center_a, dims_a, rot_a)
    corners_b = box_to_corners(center_b, dims_b, rot_b)

    all_corners = np.concatenate([corners_a, corners_b], axis=0)
    mins = all_corners.min(axis=0)
    maxs = all_corners.max(axis=0)

    if np.any(maxs - mins < 1e-8):
        return 0.0

    samples = rng.uniform(mins, maxs, size=(n_samples, 3))

    in_a = _points_in_box(samples, center_a, dims_a, rot_a)
    in_b = _points_in_box(samples, center_b, dims_b, rot_b)

    intersection = np.logical_and(in_a, in_b).sum()
    union = np.logical_or(in_a, in_b).sum()

    if union == 0:
        return 0.0
    return float(intersection / union)


def _points_in_box(
    points: np.ndarray, center: np.ndarray, dims: np.ndarray, rot: np.ndarray
) -> np.ndarray:
    """Boolean mask: which of `points` (N,3) lie inside the oriented box."""
    center = np.asarray(center, dtype=np.float64)
    rot = np.asarray(rot, dtype=np.float64)
    w, h, l = np.asarray(dims, dtype=np.float64)

    # Inverse rotation == transpose, since rot is orthonormal.
    local = (points - center) @ rot
    inside = (
        (np.abs(local[:, 0]) <= w / 2.0) &
        (np.abs(local[:, 1]) <= h / 2.0) &
        (np.abs(local[:, 2]) <= l / 2.0)
    )
    return inside
