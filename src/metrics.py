"""
metrics.py

Human-readable evaluation metrics, separate from the training loss.

Loss (losses.py) is what drives backprop -- it's in mixed/awkward units
(log-dims, Frobenius norm on rotation matrices) that are good for
optimization but not intuitive to read. Metrics here convert everything
back to plain, physically meaningful numbers: meters and degrees, plus
3D IoU as the one "real" detection-style number.
"""

import numpy as np
import torch

from src.geometry import box_to_corners, iou_3d_approx


def center_error(pred_center: torch.Tensor, gt_center: torch.Tensor) -> torch.Tensor:
    """Per-object Euclidean distance between predicted and true center, in meters."""
    return torch.norm(pred_center - gt_center, dim=-1)  # (B,)


def dims_error(pred_dims: torch.Tensor, gt_dims: torch.Tensor) -> torch.Tensor:
    """
    Per-object mean absolute error across the 3 dimensions, in meters.
    pred_dims here must already be converted OUT of log-space (exp'd)
    before calling this -- this function expects real meters on both sides.
    """
    return torch.abs(pred_dims - gt_dims).mean(dim=-1)  # (B,)


def rotation_angle_error_deg(pred_rot: torch.Tensor, gt_rot: torch.Tensor) -> torch.Tensor:
    """
    Angular difference between predicted and true rotation, in degrees.

    Computed via the standard SO(3) geodesic distance formula:
        theta = arccos((trace(R_pred^T @ R_gt) - 1) / 2)
    This is the "true" rotation angle you'd need to rotate one frame into
    the other -- a single, intuitive number in degrees, unlike the
    Frobenius norm used in the loss (which is a good optimization target
    but not a directly interpretable angle).
    """
    R_diff = torch.matmul(pred_rot.transpose(-2, -1), gt_rot)  # (B, 3, 3)
    trace = R_diff.diagonal(dim1=-2, dim2=-1).sum(-1)  # (B,)

    # clamp for numerical safety -- floating point can push this slightly
    # outside [-1, 1], which would make arccos return NaN.
    cos_theta = ((trace - 1.0) / 2.0).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    theta_rad = torch.arccos(cos_theta)
    return torch.rad2deg(theta_rad)  # (B,)


def batch_iou_3d(
    pred_center: np.ndarray, pred_dims: np.ndarray, pred_rot: np.ndarray,
    gt_center: np.ndarray, gt_dims: np.ndarray, gt_rot: np.ndarray,
    n_samples: int = 5000,
) -> np.ndarray:
    """
    3D IoU per object in a batch. Loops in Python since iou_3d_approx is
    single-pair Monte Carlo sampling -- not vectorized, but fine at eval
    time (called far less often than the loss, and only over held-out
    val/test sets, not every training step).

    All inputs are expected as numpy arrays (already detached/converted
    from torch, and dims/rot already in real, non-log, non-6D form).
    """
    B = pred_center.shape[0]
    ious = np.zeros(B, dtype=np.float32)
    for i in range(B):
        ious[i] = iou_3d_approx(
            pred_center[i], pred_dims[i], pred_rot[i],
            gt_center[i], gt_dims[i], gt_rot[i],
            n_samples=n_samples,
        )
    return ious


if __name__ == "__main__":
    # sanity check with dummy data
    torch.manual_seed(0)
    B = 4

    gt_center = torch.zeros(B, 3)
    pred_center = gt_center + 0.05  # 5cm off in every axis, on purpose

    gt_dims = torch.full((B, 3), 0.3)
    pred_dims = gt_dims + 0.02  # 2cm off, on purpose

    gt_rot = torch.eye(3).unsqueeze(0).repeat(B, 1, 1)
    pred_rot = gt_rot.clone()  # identical rotation -> should give ~0 deg error

    c_err = center_error(pred_center, gt_center)
    d_err = dims_error(pred_dims, gt_dims)
    r_err = rotation_angle_error_deg(pred_rot, gt_rot)

    print("center error (m) :", c_err)
    print("dims error (m)   :", d_err)
    print("rotation error (deg):", r_err)

    # quick IoU check on identical boxes (numpy inputs)
    ious = batch_iou_3d(
        pred_center.numpy(), gt_dims.numpy(), gt_rot.numpy(),
        gt_center.numpy(), gt_dims.numpy(), gt_rot.numpy(),
        n_samples=5000,
    )
    print("IoU (pred center slightly off, same dims/rot):", ious)
