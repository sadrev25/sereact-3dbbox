"""
losses.py

Composite loss for center / dims / rotation, plus the torch (batched,
differentiable) version of the 6D->rotation-matrix conversion.

geometry.py's rotation_6d_to_matrix is numpy, single-sample -- fine for
converting ground truth once at data-loading time. This file needs a
batched, differentiable version instead, since gradients have to flow
back through this conversion during training (it sits between the model's
raw 6-number output and the loss itself).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def rotation_6d_to_matrix_torch(rot_6d: torch.Tensor) -> torch.Tensor:
    """
    Batched, differentiable version of geometry.rotation_6d_to_matrix.

    rot_6d: (B, 6)
    returns: (B, 3, 3)
    """
    a1 = rot_6d[:, 0:3]
    a2 = rot_6d[:, 3:6]

    b1 = F.normalize(a1, dim=-1)
    a2_proj = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(a2_proj, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)

    # columns are b1, b2, b3
    rot = torch.stack([b1, b2, b3], dim=-1)  # (B, 3, 3)
    return rot


class BBoxLoss(nn.Module):
    """
    Combined loss: Smooth L1 on center, Smooth L1 on log-dims,
    Frobenius norm on rotation matrices. Weighted sum for backprop,
    but returns all components separately too so training can log them.
    """

    def __init__(self, w_center: float = 1.0, w_dims: float = 1.0, w_rot: float = 1.0):
        super().__init__()
        self.w_center = w_center
        self.w_dims = w_dims
        self.w_rot = w_rot
        self.smooth_l1 = nn.SmoothL1Loss()

    def forward(self, pred_center, pred_dims_raw, pred_rot_6d, gt_center, gt_dims, gt_rot):
        """
        pred_center  : (B, 3)
        pred_dims_raw: (B, 3)  -- log-space, straight from the model
        pred_rot_6d  : (B, 6)
        gt_center    : (B, 3)
        gt_dims      : (B, 3)  -- real meters, straight from the dataset
        gt_rot       : (B, 3, 3)

        returns: dict with 'total', 'center', 'dims', 'rot'
        """
        center_loss = self.smooth_l1(pred_center, gt_center)

        # dims come from the dataset in real meters -- take log here so
        # both sides of the loss are in log-space, matching what the
        # model actually outputs.
        gt_log_dims = torch.log(gt_dims.clamp(min=1e-6))
        dims_loss = self.smooth_l1(pred_dims_raw, gt_log_dims)

        pred_rot = rotation_6d_to_matrix_torch(pred_rot_6d)
        rot_loss = torch.norm(pred_rot - gt_rot, dim=(1, 2)).mean()

        total = (
            self.w_center * center_loss
            + self.w_dims * dims_loss
            + self.w_rot * rot_loss
        )

        return {
            "total": total,
            "center": center_loss.detach(),
            "dims": dims_loss.detach(),
            "rot": rot_loss.detach(),
        }


if __name__ == "__main__":
    # quick sanity check with dummy data
    torch.manual_seed(0)
    B = 8

    pred_center = torch.randn(B, 3, requires_grad=True)
    pred_dims_raw = torch.randn(B, 3, requires_grad=True)
    pred_rot_6d = torch.randn(B, 6, requires_grad=True)

    gt_center = torch.randn(B, 3)
    gt_dims = torch.rand(B, 3) * 0.5 + 0.05  # plausible meter-scale sizes
    gt_rot = torch.eye(3).unsqueeze(0).repeat(B, 1, 1)  # identity rotations

    loss_fn = BBoxLoss()
    losses = loss_fn(pred_center, pred_dims_raw, pred_rot_6d, gt_center, gt_dims, gt_rot)

    print("total loss :", losses["total"].item())
    print("center loss:", losses["center"].item())
    print("dims loss  :", losses["dims"].item())
    print("rot loss   :", losses["rot"].item())

    # confirm gradients actually flow back
    losses["total"].backward()
    print("pred_center.grad is not None:", pred_center.grad is not None)
    print("pred_rot_6d.grad is not None:", pred_rot_6d.grad is not None)

