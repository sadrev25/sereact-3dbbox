"""
model.py

PointNet-style encoder + regression head for per-object 3D bbox prediction.

Input:  (B, N, 3) batch of objects, N=1024 sampled points each
Output: center (B,3), dims_raw (B,3) [log-space], rot_6d (B,6)

Using 6D rotation rep (Zhou et al. 2019) instead of a single angle -- our
boxes have full 3D tilt, not just yaw (see geometry.py notes / real bug we
hit early on). 6D also avoids the discontinuity issues you get regressing
raw angles or full 3x3 matrices directly.
"""

import torch
import torch.nn as nn


class PointEncoder(nn.Module):
    """
    Shared per-point MLP + max-pool -> fixed-size global feature.

    Point order doesn't mean anything here, and N varies per object before
    we fix it at 1024, so this is the standard PointNet fix: same weights
    on every point, then max-pool to squash N points down to one vector.
    """

    def __init__(self, in_dim: int = 3, feat_dim: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),

            nn.Linear(64, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),

            nn.Linear(128, feat_dim),
            nn.BatchNorm1d(feat_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        B, N, C = points.shape
        x = points.reshape(B * N, C)
        x = self.mlp(x)
        x = x.reshape(B, N, -1)
        global_feat, _ = torch.max(x, dim=1)
        return global_feat


class BBoxHead(nn.Module):
    """Small MLP: global feature -> box params."""

    def __init__(self, feat_dim: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 12),  # center(3) + dims(3) + rot_6d(6)
        )

    def forward(self, feat: torch.Tensor):
        out = self.mlp(feat)
        center = out[:, 0:3]
        dims_raw = out[:, 3:6]
        rot_6d = out[:, 6:12]
        return center, dims_raw, rot_6d


class BBoxNet(nn.Module):
    """PointEncoder -> BBoxHead."""

    def __init__(self, in_dim: int = 3, feat_dim: int = 256):
        super().__init__()
        self.encoder = PointEncoder(in_dim=in_dim, feat_dim=feat_dim)
        self.head = BBoxHead(feat_dim=feat_dim)

    def forward(self, points: torch.Tensor):
        """
        points: (B, N, in_dim) -- in_dim is 3 (xyz) or 6 (xyz + rgb)

        Only the xyz channels get centered around their own centroid --
        centering RGB values would corrupt real color information, which
        we want the encoder to see untouched. So we split off the first
        3 columns (position), center just those, then re-attach any
        remaining columns (color) before running the encoder.
        """
        xyz = points[..., :3]
        centroid = xyz.mean(dim=1, keepdim=True)  # (B, 1, 3)
        centered_xyz = xyz - centroid                # (B, N, 3)

        if points.shape[-1] > 3:
            extra_features = points[..., 3:]  # e.g. RGB, untouched
            centered_points = torch.cat([centered_xyz, extra_features], dim=-1)
        else:
            centered_points = centered_xyz

        feat = self.encoder(centered_points)
        center_offset, dims_raw, rot_6d = self.head(feat)

        center = center_offset + centroid.squeeze(1)  # back to real-world coords
        return center, dims_raw, rot_6d


if __name__ == "__main__":
    model = BBoxNet()
    dummy_points = torch.randn(4, 1024, 3)

    center, dims_raw, rot_6d = model(dummy_points)
    print("center shape  :", center.shape)
    print("dims_raw shape:", dims_raw.shape)
    print("rot_6d shape  :", rot_6d.shape)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Total trainable parameters: {n_params:,}")
