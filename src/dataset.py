"""
dataset.py
----------
PyTorch Dataset for per-object 3D bounding box regression.

Each sample = one object's masked 3D points (+ optional RGB color per
point) and its ground truth box (converted to center/dims/rotation via
geometry.py).

Design decisions verified against real data (see inspect_point_counts.py):
- num_points=1024: chosen after inspecting the real per-object point-count
  distribution across all 200 scenes (median ~3800, 75th pct ~9100).
- min_points filter: real data contains degenerate objects (min observed
  = 2 points, 2.3% of objects have <100 points) -- excluded at index-build
  time.
- use_rgb (new): optionally append per-point RGB color (values in [0,1])
  alongside xyz, giving the model (x,y,z,r,g,b) instead of just (x,y,z).
  Motivation: geometry-only rotation prediction plateaued around 107 deg
  test error even after fixing the position/shape entanglement issue
  (see model.py's centroid-centering change). Color is a genuinely
  different signal from geometry -- e.g. a label or seam on one face --
  and could help disambiguate orientation where pure shape is locally
  ambiguous or noisy, at essentially no extra preprocessing cost since
  RGB is already pixel-aligned with the mask.
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

from src.geometry import corners_to_box


class BBoxObjectDataset(Dataset):
    def __init__(
        self,
        data_root: str,
        scene_names: list[str],
        num_points: int = 1024,
        min_points: int = 50,
        use_rgb: bool = False,
    ):
        self.data_root = data_root
        self.num_points = num_points
        self.min_points = min_points
        self.use_rgb = use_rgb

        self.index = []
        skipped = 0
        for scene in scene_names:
            mask_path = os.path.join(data_root, scene, "mask.npy")
            mask = np.load(mask_path)
            for k in range(mask.shape[0]):
                n_points = int(mask[k].sum())
                if n_points < self.min_points:
                    skipped += 1
                    continue
                self.index.append((scene, k))

        print(
            f"[BBoxObjectDataset] {len(self.index)} usable objects "
            f"(skipped {skipped} with < {min_points} points) "
            f"from {len(scene_names)} scenes. use_rgb={use_rgb}"
        )

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        scene, k = self.index[idx]
        scene_dir = os.path.join(self.data_root, scene)

        pc = np.load(os.path.join(scene_dir, "pc.npy"))         # (3, H, W)
        mask = np.load(os.path.join(scene_dir, "mask.npy"))      # (K, H, W)
        bbox3d = np.load(os.path.join(scene_dir, "bbox3d.npy"))  # (K, 8, 3)

        obj_mask = mask[k]                     # (H, W) bool
        obj_points = pc[:, obj_mask].T          # (N, 3)

        if self.use_rgb:
            rgb_path = os.path.join(scene_dir, "rgb.jpg")
            rgb_img = np.array(Image.open(rgb_path))  # (H, W, 3), uint8
            obj_colors = rgb_img[obj_mask].astype(np.float32) / 255.0  # (N, 3), in [0,1]
            obj_features = np.concatenate([obj_points, obj_colors], axis=1)  # (N, 6)
        else:
            obj_features = obj_points  # (N, 3)

        obj_features = self._sample_fixed_points(obj_features)

        center, dims, rot = corners_to_box(bbox3d[k])

        sample = {
            "points": torch.from_numpy(obj_features).float(),  # (num_points, 3 or 6)
            "center": torch.from_numpy(center).float(),
            "dims": torch.from_numpy(dims).float(),
            "rot": torch.from_numpy(rot).float(),
            "scene": scene,
            "object_idx": k,
        }
        return sample

    def _sample_fixed_points(self, features: np.ndarray) -> np.ndarray:
        """
        Same random sampling as before, but now operates on whatever
        feature width is passed in (3 for xyz-only, 6 for xyz+rgb) --
        indices are shared, so a point and its color (if present) always
        stay matched to the same sampled row.
        """
        n = features.shape[0]
        if n >= self.num_points:
            idx = np.random.choice(n, self.num_points, replace=False)
        else:
            idx = np.random.choice(n, self.num_points, replace=True)
        return features[idx].astype(np.float32)
