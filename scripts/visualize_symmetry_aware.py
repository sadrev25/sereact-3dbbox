"""
visualize_symmetry_aware.py

Visualizes predictions against the BEST matching symmetric ground truth
orientation, instead of just the single arbitrary label. This makes the
68 degree vs 107 degree finding concrete and visual.

Run with:
    python3 -m scripts.visualize_symmetry_aware
"""

import os

import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from src.split import get_scene_split
from src.dataset import BBoxObjectDataset
from src.model import BBoxNet
from src.losses import rotation_6d_to_matrix_torch
from src.geometry import box_to_corners
from src.metrics import rotation_angle_error_deg
from scripts.check_symmetry_ambiguity import get_symmetry_equivalent_rotations


DATA_ROOT = "data/dl_challenge"
CHECKPOINT_PATH = "outputs/checkpoints/best_model.pt"
OUTPUT_DIR = "outputs/predictions_symmetry_aware"
NUM_POINTS = 1024
N_EXAMPLES = 6
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BOX_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]


def plot_box(ax, corners, color, label, linestyle="-"):
    lines = [[corners[i], corners[j]] for i, j in BOX_EDGES]
    ax.add_collection3d(Line3DCollection(lines, colors=color, linewidths=2, linestyles=linestyle))
    ax.plot([], [], [], color=color, label=label, linestyle=linestyle)


def main():
    _, _, test_scenes = get_scene_split(DATA_ROOT)
    test_ds = BBoxObjectDataset(DATA_ROOT, test_scenes, num_points=NUM_POINTS)
    loader = DataLoader(test_ds, batch_size=1, shuffle=True)

    model = BBoxNet().to(DEVICE)
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    count = 0
    with torch.no_grad():
        for batch in loader:
            if count >= N_EXAMPLES:
                break

            points = batch["points"].to(DEVICE)
            gt_center = batch["center"].to(DEVICE)
            gt_dims = batch["dims"].to(DEVICE)
            gt_rot = batch["rot"].to(DEVICE)

            pred_center, pred_dims_raw, pred_rot_6d = model(points)
            pred_dims = torch.exp(pred_dims_raw)
            pred_rot = rotation_6d_to_matrix_torch(pred_rot_6d)

            equivalents = get_symmetry_equivalent_rotations(gt_rot)  # (4, 1, 3, 3)
            errs = torch.stack([
                rotation_angle_error_deg(pred_rot, equivalents[i]) for i in range(4)
            ], dim=0)  # (4, 1)
            best_idx = errs.argmin(dim=0).item()
            best_rot = equivalents[best_idx, 0]
            best_err = errs[best_idx, 0].item()
            original_err = errs[0, 0].item()

            points_np = points[0].cpu().numpy()
            original_gt_corners = box_to_corners(
                gt_center[0].cpu().numpy(), gt_dims[0].cpu().numpy(), gt_rot[0].cpu().numpy()
            )
            best_gt_corners = box_to_corners(
                gt_center[0].cpu().numpy(), gt_dims[0].cpu().numpy(), best_rot.cpu().numpy()
            )
            pred_corners = box_to_corners(
                pred_center[0].cpu().numpy(), pred_dims[0].cpu().numpy(), pred_rot[0].cpu().numpy()
            )

            fig = plt.figure(figsize=(8, 8))
            ax = fig.add_subplot(111, projection="3d")
            ax.scatter(points_np[:, 0], points_np[:, 1], points_np[:, 2], s=2, c="gray", alpha=0.4, label="object points")

            plot_box(ax, original_gt_corners, color="orange", label="original label (dashed)", linestyle="--")
            plot_box(ax, best_gt_corners, color="green", label="best symmetric match")
            plot_box(ax, pred_corners, color="red", label="prediction")

            ax.set_xlabel("x (m)")
            ax.set_ylabel("y (m)")
            ax.set_zlabel("z (m)")
            scene = batch["scene"][0]
            obj_idx = batch["object_idx"][0].item()
            ax.set_title(f"{scene[:8]}... obj {obj_idx}\noriginal label err: {original_err:.0f} deg, best symmetric match err: {best_err:.0f} deg")
            ax.legend(fontsize=8)

            save_path = os.path.join(OUTPUT_DIR, f"sym_example_{count:02d}_{scene[:8]}_obj{obj_idx}.png")
            fig.tight_layout()
            fig.savefig(save_path, dpi=120)
            plt.close(fig)

            print(f"saved {save_path}  (original {original_err:.0f} deg -> best match {best_err:.0f} deg)")
            count += 1

    print(f"\nSaved {count} images to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
