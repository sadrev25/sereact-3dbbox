"""
visualize.py

Renders predicted vs ground-truth 3D boxes overlaid on the object's real
point cloud, for a handful of test-set examples. Saved as static images
(matplotlib 3D) rather than an interactive viewer -- simplest thing that
actually shows the result clearly in a writeup/README.

Run with:
    python3 -m src.visualize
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


DATA_ROOT = "data/dl_challenge"
CHECKPOINT_PATH = "outputs/checkpoints/best_model.pt"
OUTPUT_DIR = "outputs/predictions"
NUM_POINTS = 1024
N_EXAMPLES = 8
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 8-corner box edges: which corner indices connect to which, matching the
# box_to_corners layout (two parallel 4-point faces + 4 connecting edges).
BOX_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),  # face A
    (4, 5), (5, 6), (6, 7), (7, 4),  # face B
    (0, 4), (1, 5), (2, 6), (3, 7),  # connectors between faces
]


def plot_box(ax, corners: np.ndarray, color: str, label: str):
    lines = [[corners[i], corners[j]] for i, j in BOX_EDGES]
    ax.add_collection3d(Line3DCollection(lines, colors=color, linewidths=2))
    # dummy point for the legend, since Line3DCollection doesn't auto-label
    ax.plot([], [], [], color=color, label=label)


def visualize_sample(points: np.ndarray, gt_corners: np.ndarray, pred_corners: np.ndarray, save_path: str, title: str):
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=2, c="gray", alpha=0.4, label="object points")
    plot_box(ax, gt_corners, color="green", label="ground truth")
    plot_box(ax, pred_corners, color="red", label="prediction")

    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.set_title(title)
    ax.legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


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

            points_np = points[0].cpu().numpy()
            gt_corners = box_to_corners(
                gt_center[0].cpu().numpy(), gt_dims[0].cpu().numpy(), gt_rot[0].cpu().numpy()
            )
            pred_corners = box_to_corners(
                pred_center[0].cpu().numpy(), pred_dims[0].cpu().numpy(), pred_rot[0].cpu().numpy()
            )

            scene = batch["scene"][0]
            obj_idx = batch["object_idx"][0].item()
            save_path = os.path.join(OUTPUT_DIR, f"example_{count:02d}_{scene[:8]}_obj{obj_idx}.png")
            title = f"{scene[:8]}... obj {obj_idx}"

            visualize_sample(points_np, gt_corners, pred_corners, save_path, title)
            print(f"saved {save_path}")
            count += 1

    print(f"\nSaved {count} visualization images to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
