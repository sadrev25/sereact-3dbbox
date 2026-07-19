"""
bucket_rotation_by_cubeness.py

Tests the "symmetric objects cause the rotation plateau" hypothesis
directly, using data already computed elsewhere -- no retraining needed.

For every held-out test object: compute cubeness (from ground truth
dims, same definition used in inspect_rotation_consistency.py) and the
trained model's actual rotation error on that object. Group objects into
cubeness buckets and report mean rotation error per bucket. If the
hypothesis is right, high-cubeness (near-cube) objects should show
noticeably higher rotation error than low-cubeness (clearly elongated)
objects.

Run with:
    python3 -m scripts.bucket_rotation_by_cubeness
"""

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.split import get_scene_split
from src.dataset import BBoxObjectDataset
from src.model import BBoxNet
from src.losses import rotation_6d_to_matrix_torch
from src.metrics import rotation_angle_error_deg


DATA_ROOT = "data/dl_challenge"
CHECKPOINT_PATH = "outputs/checkpoints/best_model.pt"
NUM_POINTS = 1024
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def cubeness_score(dims: np.ndarray) -> float:
    """Same definition as scripts/inspect_rotation_consistency.py."""
    return float(dims.min() / dims.max())


def main():
    _, _, test_scenes = get_scene_split(DATA_ROOT)
    test_ds = BBoxObjectDataset(DATA_ROOT, test_scenes, num_points=NUM_POINTS)
    loader = DataLoader(test_ds, batch_size=16, shuffle=False)

    model = BBoxNet().to(DEVICE)
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    cubeness_list = []
    rot_err_list = []

    with torch.no_grad():
        for batch in loader:
            points = batch["points"].to(DEVICE)
            gt_dims = batch["dims"].to(DEVICE)
            gt_rot = batch["rot"].to(DEVICE)

            pred_center, pred_dims_raw, pred_rot_6d = model(points)
            pred_rot = rotation_6d_to_matrix_torch(pred_rot_6d)

            r_err = rotation_angle_error_deg(pred_rot, gt_rot)  # (B,)

            for i in range(gt_dims.shape[0]):
                dims_np = gt_dims[i].cpu().numpy()
                cubeness_list.append(cubeness_score(dims_np))
                rot_err_list.append(r_err[i].item())

    cubeness = np.array(cubeness_list)
    rot_err = np.array(rot_err_list)

    print(f"Total test objects: {len(cubeness)}\n")

    buckets = [
        ("low cubeness (<0.5, clearly elongated)", cubeness < 0.5),
        ("medium cubeness (0.5-0.8)", (cubeness >= 0.5) & (cubeness < 0.8)),
        ("high cubeness (>=0.8, near-cubic)", cubeness >= 0.8),
    ]

    print(f"{'Bucket':<45} {'N':>5} {'Mean rot err (deg)':>20} {'Median':>10}")
    print("-" * 85)
    for label, mask in buckets:
        n = mask.sum()
        if n == 0:
            print(f"{label:<45} {0:>5} {'--':>20} {'--':>10}")
            continue
        mean_err = rot_err[mask].mean()
        median_err = np.median(rot_err[mask])
        print(f"{label:<45} {n:>5} {mean_err:>20.1f} {median_err:>10.1f}")

    print()
    correlation = np.corrcoef(cubeness, rot_err)[0, 1]
    print(f"Correlation between cubeness and rotation error: {correlation:.3f}")
    print("(positive = more cube-like objects tend to have higher rotation error)")


if __name__ == "__main__":
    main()
