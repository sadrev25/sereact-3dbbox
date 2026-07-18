"""
evaluate.py

Runs the best trained checkpoint on the held-out TEST set (20 scenes,
never used in training or validation) and reports final metrics,
including per-object 3D IoU.

Run with:
    python3 -m src.evaluate
"""

import os
import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.split import get_scene_split
from src.dataset import BBoxObjectDataset
from src.model import BBoxNet
from src.losses import rotation_6d_to_matrix_torch
from src.metrics import center_error, dims_error, rotation_angle_error_deg, batch_iou_3d


DATA_ROOT = "data/dl_challenge"
CHECKPOINT_PATH = "outputs/checkpoints/best_model.pt"
RESULTS_PATH = "outputs/logs/test_results.json"
BATCH_SIZE = 16
NUM_POINTS = 1024
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    _, _, test_scenes = get_scene_split(DATA_ROOT)
    print(f"Evaluating on {len(test_scenes)} held-out test scenes.")

    test_ds = BBoxObjectDataset(DATA_ROOT, test_scenes, num_points=NUM_POINTS)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = BBoxNet().to(DEVICE)
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(f"Loaded checkpoint from epoch {checkpoint['epoch']} (val_loss={checkpoint['val_loss']:.4f})")

    all_center_err, all_dims_err, all_rot_err, all_iou = [], [], [], []

    with torch.no_grad():
        for batch in test_loader:
            points = batch["points"].to(DEVICE)
            gt_center = batch["center"].to(DEVICE)
            gt_dims = batch["dims"].to(DEVICE)
            gt_rot = batch["rot"].to(DEVICE)

            pred_center, pred_dims_raw, pred_rot_6d = model(points)
            pred_dims = torch.exp(pred_dims_raw)
            pred_rot = rotation_6d_to_matrix_torch(pred_rot_6d)

            c_err = center_error(pred_center, gt_center)
            d_err = dims_error(pred_dims, gt_dims)
            r_err = rotation_angle_error_deg(pred_rot, gt_rot)

            all_center_err.append(c_err.cpu().numpy())
            all_dims_err.append(d_err.cpu().numpy())
            all_rot_err.append(r_err.cpu().numpy())

            ious = batch_iou_3d(
                pred_center.cpu().numpy(), pred_dims.cpu().numpy(), pred_rot.cpu().numpy(),
                gt_center.cpu().numpy(), gt_dims.cpu().numpy(), gt_rot.cpu().numpy(),
                n_samples=5000,
            )
            all_iou.append(ious)

    all_center_err = np.concatenate(all_center_err)
    all_dims_err = np.concatenate(all_dims_err)
    all_rot_err = np.concatenate(all_rot_err)
    all_iou = np.concatenate(all_iou)

    results = {
        "n_test_objects": len(all_center_err),
        "center_error_m": {
            "mean": float(all_center_err.mean()),
            "median": float(np.median(all_center_err)),
            "std": float(all_center_err.std()),
        },
        "dims_error_m": {
            "mean": float(all_dims_err.mean()),
            "median": float(np.median(all_dims_err)),
            "std": float(all_dims_err.std()),
        },
        "rotation_error_deg": {
            "mean": float(all_rot_err.mean()),
            "median": float(np.median(all_rot_err)),
            "std": float(all_rot_err.std()),
        },
        "iou_3d": {
            "mean": float(all_iou.mean()),
            "median": float(np.median(all_iou)),
            "std": float(all_iou.std()),
        },
    }

    print("\n=== TEST SET RESULTS (held-out, never seen during training) ===")
    print(f"N objects: {results['n_test_objects']}")
    print(f"Center error (m)  : mean={results['center_error_m']['mean']:.4f}  median={results['center_error_m']['median']:.4f}")
    print(f"Dims error (m)    : mean={results['dims_error_m']['mean']:.4f}  median={results['dims_error_m']['median']:.4f}")
    print(f"Rotation error (deg): mean={results['rotation_error_deg']['mean']:.1f}  median={results['rotation_error_deg']['median']:.1f}")
    print(f"3D IoU            : mean={results['iou_3d']['mean']:.4f}  median={results['iou_3d']['median']:.4f}")

    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
