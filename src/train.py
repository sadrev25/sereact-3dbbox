"""
train.py

Ties dataset -> model -> loss -> metrics into an actual training loop,
with train/val split, per-epoch logging, and checkpoint saving.

Run with:
    python3 -m src.train
"""

import os
import time
import json

import torch
from torch.utils.data import DataLoader

from src.split import get_scene_split
from src.dataset import BBoxObjectDataset
from src.model import BBoxNet
from src.losses import BBoxLoss, rotation_6d_to_matrix_torch
from src.metrics import center_error, dims_error, rotation_angle_error_deg


DATA_ROOT = "data/dl_challenge"
OUTPUT_DIR = "outputs"
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
LOG_PATH = os.path.join(OUTPUT_DIR, "logs", "train_log.jsonl")

BATCH_SIZE = 16
NUM_EPOCHS = 100
LEARNING_RATE = 1e-3
NUM_POINTS = 1024
USE_RGB = False
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def run_epoch(model, loader, loss_fn, optimizer=None):
    """
    One pass over `loader`. If optimizer is given, this is a training
    pass (weights get updated); if optimizer is None, this is eval-only
    (no backward/step -- used for validation).
    """
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    totals = {"total": 0.0, "center": 0.0, "dims": 0.0, "rot": 0.0}
    metric_sums = {"center_err_m": 0.0, "dims_err_m": 0.0, "rot_err_deg": 0.0}
    n_batches = 0
    n_objects = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for batch in loader:
            points = batch["points"].to(DEVICE)
            gt_center = batch["center"].to(DEVICE)
            gt_dims = batch["dims"].to(DEVICE)
            gt_rot = batch["rot"].to(DEVICE)

            pred_center, pred_dims_raw, pred_rot_6d = model(points)

            losses = loss_fn(pred_center, pred_dims_raw, pred_rot_6d, gt_center, gt_dims, gt_rot)

            if is_train:
                optimizer.zero_grad()
                losses["total"].backward()
                optimizer.step()

            # Convert predictions out of training-space into real, human
            # readable units for the metrics (exp for log-dims, 6D->matrix
            # for rotation). Detached -- metrics are for reading, not backprop.
            with torch.no_grad():
                pred_dims_real = torch.exp(pred_dims_raw)
                pred_rot_mat = rotation_6d_to_matrix_torch(pred_rot_6d)

                c_err = center_error(pred_center, gt_center).mean().item()
                d_err = dims_error(pred_dims_real, gt_dims).mean().item()
                r_err = rotation_angle_error_deg(pred_rot_mat, gt_rot).mean().item()

            bs = points.shape[0]
            n_batches += 1
            n_objects += bs
            totals["total"] += losses["total"].item() * bs
            totals["center"] += losses["center"].item() * bs
            totals["dims"] += losses["dims"].item() * bs
            totals["rot"] += losses["rot"].item() * bs
            metric_sums["center_err_m"] += c_err * bs
            metric_sums["dims_err_m"] += d_err * bs
            metric_sums["rot_err_deg"] += r_err * bs

    avg_losses = {k: v / n_objects for k, v in totals.items()}
    avg_metrics = {k: v / n_objects for k, v in metric_sums.items()}
    return avg_losses, avg_metrics


def main():
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

    train_scenes, val_scenes, test_scenes = get_scene_split(DATA_ROOT)
    print(f"scenes -- train: {len(train_scenes)}, val: {len(val_scenes)}, test: {len(test_scenes)}")

    train_ds = BBoxObjectDataset(DATA_ROOT, train_scenes, num_points=NUM_POINTS, use_rgb=USE_RGB)
    val_ds = BBoxObjectDataset(DATA_ROOT, val_scenes, num_points=NUM_POINTS, use_rgb=USE_RGB)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    in_dim = 6 if USE_RGB else 3
    model = BBoxNet(in_dim=in_dim).to(DEVICE)
    loss_fn = BBoxLoss(w_center=1.0, w_dims=1.0, w_rot=4.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=25, gamma=0.3)


    best_val_loss = float("inf")
    log_file = open(LOG_PATH, "w")

    print(f"Training on device: {DEVICE}")
    for epoch in range(1, NUM_EPOCHS + 1):
        t0 = time.time()

        train_losses, train_metrics = run_epoch(model, train_loader, loss_fn, optimizer)
        val_losses, val_metrics = run_epoch(model, val_loader, loss_fn, optimizer=None)
        scheduler.step() 

        dt = time.time() - t0

        print(
            f"[epoch {epoch:03d}] "
            f"train_loss={train_losses['total']:.4f} "
            f"val_loss={val_losses['total']:.4f} | "
            f"val center={val_metrics['center_err_m']*100:.1f}cm "
            f"dims={val_metrics['dims_err_m']*100:.1f}cm "
            f"rot={val_metrics['rot_err_deg']:.1f}deg "
            f"({dt:.1f}s)"
        )

        log_entry = {
            "epoch": epoch,
            "train_losses": train_losses,
            "val_losses": val_losses,
            "val_metrics": val_metrics,
            "time_sec": dt,
        }
        log_file.write(json.dumps(log_entry) + "\n")
        log_file.flush()

        if val_losses["total"] < best_val_loss:
            best_val_loss = val_losses["total"]
            ckpt_path = os.path.join(CHECKPOINT_DIR, "best_model.pt")
            torch.save(
                {"epoch": epoch, "model_state_dict": model.state_dict(), "val_loss": best_val_loss},
                ckpt_path,
            )
            print(f"  -> new best model saved (val_loss={best_val_loss:.4f})")

    log_file.close()
    print("Training complete.")


if __name__ == "__main__":
    main()
