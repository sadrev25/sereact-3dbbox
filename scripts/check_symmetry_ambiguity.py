"""
check_symmetry_ambiguity.py

Tests a sharper hypothesis than the cubeness bucketing: EVERY rectangular
box (not just near-cube ones) has a 4-fold rotational ambiguity, since a
180 degree rotation about any of its own 3 axes produces a geometrically
identical shape. If the ground truth corner labeling arbitrarily picks
one of these 4 equivalent orientations, the model can't learn a single
consistent answer, no matter how good it is, since equally-valid targets
differ per training example based on labeling convention, not real
geometric information.

For each test object, compute rotation error against the ORIGINAL ground
truth (what evaluate.py already reports) and against the BEST of the 4
symmetry-equivalent ground truths. Also computes the same symmetry-aware
metric for a completely random rotation, as a rigor check: taking the
best of 4 candidates mechanically lowers error somewhat even for random
guesses, so comparing the model against this random baseline (not just
against its own un-corrected error) shows how much of the improvement
reflects genuine model skill versus a "more chances" statistical effect.

Run with:
    python3 -m scripts.check_symmetry_ambiguity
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


def get_symmetry_equivalent_rotations(rot: torch.Tensor) -> torch.Tensor:
    """
    Given a batch of rotation matrices, return the 4 rotations that
    describe the same physical rectangular box: the original, plus
    180-degree rotations about each of its own 3 local axes.

    rot: (B, 3, 3)
    returns: (4, B, 3, 3)
    """
    device = rot.device

    Rx180 = torch.tensor([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=rot.dtype, device=device)
    Ry180 = torch.tensor([[-1, 0, 0], [0, 1, 0], [0, 0, -1]], dtype=rot.dtype, device=device)
    Rz180 = torch.tensor([[-1, 0, 0], [0, -1, 0], [0, 0, 1]], dtype=rot.dtype, device=device)
    identity = torch.eye(3, dtype=rot.dtype, device=device)

    local_syms = torch.stack([identity, Rx180, Ry180, Rz180], dim=0)  # (4, 3, 3)

    equivalents = torch.einsum("bij,sjk->sbik", rot, local_syms)  # (4, B, 3, 3)
    return equivalents


def random_rotation_batch(B: int, device) -> torch.Tensor:
    """Batch of B random proper (det=+1) rotation matrices via QR."""
    random_mats = torch.randn(B, 3, 3, device=device)
    q, r = torch.linalg.qr(random_mats)
    d = torch.diagonal(r, dim1=-2, dim2=-1)
    q = q * torch.sign(d).unsqueeze(-2)
    det = torch.linalg.det(q)
    flip = torch.where(det < 0, -1.0, 1.0)
    q[:, :, -1] = q[:, :, -1] * flip.view(-1, 1)
    return q


def main():
    _, _, test_scenes = get_scene_split(DATA_ROOT)
    test_ds = BBoxObjectDataset(DATA_ROOT, test_scenes, num_points=NUM_POINTS)
    loader = DataLoader(test_ds, batch_size=16, shuffle=False)

    model = BBoxNet().to(DEVICE)
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    original_errors = []
    symmetry_aware_errors = []
    random_symmetry_errors = []

    with torch.no_grad():
        for batch in loader:
            points = batch["points"].to(DEVICE)
            gt_rot = batch["rot"].to(DEVICE)
            B = gt_rot.shape[0]

            _, _, pred_rot_6d = model(points)
            pred_rot = rotation_6d_to_matrix_torch(pred_rot_6d)

            orig_err = rotation_angle_error_deg(pred_rot, gt_rot)
            original_errors.append(orig_err.cpu().numpy())

            equivalents = get_symmetry_equivalent_rotations(gt_rot)  # (4, B, 3, 3)

            errs_per_sym = torch.stack([
                rotation_angle_error_deg(pred_rot, equivalents[i]) for i in range(4)
            ], dim=0)
            best_err = errs_per_sym.min(dim=0).values
            symmetry_aware_errors.append(best_err.cpu().numpy())

            random_pred_rot = random_rotation_batch(B, DEVICE)
            errs_per_sym_random = torch.stack([
                rotation_angle_error_deg(random_pred_rot, equivalents[i]) for i in range(4)
            ], dim=0)
            best_err_random = errs_per_sym_random.min(dim=0).values
            random_symmetry_errors.append(best_err_random.cpu().numpy())

    original_errors = np.concatenate(original_errors)
    symmetry_aware_errors = np.concatenate(symmetry_aware_errors)
    random_symmetry_errors = np.concatenate(random_symmetry_errors)

    print(f"Total test objects: {len(original_errors)}\n")
    print(f"Original rotation error (vs single labeled GT):")
    print(f"  mean: {original_errors.mean():.1f} deg, median: {np.median(original_errors):.1f} deg\n")
    print(f"Symmetry-aware rotation error (model, best of 4 equivalent GTs):")
    print(f"  mean: {symmetry_aware_errors.mean():.1f} deg, median: {np.median(symmetry_aware_errors):.1f} deg\n")
    print(f"Symmetry-aware rotation error (RANDOM baseline, best of 4 equivalent GTs):")
    print(f"  mean: {random_symmetry_errors.mean():.1f} deg, median: {np.median(random_symmetry_errors):.1f} deg\n")

    improvement = original_errors.mean() - symmetry_aware_errors.mean()
    print(f"Model's improvement from symmetry-aware scoring: {improvement:.1f} deg "
          f"({improvement / original_errors.mean() * 100:.0f}% reduction)\n")

    gap_vs_random = random_symmetry_errors.mean() - symmetry_aware_errors.mean()
    print(f"Model vs random baseline, both symmetry-aware: model is {gap_vs_random:.1f} deg better")
    print("If this gap is large, the model IS learning real structure, previously masked by label ambiguity.")


if __name__ == "__main__":
    main()
