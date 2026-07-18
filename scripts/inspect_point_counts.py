"""
inspect_point_counts.py
------------------------
One-off diagnostic: check the real distribution of per-object point counts
across the actual dataset, so num_points in the Dataset class is chosen
from evidence rather than guessed.
"""

import os
import numpy as np
from src.split import get_scene_split


def main(data_root):
    train_scenes, val_scenes, test_scenes = get_scene_split(data_root)
    all_scenes = train_scenes + val_scenes + test_scenes

    counts = []
    for scene in all_scenes:
        mask_path = os.path.join(data_root, scene, "mask.npy")
        mask = np.load(mask_path)  # (K, H, W)
        for k in range(mask.shape[0]):
            counts.append(int(mask[k].sum()))

    counts = np.array(counts)
    print(f"Total objects across all scenes: {len(counts)}")
    print(f"Min points per object   : {counts.min()}")
    print(f"Max points per object   : {counts.max()}")
    print(f"Mean points per object  : {counts.mean():.1f}")
    print(f"Median points per object: {np.median(counts):.1f}")
    print(f"5th percentile          : {np.percentile(counts, 5):.1f}")
    print(f"25th percentile         : {np.percentile(counts, 25):.1f}")
    print(f"75th percentile         : {np.percentile(counts, 75):.1f}")
    print(f"95th percentile         : {np.percentile(counts, 95):.1f}")
    print(f"Objects with < 100 points: {(counts < 100).sum()} ({(counts < 100).mean()*100:.1f}%)")
    print(f"Objects with < 512 points: {(counts < 512).sum()} ({(counts < 512).mean()*100:.1f}%)")


if __name__ == "__main__":
    import sys
    data_root = sys.argv[1] if len(sys.argv) > 1 else "data/dl_challenge"
    main(data_root)
