"""
inspect_rotation_consistency.py

Diagnostic: how "cube-like" are the objects in this dataset, and does
that correlate with anything? Near-cubic objects have genuine rotation
ambiguity (multiple valid rotations look identical), which could explain
the rotation-error plateau independent of any model/training issue.

Run with:
    python3 -m src.inspect_rotation_consistency
"""

import os
import numpy as np

from src.split import get_scene_split
from src.geometry import corners_to_box

DATA_ROOT = "data/dl_challenge"


def cubeness_score(dims: np.ndarray) -> float:
    """
    1.0 = perfect cube (all 3 dims equal), lower = more elongated/flat.
    Defined as min(dims) / max(dims) -- close to 1 means near-cubic,
    close to 0 means one dimension is much smaller/larger than others.
    """
    return float(dims.min() / dims.max())


def main():
    train_scenes, val_scenes, test_scenes = get_scene_split(DATA_ROOT)
    all_scenes = train_scenes + val_scenes + test_scenes

    cubeness_scores = []
    for scene in all_scenes:
        bbox_path = os.path.join(DATA_ROOT, scene, "bbox3d.npy")
        bbox3d = np.load(bbox_path)  # (K, 8, 3)

        for k in range(bbox3d.shape[0]):
            try:
                _, dims, _ = corners_to_box(bbox3d[k])
            except ValueError:
                continue  # degenerate box, skip
            cubeness_scores.append(cubeness_score(dims))

    cubeness_scores = np.array(cubeness_scores)

    print(f"Total objects analyzed: {len(cubeness_scores)}")
    print(f"Cubeness score (1.0 = perfect cube, lower = more elongated):")
    print(f"  mean  : {cubeness_scores.mean():.3f}")
    print(f"  median: {np.median(cubeness_scores):.3f}")
    print(f"  min   : {cubeness_scores.min():.3f}")
    print(f"  max   : {cubeness_scores.max():.3f}")
    print()
    print(f"Objects with cubeness > 0.8 (near-cubic, high rotation ambiguity): "
          f"{(cubeness_scores > 0.8).sum()} ({(cubeness_scores > 0.8).mean()*100:.1f}%)")
    print(f"Objects with cubeness > 0.9 (very close to cube): "
          f"{(cubeness_scores > 0.9).sum()} ({(cubeness_scores > 0.9).mean()*100:.1f}%)")
    print(f"Objects with cubeness < 0.5 (clearly elongated/flat, low ambiguity): "
          f"{(cubeness_scores < 0.5).sum()} ({(cubeness_scores < 0.5).mean()*100:.1f}%)")


if __name__ == "__main__":
    main()
