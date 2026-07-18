"""
split.py
--------
Reproducible train/val/test split, done at the SCENE level (not per-object),
to avoid leaking objects from the same room across splits.
"""

import os
import random


def get_scene_split(data_root: str, train_frac=0.8, val_frac=0.1, seed=42):
    all_scenes = sorted(os.listdir(data_root))

    rng = random.Random(seed)
    rng.shuffle(all_scenes)

    n = len(all_scenes)
    n_train = int(train_frac * n)
    n_val = int(val_frac * n)

    train_scenes = all_scenes[:n_train]
    val_scenes = all_scenes[n_train:n_train + n_val]
    test_scenes = all_scenes[n_train + n_val:]

    return train_scenes, val_scenes, test_scenes


if __name__ == "__main__":
    import sys
    data_root = sys.argv[1] if len(sys.argv) > 1 else "."
    train, val, test = get_scene_split(data_root)
    print(f"train: {len(train)}, val: {len(val)}, test: {len(test)}")
