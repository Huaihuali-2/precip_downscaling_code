"""HDF5 CorrDiff / QPE dataset loader used by evaluation scripts."""

from __future__ import annotations

import random
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from lightweight_corrdiff import SQRT_MAX


class CorrDiffDataset(Dataset):
    """QPE dataset: LR ERA5-style inputs + HR NIMROD targets."""

    # Channel indices for directional wind components in the 54-ch LR input
    _U_CHANNELS = [0, 28, 29, 30, 31, 32, 33]  # u10 + u_1000..u_300
    _V_CHANNELS = [1, 34, 35, 36, 37, 38, 39]  # v10 + v_1000..v_300

    def __init__(self, data_dir: str, split: str = "train", augment: bool = False):
        self.data_dir = Path(data_dir)
        self.augment = augment
        pattern = {
            "train": "qpe_train_part*.h5",
            "valid": "qpe_val*.h5",
            "test": "qpe_test_part*.h5",
        }[split]
        self.files = sorted(self.data_dir.glob(pattern))
        if not self.files:
            raise FileNotFoundError(f"No {split} files in {data_dir}")

        self.total_samples = 0
        self.file_indices = []
        for fp in self.files:
            with h5py.File(fp, "r") as f:
                n = f["inputs"].shape[0]
                self.file_indices.append((self.total_samples, self.total_samples + n, fp))
                self.total_samples += n
        aug_str = " (augment=ON)" if augment else ""
        print(f"  [{split}] {len(self.files)} files, {self.total_samples} samples{aug_str}")

    def __len__(self):
        return self.total_samples

    def __getitem__(self, idx):
        for start, end, fp in self.file_indices:
            if start <= idx < end:
                local = idx - start
                with h5py.File(fp, "r") as f:
                    img_lr = torch.from_numpy(f["inputs"][local]).float()
                    img_clean = torch.from_numpy(f["targets"][local]).float().unsqueeze(0)
                if self.augment:
                    img_clean, img_lr = self._apply_augment(img_clean, img_lr)
                return img_clean, img_lr
        raise IndexError(idx)

    def compute_sample_weights(
        self,
        thresholds_mmh=(4.0, 8.0, 16.0),
        boost_factors=(5.0, 10.0, 20.0),
    ):
        """Per-sample weights for WeightedRandomSampler (heavy-rain boost)."""
        weights = np.ones(self.total_samples, dtype=np.float64)
        for start, end, fp in self.file_indices:
            with h5py.File(fp, "r") as f:
                targets = f["targets"][:]
            for i in range(targets.shape[0]):
                max_norm = float(targets[i].max())
                sqrt_val = (max_norm + 1.0) / 2.0 * SQRT_MAX
                max_mmh = sqrt_val ** 2 / 32.0
                for thr, boost in zip(thresholds_mmh, boost_factors):
                    if max_mmh >= thr:
                        weights[start + i] = boost
        counts = {
            f">={t}mm/h": int((weights >= b).sum())
            for t, b in zip(thresholds_mmh, boost_factors)
        }
        print(f"  Weighted sampling: {counts}")
        return weights

    @staticmethod
    def _apply_augment(img_clean: torch.Tensor, img_lr: torch.Tensor):
        """Synchronized flips; wind U/V signs flipped for physical consistency."""
        if random.random() < 0.5:
            img_clean = torch.flip(img_clean, [-1])
            img_lr = torch.flip(img_lr, [-1])
            img_lr[CorrDiffDataset._U_CHANNELS] *= -1
        if random.random() < 0.5:
            img_clean = torch.flip(img_clean, [-2])
            img_lr = torch.flip(img_lr, [-2])
            img_lr[CorrDiffDataset._V_CHANNELS] *= -1
        return img_clean, img_lr
