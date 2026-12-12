"""Patch-based anomaly detection trained on good parts only (memory-bank nearest neighbour, PatchCore-style).

Training: collect patch features from good images, project them to a low dimension, and keep a random
coreset as the memory bank. Scoring: a patch's score is its distance to the nearest memory-bank patch, and an
image's score is the maximum patch score. Defects are patches with no close neighbour among good patches.
"""
from __future__ import annotations

import numpy as np

PATCH = 8
STRIDE = 4
PROJ_DIM = 16


def patches(img: np.ndarray, size: int = PATCH, stride: int = STRIDE) -> tuple[np.ndarray, tuple[int, int]]:
    h, w = img.shape
    rows = (h - size) // stride + 1
    cols = (w - size) // stride + 1
    out = np.empty((rows * cols, size * size), np.float32)
    k = 0
    for r in range(rows):
        for c in range(cols):
            out[k] = img[r * stride:r * stride + size, c * stride:c * stride + size].ravel()
            k += 1
    return out, (rows, cols)


class PatchDetector:
    def __init__(self, coreset: int = 1500, seed: int = 0) -> None:
        self.coreset = coreset
        self.rng = np.random.default_rng(seed)
        self.projection = np.random.default_rng(seed + 1).normal(
            0, 1 / np.sqrt(PATCH * PATCH), size=(PATCH * PATCH, PROJ_DIM)).astype(np.float32)
        self.bank: np.ndarray | None = None
        self.threshold: float | None = None
        self.grid: tuple[int, int] | None = None

    def _features(self, img: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
        p, grid = patches(img)
        self.grid = grid
        return p @ self.projection, grid

    def fit(self, good_images: list[np.ndarray], calibration: list[np.ndarray]) -> None:
        feats = np.concatenate([self._features(img)[0] for img in good_images])
        keep = self.rng.choice(len(feats), size=min(self.coreset, len(feats)), replace=False)
        self.bank = feats[keep]
        # Threshold: a margin above the worst good image in a held-out calibration set.
        scores = [self.image_score(img) for img in calibration]
        self.threshold = 1.1 * max(scores)

    def patch_scores(self, img: np.ndarray) -> np.ndarray:
        if self.bank is None:
            raise RuntimeError("fit() must be called first")
        feats, grid = self._features(img)
        d2 = ((feats[:, None, :] - self.bank[None, :, :]) ** 2).sum(axis=2)
        return np.sqrt(d2.min(axis=1)).reshape(grid)

    def image_score(self, img: np.ndarray) -> float:
        return float(self.patch_scores(img).max())

    def is_defective(self, img: np.ndarray) -> bool:
        if self.threshold is None:
            raise RuntimeError("fit() must be called first")
        return self.image_score(img) > self.threshold

    def locate(self, img: np.ndarray) -> tuple[int, int]:
        """Centre pixel (y, x) of the most anomalous patch."""
        scores = self.patch_scores(img)
        r, c = np.unravel_index(int(scores.argmax()), scores.shape)
        return r * STRIDE + PATCH // 2, c * STRIDE + PATCH // 2
