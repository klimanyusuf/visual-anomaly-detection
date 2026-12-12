"""Synthetic surface images: good parts have a repeating texture, defective parts add a bright blob.

Real inspection data replaces this module. The detector only sees float images, so nothing else changes.
"""
from __future__ import annotations

import numpy as np

SIZE = 64
BLOB = 12


def texture(rng: np.random.Generator, size: int = SIZE) -> np.ndarray:
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    img = np.zeros((size, size), np.float32)
    for fx, fy in [(0.20, 0.05), (0.07, 0.19), (0.31, 0.27)]:
        phase = rng.uniform(0, 0.15)  # small per-image variation, same texture family
        img += 0.5 * np.sin(fx * x + fy * y + phase)
    return img + rng.normal(0, 0.02, size=(size, size)).astype(np.float32)


def good_image(rng: np.random.Generator) -> np.ndarray:
    return texture(rng)


def defect_image(rng: np.random.Generator) -> tuple[np.ndarray, tuple[int, int]]:
    img = texture(rng)
    cy = int(rng.integers(BLOB, SIZE - BLOB))
    cx = int(rng.integers(BLOB, SIZE - BLOB))
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    bump = 1.5 * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * (BLOB / 3) ** 2)))
    return (img + bump.astype(np.float32)), (cy, cx)
