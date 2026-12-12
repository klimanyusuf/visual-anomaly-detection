"""Active learning: pick the unlabeled images the detector is least sure about, for a human to label.

An image whose score sits near the decision threshold is the most informative to label. Images far above or
far below it are already clear and add little to the next model.
"""
from __future__ import annotations

import numpy as np


def most_uncertain(scores: np.ndarray, threshold: float, k: int) -> list[int]:
    """Indices of the k scores closest to the threshold, nearest first (ties broken by index)."""
    margin = np.abs(np.asarray(scores, dtype=np.float64) - threshold) / threshold
    order = np.lexsort((np.arange(len(scores)), margin))
    return [int(i) for i in order[:k]]
