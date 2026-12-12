import numpy as np
import pytest

from anomaly.active import most_uncertain
from anomaly.data import BLOB, defect_image, good_image
from anomaly.model import PATCH, STRIDE, PatchDetector, patches


@pytest.fixture(scope="module")
def detector():
    rng = np.random.default_rng(10)
    train = [good_image(rng) for _ in range(20)]
    calibration = [good_image(rng) for _ in range(10)]
    d = PatchDetector(coreset=1500, seed=0)
    d.fit(train, calibration)
    return d


def test_patch_grid_matches_the_stride_arithmetic():
    p, grid = patches(np.zeros((64, 64), np.float32))
    assert grid == ((64 - PATCH) // STRIDE + 1, (64 - PATCH) // STRIDE + 1)
    assert p.shape == (grid[0] * grid[1], PATCH * PATCH)


def test_memory_bank_is_bounded_by_the_coreset_size(detector):
    assert detector.bank.shape[0] == 1500


def test_fit_requires_training_before_scoring():
    with pytest.raises(RuntimeError):
        PatchDetector().image_score(np.zeros((64, 64), np.float32))


def test_good_parts_are_rarely_flagged(detector):
    rng = np.random.default_rng(777)
    flags = [detector.is_defective(good_image(rng)) for _ in range(20)]
    assert sum(flags) / len(flags) <= 0.05


def test_defective_parts_are_detected(detector):
    rng = np.random.default_rng(888)
    hits = sum(detector.is_defective(defect_image(rng)[0]) for _ in range(20))
    assert hits / 20 >= 0.90


def test_the_defect_is_localized_near_the_blob(detector):
    rng = np.random.default_rng(999)
    located, total = 0, 0
    for _ in range(20):
        img, (cy, cx) = defect_image(rng)
        if not detector.is_defective(img):
            continue
        total += 1
        y, x = detector.locate(img)
        if abs(y - cy) <= BLOB and abs(x - cx) <= BLOB:
            located += 1
    assert total > 0 and located / total >= 0.8


def test_scoring_is_deterministic(detector):
    img = good_image(np.random.default_rng(3))
    assert detector.image_score(img) == detector.image_score(img)


def test_most_uncertain_picks_scores_nearest_the_threshold():
    scores = np.array([0.1, 0.95, 1.5, 1.02, 3.0])
    assert most_uncertain(scores, threshold=1.0, k=2) == [3, 1]  # 1.02 is nearer 1.0 than 0.95


def test_most_uncertain_is_stable_on_ties():
    assert most_uncertain(np.array([1.2, 0.8, 1.2]), threshold=1.0, k=3) == [0, 1, 2]
