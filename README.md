# visual-anomaly-detection

Finds surface defects in images by learning only from good parts, then localizes each defect and picks the next images a human should label.

## How it works

- **Training on good parts only.** Defects are rare and varied, so the model learns what normal looks like. Features are 8x8 patches, projected to 16 dimensions and kept in a memory bank (a random coreset of 1500).
- **Scoring.** A patch's score is its distance to the nearest good patch. An image's score is its most anomalous patch.
- **Threshold.** Set 10% above the worst good image in a calibration set.
- **Localization.** The most anomalous patch gives the defect's position.
- **Active learning.** Images whose score sits closest to the threshold are the most useful to label next.

This follows the PatchCore idea: nearest-neighbour distance to a memory bank of normal features. The real method uses a pretrained CNN for features and a greedy coreset. Here the features are raw pixels, so the project runs on CPU with numpy alone.

## Run

```bash
pip install -r requirements.txt
pytest -q   # 9 tests
```

## Measured by the tests

- At most 5% of good images flagged on a fresh set of 20
- At least 90% of defect images detected
- At least 80% of detected defects localized within one blob radius of their true position
- Active selection returns the scores nearest the threshold, stably on ties

## Limits

- **Synthetic data.** The texture and blob are simulated. Real surfaces have more variation, and the threshold must be recalibrated on real good parts.
- **Raw-pixel features.** A pretrained CNN features far better texture variation and lighting changes. Swapping the feature extractor changes only `_features`.
- **Image-level threshold.** A production line usually needs a per-product threshold and a pixel-level false-alarm budget.
- **Calibration set size.** Ten calibration images give a noisy threshold. Use a few hundred good parts in production.
