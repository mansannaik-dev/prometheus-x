
# PROMETHEUS-X — Localization Experiments

## 1. Objective

The objective of these experiments is to improve pixel-level anomaly localization in the MVTec AD Bottle dataset.

The experiments investigate whether Gaussian smoothing and morphological closing can improve the localization of defects produced by the PatchCore-like anomaly detection pipeline.

All experiments use:

- Dataset: MVTec AD — Bottle
- Feature extractor: Pretrained ResNet18
- Feature dimensions: 256
- Feature map resolution: 112 × 112
- Final anomaly map resolution: 224 × 224
- Memory bank: 8,016 normal image patches
- Calibration images: 42 normal images
- Test images: 83
- Ground-truth defect masks: 63

## 2. Experimental configurations

| Experiment | Gaussian kernel | Sigma | Pixel threshold | Morphological operation |
|---|---|---|---|---|
| Baseline | None | None | 0.091926 | None |
| Gaussian 3×3 | 3×3 | 0.8 | 0.090446 | None |
| Gaussian 5×5 | 5×5 | 1.0 | 0.088973 | None |
| Gaussian 7×7 | 7×7 | 1.5 | 0.086217 | None |
| Gaussian 7×7 + Closing | 7×7 | 1.5 | 0.086217 | 5×5 elliptical closing |

Each pixel threshold was calibrated using normal calibration images.

## 3. Aggregate localization results

Evaluation was performed on all 83 test images.

| Metric | Baseline | 3×3 | 5×5 | 7×7 | 7×7 + Closing |
|---|---:|---:|---:|---:|---:|
| Accuracy | 95.15% | 95.18% | 95.22% | 95.29% | 95.30% |
| Precision | 76.42% | 76.40% | 76.34% | 76.27% | 76.34% |
| Recall | 23.14% | 24.02% | 24.94% | 26.75% | 26.96% |
| F1-score | 0.3553 | 0.3655 | 0.3760 | 0.3960 | 0.3984 |
| IoU | 0.2160 | 0.2236 | 0.2315 | 0.2469 | 0.2488 |

### Interpretation

1. Gaussian smoothing improved recall across the tested configurations.
2. The 7×7 Gaussian configuration achieved better aggregate F1-score and IoU than the smaller smoothing configurations.
3. Morphological closing produced a small additional improvement.
4. Precision decreased slightly compared with the unsmoothed baseline.
5. The overall recall remains low, meaning many actual defect pixels are still missed.

The improvement is measurable but not sufficient to claim accurate defect localization.

## 4. Category-wise results

### 7×7 Gaussian smoothing

| Category | Precision | Recall | F1-score | IoU |
|---|---:|---:|---:|---:|
| broken_large | 0.8364 | 0.2814 | 0.4211 | 0.2667 |
| broken_small | 0.7373 | 0.6237 | 0.6758 | 0.5103 |
| contamination | 0.6344 | 0.1151 | 0.1949 | 0.1079 |

### 7×7 Gaussian smoothing + morphological closing

| Category | Precision | Recall | F1-score | IoU |
|---|---:|---:|---:|---:|
| broken_large | 0.8373 | 0.2838 | 0.4240 | 0.2690 |
| broken_small | 0.7385 | 0.6284 | 0.6790 | 0.5140 |
| contamination | 0.6339 | 0.1158 | 0.1959 | 0.1086 |

### Category-wise observations

- **broken_large:** Small improvement in recall, F1-score and IoU.
- **broken_small:** Best localization performance among the three defect categories.
- **contamination:** Localization remains weak, with low recall and IoU.
- Morphological closing provides only a small improvement across the reported category aggregates.

Normal images have no positive ground-truth defect pixels, so their pixel-level metrics require separate interpretation.

## 5. Morphological closing experiment

Morphological closing was applied after thresholding the smoothed anomaly map.

Configuration:

- Gaussian kernel: 7×7
- Gaussian sigma: 1.5
- Pixel threshold: 0.086217
- Morphological operation: Closing
- Structuring element: 5×5 elliptical kernel

Aggregate results:

| Metric | Result |
|---|---:|
| True Positives | 64,851 |
| True Negatives | 3,903,932 |
| False Positives | 20,101 |
| False Negatives | 175,724 |
| Precision | 0.7634 |
| Recall | 0.2696 |
| F1-score | 0.3984 |
| IoU | 0.2488 |

The operation connects some nearby predicted regions and fills small gaps. However, it cannot recover defect areas that have no strong anomaly activation.

## 6. Visual inspection

The following visualizations were generated for `broken_large/000.png`:

- `outputs/closing_original.png`
- `outputs/closing_heatmap.png`
- `outputs/closing_overlay.png`
- `outputs/closing_ground_truth.png`
- `outputs/closing_predicted_mask.png`

Visual observations:

1. Strong anomaly activations occur around parts of the right and lower-right bottle regions.
2. Morphological closing connects or fills some nearby predicted regions.
3. The predicted mask still contains disconnected regions.
4. A substantial portion of the curved ground-truth defect remains undetected.

Single-image results for this example:

| Metric | Result |
|---|---:|
| True Positives | 1,857 |
| False Positives | 453 |
| False Negatives | 3,593 |
| Precision | 0.8039 |
| Recall | 0.3407 |
| IoU | 0.3146 |

These single-image results must not be confused with the aggregate results across all test images.

## 7. Conclusion

Among the tested configurations, 7×7 Gaussian smoothing followed by 5×5 elliptical morphological closing achieved the highest observed aggregate F1-score and IoU.

However:

- The improvements over 7×7 smoothing alone are small.
- Defect localization is still incomplete.
- Contamination remains particularly difficult to localize.
- Additional research is required to improve feature representation and localization quality.

Therefore, this configuration is retained as an experimental candidate rather than a proven optimal solution.

## 8. Experimental limitations

1. The calibration set contains only 42 normal images.
2. The test set has been used to compare multiple post-processing configurations.
3. Consequently, the best observed test result is exploratory and may be affected by test-set selection bias.
4. Pixel-level metrics depend on the chosen threshold and resizing procedure.
5. High pixel accuracy alone does not demonstrate good defect localization because normal pixels greatly outnumber defect pixels.
6. Further evaluation should use a separate validation set for selecting post-processing parameters and an untouched test set for final reporting.

## 9. Next research direction

Further development should investigate:

- Improving feature representation for subtle defects.
- Better localization of contamination defects.
- Confidence and uncertainty estimation.
- Image-quality validation and manual-review decisions.
- Independent validation of the final localization configuration.

All reported values are experimental results from the current Bottle dataset and should not be interpreted as guaranteed industrial inspection performance.
