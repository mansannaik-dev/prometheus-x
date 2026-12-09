
# PROMETHEUS-X — Confidence Calibration and Uncertainty Analysis

## 1. Objective

The objective of this stage is to improve the reliability of inspection decisions.

The system should avoid forcing every input image into a normal or defective classification when the model's evidence is uncertain.

This stage introduces a normal-reference statistical measure and a three-state inspection decision policy.

Important distinction:

An anomaly score and a normal-reference p-value are not probabilities that a product is defective.

## 2. Existing Calibration Configuration

The existing image-level anomaly threshold was obtained using normal calibration images.

Configuration file:

`configs/bottle_threshold.json`

Calibration details:

| Parameter | Value |
|---|---:|
| Dataset | MVTec AD Bottle |
| Normal calibration images | 42 |
| Memory bank images | 167 |
| Calibration percentile | 95th percentile |
| Image anomaly threshold | 0.113594 |
| Score type | Maximum patch cosine distance |
| Random seed | 42 |

The calibration scores are stored in:

`outputs/calibration_scores.csv`

### Calibration score distribution

| Measurement | Value |
|---|---:|
| Minimum | 0.068275 |
| Maximum | 0.135374 |
| Mean | 0.089225 |
| Scores greater than 0.113594 | 3 |
| Total calibration images | 42 |

The existing threshold is retained. The uncertainty evaluator does not modify the anomaly detector's memory bank or image threshold.

## 3. Normal-Reference Uncertainty Method

Implementation file:

`ml/uncertainty.py`

Component:

`NormalReferenceUncertainty`

The evaluator compares a new image's anomaly score with the scores from normal calibration images.

It calculates an empirical upper-tail p-value:

\[
p = \frac{1 + \#\{s_i \geq s\}}{n+1}
\]

Where:

- `s` is the incoming image anomaly score.
- `s_i` is a normal calibration image score.
- `n` is the number of normal calibration samples.
- The numerator includes the incoming sample through the additional one.

For this project:

- Calibration samples: 42
- Minimum possible p-value: 1/43 = 0.023256

A larger anomaly score generally produces a smaller normal-reference p-value.

The value describes how unusual the score is relative to the calibration scores. It is not the probability that an image contains a defect.

## 4. Three-State Inspection Decision Policy

The initial policy uses:

| Parameter | Value |
|---|---:|
| Anomaly p-value threshold | 0.05 |
| Manual-review p-value threshold | 0.10 |

Decision rules:

| Condition | Decision |
|---|---|
| p-value <= 0.05 | ANOMALY SUSPECTED |
| 0.05 < p-value <= 0.10 | MANUAL REVIEW |
| p-value > 0.10 | NORMAL CANDIDATE |

The three states are deliberately different from a binary defect classifier.

### Meaning of each decision

**ANOMALY SUSPECTED**

The anomaly score is unusually high relative to the normal calibration distribution. The image requires an anomaly inspection or follow-up.

**MANUAL REVIEW**

The score falls in the intermediate uncertainty region. The system does not make an automatic normal or anomaly decision.

**NORMAL CANDIDATE**

The score is not sufficiently unusual relative to the normal calibration data. This does not guarantee that the product is defect-free.

## 5. Unit Testing

Test file:

`ml/test_uncertainty.py`

The following behaviours were tested:

1. ANOMALY SUSPECTED decision.
2. MANUAL REVIEW decision.
3. NORMAL CANDIDATE decision.
4. Equal calibration scores.
5. Calibration sample count.
6. Loading the actual calibration CSV.
7. Rejection of an empty calibration set.
8. Rejection of invalid anomaly scores.
9. Rejection of non-finite scores.
10. Rejection of invalid calibration scores.
11. Rejection of incorrectly ordered decision thresholds.

Results:

| Test metric | Result |
|---|---:|
| Total tests | 11 |
| Passed | 11 |
| Failed | 0 |

The uncertainty unit tests completed successfully.

## 6. Evaluation on the 83-Image Test Dataset

Evaluation script:

`ml/evaluate_uncertainty_policy.py`

Input:

`outputs/calibrated_full_evaluation.csv`

Output:

`outputs/uncertainty_policy_evaluation.csv`

The new decision policy was evaluated using the existing anomaly scores from all 83 test images.

No additional feature extraction was required.

### Overall decision distribution

| Decision | Images | Percentage |
|---|---:|---:|
| ANOMALY SUSPECTED | 60 | 72.29% |
| MANUAL REVIEW | 4 | 4.82% |
| NORMAL CANDIDATE | 19 | 22.89% |
| **Total** | **83** | **100%** |

### Category-wise decision distribution

| Category | Total | Anomaly | Review | Normal |
|---|---:|---:|---:|---:|
| good | 20 | 1 | 3 | 16 |
| broken_large | 20 | 20 | 0 | 0 |
| broken_small | 22 | 22 | 0 | 0 |
| contamination | 21 | 17 | 1 | 3 |

## 7. Manual Review Analysis

Four images received MANUAL REVIEW.

| Actual category | Images sent for review |
|---|---:|
| Normal images | 3 |
| Defective images | 1 |
| **Total** | **4** |

The manual-review state provides an alternative to forcing an uncertain image into an automatic classification.

However, three defective contamination images were classified as NORMAL CANDIDATE rather than being sent for manual review. This remains an important limitation.

## 8. Automatic Decision Metrics

Manual-review cases are excluded from automatic classification metrics.

Confusion counts:

| Metric | Count |
|---|---:|
| True positive | 59 |
| False positive | 1 |
| True negative | 16 |
| False negative | 3 |
| Automatically decided | 79 |
| Manual review | 4 |

Automatic decision coverage:

\[
\frac{79}{83}\times100 = 95.18\%
\]

Selective accuracy:

\[
\frac{59+16}{79}\times100 = 94.94\%
\]

Selective accuracy applies only to the images that received automatic decisions.

### Comparison with the original binary detector

| Metric | Original detector | Uncertainty policy |
|---|---:|---:|
| True positive | 59 | 59 |
| False positive | 2 | 1 |
| True negative | 18 | 16 |
| False negative | 4 | 3 |
| Accuracy on all 83 images | 92.77% | Not directly applicable |
| Automatic coverage | 100% | 95.18% |

The 94.94% selective accuracy must not be compared directly with the original detector's 92.77% full-test accuracy because four cases are excluded from the new policy's selective accuracy.

The uncertainty policy introduces abstention but does not eliminate false negatives.

## 9. Difficult Case Analysis

Visualization script:

`ml/visualize_uncertainty_cases.py`

Generated file:

`outputs/uncertainty_cases_contact_sheet.png`

Eight difficult cases were identified.

| Image | Category | Actual label | Normal-reference p-value | Decision |
|---|---|---|---:|---|
| 002.png | good | Normal | 0.093023 | Manual review |
| 009.png | good | Normal | 0.093023 | Manual review |
| 010.png | good | Normal | 0.069767 | Manual review |
| 015.png | good | Normal | 0.046512 | Anomaly suspected |
| 002.png | contamination | Defective | 0.302326 | Normal candidate |
| 011.png | contamination | Defective | 0.093023 | Manual review |
| 012.png | contamination | Defective | 0.255814 | Normal candidate |
| 019.png | contamination | Defective | 0.209302 | Normal candidate |

### Visual observations

The normal images have broadly similar circular bottle-mouth structures, but variations in reflections and surface edges can trigger high anomaly responses.

The contamination images show different visual patterns:

- `contamination/002.png`: Small localized interior spot.
- `contamination/011.png`: Noticeable cloudy brown region.
- `contamination/012.png`: Localized interior contamination.
- `contamination/019.png`: Broad brown discoloration.

The model does not respond consistently to these different contamination patterns.

## 10. Anomaly Heatmap Investigation

Visualization script:

`ml/visualize_uncertainty_anomaly_maps.py`

Generated file:

`outputs/uncertainty_anomaly_maps_contact_sheet.png`

Configuration:

| Parameter | Value |
|---|---:|
| Memory bank | 8,016 × 256 |
| Feature map | 112 × 112 |
| Display resolution | 224 × 224 |
| Gaussian kernel | 7 × 7 |
| Gaussian sigma | 1.5 |
| Visualized cases | 8 |

The contact sheet contains:

1. Original image.
2. Smoothed anomaly heatmap.
3. Anomaly overlay.
4. Ground-truth defect mask.

### Visual findings

**Normal images**

Strong activations appear around parts of the circular bottle rim. Reflections and normal structural variations may contribute to false anomaly responses.

**Contamination/002.png**

Some localized activation appears near the lower interior region, but the overall score is not sufficiently unusual relative to the normal calibration distribution.

**Contamination/011.png**

The heatmap shows substantial activation in the contaminated interior region. This is a promising example.

**Contamination/012.png**

The strongest activation is concentrated around circular structures, while much of the central contaminated region receives weaker activation.

**Contamination/019.png**

Some activation overlaps parts of the crescent-shaped defect, but surrounding bottle structures also generate responses.

Heatmap intensity represents anomaly scores, not defect probabilities.

## 11. Pixel-Level Localization Overlap Analysis

Analysis script:

`ml/analyze_uncertainty_localization_overlap.py`

Output:

`outputs/uncertainty_localization_overlap.csv`

Four contamination images were evaluated using their ground-truth defect masks.

Configuration:

- Pixel threshold: 0.086217
- Gaussian kernel: 7 × 7
- Gaussian sigma: 1.5
- Display resolution: 224 × 224

### Results

| Image | Mean defect score | Mean background score | Defect pixel recall | Pixel ROC-AUC |
|---|---:|---:|---:|---:|
| 002.png | 0.056742 | 0.012743 | 0.0117 | 0.9846 |
| 011.png | 0.051036 | 0.012479 | 0.0159 | 0.9592 |
| 012.png | 0.024663 | 0.013113 | 0.0030 | 0.6953 |
| 019.png | 0.040964 | 0.009350 | 0.0114 | 0.9632 |

### Interpretation

For images 002, 011 and 019, mean defect scores are higher than mean background scores, and their pixel ROC-AUC values are high.

However, their defect pixel recall remains very low at the existing pixel threshold.

Image 012 has a lower pixel ROC-AUC, indicating weaker separation between defect and background scores.

These results reveal two separate limitations:

1. The existing pixel threshold misses many pixels even when defect scores are distinguishable from background scores.
2. The feature representation has difficulty separating certain contamination patterns.

The four selected test images are diagnostic examples and must not be used to tune the model.

## 12. Engineering Findings

The current uncertainty evaluator introduces an explicit MANUAL REVIEW state, which is useful for cases with intermediate anomaly scores.

However, it does not solve the underlying feature-representation problem.

Important findings:

1. Some normal bottle reflections receive high anomaly scores.
2. Some contamination patterns receive anomaly scores comparable to normal images.
3. Contamination/012.png has weaker pixel-level separation.
4. The existing pixel threshold produces very low defect pixel recall in the four investigated cases.
5. Normal-reference p-values describe score unusualness, not the probability of a defect.
6. Only 42 normal calibration images are available, limiting the resolution of empirical p-values.

The current policy should be treated as an experimental decision mechanism rather than a production-validated confidence system.

## 13. Known Limitations

1. Calibration uses only 42 normal images.
2. The calibration distribution must represent the normal production environment.
3. Empirical p-values depend on calibration and future normal scores being sufficiently comparable.
4. The policy has been evaluated on a single product category.
5. Test-set results do not demonstrate generalization to new cameras, lighting or products.
6. Some defective contamination images are still classified as NORMAL CANDIDATE.
7. Selective accuracy excludes MANUAL REVIEW cases.
8. Pixel ROC-AUC on four selected examples is diagnostic, not a replacement for full-dataset evaluation.
9. No claim of calibrated defect probability is made.

## 14. Conclusion

PROMETHEUS-X now includes an experimental normal-reference uncertainty evaluator with three inspection states:

- ANOMALY SUSPECTED
- MANUAL REVIEW
- NORMAL CANDIDATE

The implementation passed 11 unit tests and was evaluated on all 83 Bottle test images.

The policy achieved 95.18% automatic decision coverage and 94.94% selective accuracy, with four cases assigned to manual review.

Further work is required to improve contamination detection, reduce normal-image false alarms and evaluate the uncertainty mechanism on independent data.

## 15. Next Development Direction

The next engineering work should investigate:

1. Better feature representation for contamination defects.
2. Reducing false anomaly activations caused by normal bottle reflections.
3. Improving defect localization recall.
4. Validating uncertainty decisions on independent data.
5. Integrating the uncertainty mechanism into the main detector only after its decision behaviour is verified.

The existing calibration and localization thresholds should remain unchanged during this investigation.
