# PROMETHEUS-X — Distribution Shift Analysis

## 1. Objective

The objective of this stage is to examine whether incoming images exhibit changes in their spatial feature-distance distributions compared with a normal calibration reference.

The system uses nearest-neighbour patch distances to measure how incoming image features differ from the normal memory bank.

This stage investigates:

- Image-level distribution shift indicators.
- Spatial differences across predefined image regions.
- Statistical significance of observed differences.
- Robustness of the spatial findings.
- Limitations of interpreting feature-distance changes.

Important distinction:

A distribution-shift indicator does not automatically establish camera drift, lighting changes, environmental changes, or product defects.

## 2. Dataset and Experimental Setup

Dataset: MVTec AD Bottle.

| Parameter | Value |
|---|---:|
| Normal training images | 209 |
| Memory bank images | 167 |
| Normal calibration images | 42 |
| Normal test images | 20 |
| Total test images for shift evaluation | 83 |
| Random seed | 42 |
| Input image size | 224 × 224 |
| Feature map resolution | 112 × 112 |
| Feature dimension | 256 |
| Patch count per image | 12,544 |

The 42 calibration images are excluded from the memory bank. This separation prevents an image from being compared against its own stored features during calibration.

Memory bank:

`models/bottle_memory_bank_calibrated.pt`

Calibration configuration:

`configs/bottle_distribution_shift.json`

Calibration measurements:

`outputs/distribution_shift_calibration.csv`

## 3. Distribution Shift Detection Method

### 3.1 Patch-Level Distance

The feature extractor produces a spatial feature map for each input image.

Each patch feature is compared with the normal memory bank using nearest-neighbour cosine similarity.

The patch distance is:

`distance = 1 - maximum cosine similarity`

A smaller distance indicates greater similarity to at least one normal memory-bank feature.

### 3.2 Image-Level Shift Score

The image-level shift score is calculated using the 90th percentile of the patch distances.

This statistic represents the upper portion of the image's patch-distance distribution without relying exclusively on the single maximum patch distance.

| Parameter | Value |
|---|---:|
| Statistic | 90th percentile |
| Calibration images | 42 |
| Memory bank images | 167 |
| Reference P90 | 0.02483704 |
| Reference median | 0.02177036 |
| Reference mean | 0.02194509 |
| Reference standard deviation | 0.00207194 |
| Reference minimum | 0.01850604 |
| Reference maximum | 0.02761219 |

### 3.3 Empirical Upper-Tail P-Value

The incoming image score is compared with the 42 calibration scores.

The empirical upper-tail p-value is:

`p = (1 + number of calibration scores >= incoming score) / (42 + 1)`

The decision policy is:

| Empirical p-value | Decision |
|---|---|
| p <= 0.05 | DISTRIBUTION SHIFT SUSPECTED |
| 0.05 < p <= 0.10 | MANUAL REVIEW |
| p > 0.10 | NO SIGNIFICANT SHIFT EVIDENCE |

These are statistical decision categories, not probabilities that an image contains a defect.

## 4. Distribution Shift Evaluation

The evaluation was performed on 83 test images.

### 4.1 Overall Results

| Decision | Images | Percentage |
|---|---:|---:|
| Distribution shift suspected | 56 | 67.47% |
| Manual review | 11 | 13.25% |
| No significant shift evidence | 16 | 19.28% |
| Total | 83 | 100% |

### 4.2 Category-Wise Results

| Category | Total | Shift suspected | Manual review | No evidence |
|---|---:|---:|---:|---:|
| broken_large | 20 | 20 | 0 | 0 |
| broken_small | 22 | 13 | 5 | 4 |
| contamination | 21 | 20 | 1 | 0 |
| good | 20 | 3 | 5 | 12 |

The test labels identify product categories, not ground-truth distribution-shift conditions.

Therefore, these results must not be interpreted as distribution-shift detection accuracy, defect classification accuracy, or camera-drift detection accuracy.

Evaluation output:

`outputs/distribution_shift_evaluation.csv`

## 5. Spatial Distribution Analysis

### 5.1 Objective

The spatial analysis investigates whether the difference between normal calibration images and normal test images is distributed uniformly across the feature map.

Three geometric regions were defined using normalized radial distance from the feature-map centre.

| Region | Normalized radial range |
|---|---|
| Centre | 0.00–0.30 |
| Ring | 0.30–0.78 |
| Outer | 0.78–2.00 |

These are geometric regions, not semantic object segmentation masks.

### 5.2 Sample Counts

| Group | Images |
|---|---:|
| Normal calibration | 42 |
| Normal test | 20 |

For every image, five spatial distance summaries were calculated:

- Mean
- Median
- 90th percentile
- 95th percentile
- Maximum

The analysis therefore includes 15 region-and-metric comparisons.

Input files:

- `outputs/all_calibration_spatial_region_statistics.csv`
- `outputs/all_normal_test_spatial_comparison.csv`

### 5.3 Initial Statistical Test

A two-sided Mann–Whitney U test was applied to compare calibration and normal test image-level measurements.

Benjamini–Hochberg false discovery rate correction was applied across all 15 comparisons.

| Region | Metric | Raw p-value | Adjusted p-value | Rank-biserial effect | Result |
|---|---|---:|---:|---:|---|
| Centre | Mean | 0.420457 | 0.630686 | 0.1286 | Not significant |
| Centre | Median | 0.219723 | 0.385415 | 0.1952 | Not significant |
| Centre | P90 | 0.635256 | 0.808829 | 0.0762 | Not significant |
| Centre | P95 | 0.678795 | 0.808829 | 0.0667 | Not significant |
| Centre | Maximum | 0.700985 | 0.808829 | 0.0619 | Not significant |
| Ring | Mean | 0.002663 | 0.014695 | 0.4762 | Significant |
| Ring | Median | 0.002939 | 0.014695 | 0.4714 | Significant |
| Ring | P90 | 0.000723 | 0.010848 | 0.5357 | Significant |
| Ring | P95 | 0.004532 | 0.016996 | 0.4500 | Significant |
| Ring | Maximum | 0.815446 | 0.873692 | -0.0381 | Not significant |
| Outer | Mean | 0.203217 | 0.385415 | 0.2024 | Not significant |
| Outer | Median | 0.231249 | 0.385415 | 0.1905 | Not significant |
| Outer | P90 | 0.142050 | 0.385415 | 0.2333 | Not significant |
| Outer | P95 | 0.208615 | 0.385415 | 0.2000 | Not significant |
| Outer | Maximum | 0.963967 | 0.963967 | -0.0083 | Not significant |

Four of the 15 comparisons were statistically significant after correction.

All four significant comparisons belong to the ring region.

The strongest observed effect was for the ring-region P90 metric, with a rank-biserial effect of approximately 0.536.

Positive effects indicate that normal test measurements tend to be higher than calibration measurements.

Results file:

`outputs/spatial_mann_whitney_results.csv`

## 6. Image-Level Consistency Analysis

The spatial comparison was examined across individual normal test images.

For the ring region:

| Metric | Above 50th percentile | Above 75th percentile | Above 90th percentile | Empirical upper-tail p <= 0.05 |
|---|---:|---:|---:|---:|
| Mean | 16/20 | 13/20 | 8/20 | 5/20 |
| Median | 15/20 | 14/20 | 8/20 | 4/20 |
| P90 | 17/20 | 13/20 | 7/20 | 4/20 |
| P95 | 16/20 | 12/20 | 7/20 | 3/20 |

The upward tendency is distributed across multiple normal test images rather than being explained only by one extreme image.

However, not every normal test image is an extreme observation.

Outputs:

- `outputs/spatial_image_consistency.csv`
- `outputs/spatial_image_consistency_summary.csv`

## 7. Leave-One-Out Robustness Analysis

A leave-one-calibration-image-out analysis was performed.

In each iteration:

1. One calibration image was excluded.
2. The remaining 41 calibration images were used as the reference sample.
3. The spatial comparisons were repeated.
4. Benjamini–Hochberg correction was applied across the 15 comparisons.

A total of 42 iterations were completed.

### Results

| Region | Metric | Significant iterations |
|---|---|---:|
| Centre | Mean | 0/42 |
| Centre | Median | 0/42 |
| Centre | P90 | 0/42 |
| Centre | P95 | 0/42 |
| Centre | Maximum | 0/42 |
| Ring | Mean | 42/42 |
| Ring | Median | 42/42 |
| Ring | P90 | 42/42 |
| Ring | P95 | 42/42 |
| Ring | Maximum | 0/42 |
| Outer | Mean | 0/42 |
| Outer | Median | 0/42 |
| Outer | P90 | 0/42 |
| Outer | P95 | 0/42 |
| Outer | Maximum | 0/42 |

The four significant ring-region findings remained significant in all 42 leave-one-out iterations.

This indicates that the observed statistical difference does not depend on any single calibration image.

These iterations are sensitivity checks, not 42 independent experiments.

Outputs:

- `outputs/spatial_leave_one_out_results.csv`
- `outputs/spatial_leave_one_out_summary.csv`

## 8. Bootstrap Confidence Interval Analysis

Bootstrap analysis was performed with 10,000 iterations and random seed 42.

Calibration images and normal test images were independently resampled.

### 8.1 Rank-Biserial Effect

| Ring metric | Observed effect | Bootstrap 95% confidence interval |
|---|---:|---:|
| Mean | 0.4762 | [0.1714, 0.7429] |
| Median | 0.4714 | [0.1738, 0.7405] |
| P90 | 0.5357 | [0.2762, 0.7714] |
| P95 | 0.4500 | [0.1667, 0.7095] |

All four confidence intervals exclude zero.

The P90 metric has the strongest observed rank effect.

### 8.2 Absolute Distance Differences

| Ring metric | Mean difference | 95% confidence interval | Relative mean increase |
|---|---:|---:|---:|
| Mean | 0.00142377 | [0.00052920, 0.00228532] | 8.33% |
| Median | 0.00133607 | [0.00048935, 0.00219251] | 8.54% |
| P90 | 0.00308567 | [0.00145067, 0.00476227] | 10.46% |
| P95 | 0.00309210 | [0.00120931, 0.00500409] | 8.46% |

The absolute difference confidence intervals are above zero.

These results support an upward difference in ring-region feature distances for the sampled normal test images.

The confidence intervals are based on image-level resampling and are not adjusted confidence intervals for all four related metrics.

Outputs:

- `outputs/ring_bootstrap_confidence_intervals.csv`
- `outputs/ring_absolute_difference_bootstrap.csv`

## 9. Spatial Distribution Visualization

A publication-style comparison figure was generated.

It contains 15 panels:

- Three rows representing centre, ring, and outer regions.
- Five columns representing mean, median, P90, P95, and maximum.
- Calibration and normal test distributions.
- Individual image measurements overlaid on the boxplots.

The figure uses separate vertical scales for each panel.

Generated files:

- `outputs/spatial_distribution_comparison.png`
- `outputs/spatial_distribution_comparison.pdf`

The PNG is 5728 × 3710 pixels at approximately 300 DPI.

The figure was generated without modifying the distribution-shift detector, calibration reference, or decision thresholds.

## 10. Interpretation

The spatial analysis indicates that normal test images have higher nearest-normal patch-distance summaries in the predefined ring region compared with normal calibration images.

The strongest evidence is observed in:

- Ring mean distance.
- Ring median distance.
- Ring P90 distance.
- Ring P95 distance.

The statistical findings remained significant in all 42 leave-one-out sensitivity iterations.

The bootstrap confidence intervals also support positive differences in the four ring-region measurements.

In contrast, the centre and outer regions did not show statistically significant differences after multiple-comparison correction.

The ring-region maximum distance was also not statistically significant.

The results therefore indicate a spatially concentrated feature-distance difference rather than a uniform increase across the complete feature map.

This analysis does not establish the physical cause of that difference.

## 11. Limitations

1. The normal test sample contains only 20 images.
2. The analysis uses one dataset and one product category.
3. The radial masks are geometric regions and are not semantic segmentation of the bottle.
4. Feature-distance changes may be influenced by product appearance, acquisition conditions, image alignment, lighting, or other factors.
5. The analysis does not independently measure camera settings or environmental conditions.
6. The calibration reference and memory bank originate from the same dataset.
7. Spatial metrics and image-level measurements are related, so their statistical results should not be treated as independent evidence.
8. Leave-one-out analysis measures sensitivity to individual calibration images; it does not provide external validation.
9. The 83-image evaluation uses defect labels, not ground-truth distribution-shift labels.
10. Additional datasets, acquisition sessions, and controlled camera or lighting experiments are required to validate physical domain-shift detection.

## 12. Conclusion

The distribution-shift analysis successfully implements an image-level P90 patch-distance reference and an empirical upper-tail decision policy.

The spatial statistical investigation identifies a consistent upward difference in ring-region nearest-normal patch-distance summaries between 42 normal calibration images and 20 normal test images.

Four ring-region metrics remain statistically significant after false discovery rate correction.

The findings are supported by leave-one-out sensitivity analysis and bootstrap confidence intervals.

The appropriate conclusion is that the sampled normal test images exhibit a statistically supported spatial feature-distance difference relative to the calibration sample.

This is not sufficient evidence to claim confirmed camera drift, environmental drift, or a physical cause.

Further validation using independent acquisition sessions and controlled environmental changes is required.

## 13. Reproducibility and Output Files

### Configuration and calibration

- `configs/bottle_distribution_shift.json`
- `outputs/distribution_shift_calibration.csv`

### Distribution-shift evaluation

- `outputs/distribution_shift_evaluation.csv`

### Spatial comparison

- `outputs/all_calibration_spatial_region_statistics.csv`
- `outputs/all_normal_test_spatial_comparison.csv`
- `outputs/spatial_region_comparison.csv`
- `outputs/spatial_mann_whitney_results.csv`

### Robustness and bootstrap

- `outputs/spatial_image_consistency.csv`
- `outputs/spatial_image_consistency_summary.csv`
- `outputs/spatial_leave_one_out_results.csv`
- `outputs/spatial_leave_one_out_summary.csv`
- `outputs/ring_bootstrap_confidence_intervals.csv`
- `outputs/ring_absolute_difference_bootstrap.csv`

### Visualization

- `outputs/spatial_distribution_comparison.png`
- `outputs/spatial_distribution_comparison.pdf`

---

**Stage:** Distribution Shift Detection and Spatial Statistical Analysis

**Project:** PROMETHEUS-X

**Dataset:** MVTec AD Bottle

**Status:** Analysis and visualization completed; independent physical drift validation remains future work.
