
# PROMETHEUS-X — Image Quality Validation

## 1. Objective

The Image Quality Validator checks whether an uploaded image is suitable for inspection before anomaly detection begins.

Its purpose is to prevent unsuitable images from silently entering the anomaly detection pipeline.

The validator currently checks:

1. Image resolution
2. Image blur
3. Mean brightness
4. Excessively bright pixels
5. Missing and corrupted image files

Images that fail a quality check receive the `MANUAL_REVIEW` status.

## 2. Implementation

Implementation file:

`ml/image_quality.py`

Main component:

`ImageQualityValidator`

The validator reads an image, corrects its EXIF orientation, converts it to RGB and calculates image-quality measurements.

### Current provisional thresholds

| Parameter | Threshold |
|---|---:|
| Minimum width | 224 pixels |
| Minimum height | 224 pixels |
| Minimum blur score | 15.0 |
| Minimum mean brightness | 30 |
| Maximum mean brightness | 225 |
| High-brightness pixel level | 245 |
| Maximum high-brightness pixel percentage | 40% |

These values are experimental heuristics, not universal image-quality standards.

## 3. Image Quality Checks

### 3.1 Resolution validation

Images smaller than 224 × 224 pixels are flagged with:

`LOW_RESOLUTION`

### 3.2 Blur detection

Blur detection uses the variance of the Laplacian operator.

A lower Laplacian variance generally indicates fewer high-frequency edges and image details.

Images with a blur score below 15.0 are flagged with:

`POSSIBLY_BLURRY`

The threshold was initially 20.0. It was changed to 15.0 after image `broken_large/003.png` received a score of 17.1811 but appeared reasonably sharp during visual inspection.

### 3.3 Mean brightness validation

The mean grayscale brightness is calculated across the image.

The acceptable range is 30–225.

Images outside this range are flagged as:

- `TOO_DARK`
- `TOO_BRIGHT`

### 3.4 High-brightness pixel validation

Mean brightness alone can fail to identify images containing large overexposed regions.

The validator therefore calculates the percentage of pixels with grayscale brightness greater than or equal to 245.

If this percentage exceeds 40%, the image is flagged with:

`TOO_BRIGHT`

Dataset comparison:

| Measurement | Percentage |
|---|---:|
| Dataset minimum | 34.42% |
| Dataset median | 35.57% |
| Dataset 95th percentile | 36.11% |
| Dataset maximum | 36.42% |
| Original control image | 35.92% |
| Synthetic bright image | 42.48% |

The 40% threshold was selected to distinguish the synthetic overexposed example from the observed dataset distribution.

It requires further validation on independent images.

## 4. Dataset Evaluation

Evaluation script:

`ml/evaluate_image_quality.py`

Dataset:

MVTec AD Bottle test set.

Total images evaluated: 83.

### Results

| Category | Total | Ready | Manual review |
|---|---:|---:|---:|
| Good | 20 | 20 | 0 |
| Broken large | 20 | 20 | 0 |
| Broken small | 22 | 22 | 0 |
| Contamination | 21 | 21 | 0 |
| **Total** | **83** | **83** | **0** |

Ready percentage: 100%

Manual-review percentage: 0%

Output:

`outputs/image_quality_evaluation.csv`

The result indicates that none of the 83 original test images triggered the current quality checks.

It does not establish 100% image-quality accuracy because the dataset does not provide ground-truth labels for blur, exposure or image usability.

## 5. Synthetic Stress Testing

Evaluation script:

`ml/test_image_quality_cases.py`

Five input cases were tested.

| Test case | Expected issue | Result |
|---|---|---|
| Original control | None | PASS |
| Blurred image | POSSIBLY_BLURRY | PASS |
| Dark image | TOO_DARK | PASS |
| Bright image | TOO_BRIGHT | PASS |
| Low-resolution image | LOW_RESOLUTION | PASS |

Results:

- Total tests: 5
- Passed: 5
- Failed: 0

Synthetic images were created from a normal bottle image.

The stress tests demonstrate that the expected problems can be detected in these controlled examples.

## 6. Error Handling Tests

Evaluation script:

`ml/test_image_quality_error_cases.py`

Two failure cases were tested.

| Test | Expected result | Actual result |
|---|---|---|
| Missing image | IMAGE_FILE_NOT_FOUND | PASS |
| Corrupted image | INVALID_OR_UNREADABLE_IMAGE | PASS |

Results:

- Total tests: 2
- Passed: 2
- Failed: 0

The validator returns `MANUAL_REVIEW` for both cases instead of crashing.

## 7. Blur Sensitivity Experiments

### 7.1 Single-image blur experiment

Evaluation script:

`ml/test_image_quality_blur_levels.py`

The original control image had a blur score of 39.9917.

| Condition | Blur score | Decision |
|---|---:|---|
| Original | 39.9917 | Ready |
| Gaussian radius 0.5 | 25.5477 | Ready |
| Gaussian radius 1.0 | 6.8569 | Manual review |
| Gaussian radius 1.5 | 3.0062 | Manual review |
| Gaussian radius 2.0 | 1.9878 | Manual review |
| Gaussian radius 3.0 | 1.3658 | Manual review |
| Gaussian radius 5.0 | 1.1191 | Manual review |
| Gaussian radius 8.0 | 1.0310 | Manual review |

### 7.2 Dataset-wide blur sensitivity

Evaluation script:

`ml/evaluate_blur_sensitivity_dataset.py`

The experiment evaluated 83 original images under four conditions:

- Original images
- Gaussian blur radius 0.5
- Gaussian blur radius 1.0
- Gaussian blur radius 1.5

Total evaluations: 332.

| Condition | Total | Flagged | Flag rate | Mean blur score |
|---|---:|---:|---:|---:|
| Original | 83 | 0 | 0.00% | 35.4137 |
| Radius 0.5 | 83 | 1 | 1.20% | 23.4349 |
| Radius 1.0 | 83 | 83 | 100.00% | 6.4424 |
| Radius 1.5 | 83 | 83 | 100.00% | 2.9322 |

All four defect and normal categories showed the same detection pattern at blur radii 1.0 and 1.5.

Output:

`outputs/blur_sensitivity_dataset_results.csv`

These results demonstrate sensitivity to the selected synthetic Gaussian blur levels.

They do not establish real-camera blur detection accuracy.

## 8. Current Decision Behaviour

The validator returns:

### READY_FOR_INSPECTION

The image passed all configured quality checks.

### MANUAL_REVIEW

The image failed one or more checks, or could not be read.

A manual-review result must not be interpreted as a confirmed product defect.

Similarly, a ready-for-inspection result does not mean that the product is defect-free. The image must still pass through anomaly detection.

## 9. Known Limitations

1. The thresholds are provisional and depend on the imaging conditions.
2. Laplacian variance is affected by image texture, edges, noise and defect structure.
3. A single blur threshold may not work for every camera or product type.
4. Brightness checks do not independently identify every lighting problem.
5. The overexposure threshold was selected using the current Bottle dataset distribution.
6. Synthetic stress tests do not represent every real-world camera condition.
7. The current evaluation uses only 83 images from one product category.
8. Independent real-camera images are required before claiming production reliability.

## 10. Conclusion

The PROMETHEUS-X Image Quality Validator now implements resolution, blur, mean brightness and overexposure checks, together with safe handling of missing and corrupted images.

The current implementation passed:

- 5 out of 5 synthetic image-quality stress tests.
- 2 out of 2 error-handling tests.
- Dataset-wide blur sensitivity evaluation across 332 image conditions.

All 83 original Bottle test images passed the configured quality checks.

These results establish a working experimental input-validation component. They do not establish production-ready image-quality performance.

## 11. Next Development Direction

The next development work should focus on:

1. Testing with independent real-camera images.
2. Improving exposure and blur assessment under different lighting conditions.
3. Integrating image-quality validation before anomaly detection.
4. Ensuring unsuitable images receive `MANUAL_REVIEW` rather than a normal or defect prediction.
