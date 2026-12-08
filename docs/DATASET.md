
# PROMETHEUS-X Dataset Documentation

## 1. Dataset Name

MVTec Anomaly Detection (MVTec AD) - Bottle Category

## 2. Dataset Source

Official website:
https://www.mvtec.com/company/research/datasets/mvtec-ad

Research paper:
Paul Bergmann, Michael Fauser, David Sattlegger, and Carsten Steger,
"A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection",
IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2019.

## 3. Selected Category

Bottle

This project initially uses only the Bottle category to keep the first
implementation manageable on CPU hardware.

## 4. Dataset Structure

data/bottle/
- train/good/
- test/good/
- test/broken_large/
- test/broken_small/
- test/contamination/
- ground_truth/broken_large/
- ground_truth/broken_small/
- ground_truth/contamination/

## 5. Dataset Statistics

Training:
- Normal images: 209

Testing:
- Normal images: 20
- Broken large: 20
- Broken small: 22
- Contamination: 21
- Total test images: 83

Ground-truth masks:
- Broken large: 20
- Broken small: 22
- Contamination: 21
- Total masks: 63

Total images: 292

## 6. Data Preparation

- Images are loaded using Pillow.
- Images are converted to RGB.
- Images are resized to 224 x 224 pixels.
- Images are converted into PyTorch tensors.
- Ground-truth masks are resized using nearest-neighbor interpolation.
- Defect masks are converted into binary masks.

## 7. Training and Testing Strategy

Only normal training images are used for model development.

The test dataset contains normal and defective samples.

The three defect categories are:
- broken_large
- broken_small
- contamination

The test dataset is kept separate from model training.

## 8. Data Validation

The following checks have been completed:

- Training and test image counts verified.
- Ground-truth mask filenames matched with defect images.
- No missing masks found.
- No extra masks found.
- No exact duplicate image contents found.
- PyTorch dataset loading tested.
- PyTorch batch loading tested.

## 9. License and Usage

Dataset license: Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0).

The dataset is used for academic learning and non-commercial project development.

The original dataset license and readme files are retained in the local dataset directory.

Dataset images and masks are not uploaded to this GitHub repository.

Official license:
https://creativecommons.org/licenses/by-nc-sa/4.0/

## 10. Limitations

- The initial implementation uses only the Bottle category.
- The dataset contains a limited number of training images.
- Evaluation on this category does not establish performance on all industrial products.
- Results must be reported using actual experiments, not assumed values.
- The dataset does not represent every real-world manufacturing condition.

## 11. Project Status

Dataset preparation and initial loader validation completed.

Model training and evaluation are pending.
