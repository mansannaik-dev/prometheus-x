
# PROMETHEUS-X

### Detect the Defect That Your Model Has Never Been Trained to Recognize.

PROMETHEUS-X is an AI-powered industrial anomaly detection project that aims to identify unusual product defects, including defect patterns not included in the training data.

Unlike traditional defect classification systems that learn from predefined defect categories, this project focuses on learning the appearance of normal products and identifying deviations from normal patterns.

## Problem Statement

Traditional industrial inspection systems may struggle to identify defects that were not included in their training datasets.

PROMETHEUS-X explores an open-set anomaly detection approach to identify unfamiliar abnormalities, localize suspicious regions and support human inspection.

## Project Objectives

- Learn normal product appearance using normal training images.
- Detect unusual and previously unseen defect patterns.
- Generate anomaly heatmaps to highlight suspicious regions.
- Estimate defect severity using anomaly strength and affected area.
- Monitor image quality and distribution shifts.
- Provide clear inspection decisions and explanations.

## Planned Features

- Normal-only training approach
- Open-set anomaly detection
- Defect localization using heatmaps
- Estimated severity assessment
- Image quality checks
- Distribution-shift awareness
- Manual review decision policy
- Inspection history and reporting

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Machine Learning | PyTorch |
| Computer Vision | OpenCV |
| Anomaly Detection | PatchCore |
| Backend | FastAPI |
| Frontend | React + TypeScript |
| Database | SQLite |
| Version Control | Git and GitHub |

## Project Architecture

The planned system consists of:

1. Data Preparation
2. Machine Learning and Anomaly Detection
3. Image Analysis and Decision Pipeline
4. Backend API
5. Frontend Dashboard
6. Inspection History and Reports

## Project Structure

```text
PROMETHEUS-X/
├── backend/
├── ml/
├── frontend/
├── tests/
├── docs/
├── configs/
├── scripts/
├── data/
├── models/
├── .gitignore
└── README.md
```

## Project Status

**Status:** Initial setup and project development.

This project is being developed as an academic prototype for learning and research.

Implementation results and evaluation metrics will be added after actual experiments are completed.

## Limitations

- The initial prototype will focus on one product category.
- Detection performance depends on the quality and variety of training data.
- Anomaly scores are not probabilities.
- Estimated severity is not a safety certification.
- Human review is required for uncertain cases.

**Note:** This is a research and educational prototype, not a certified safety-critical industrial inspection system.

## Future Scope

- Support additional product categories.
- Improve anomaly localization.
- Add video-based inspection.
- Develop batch inspection and downloadable reports.
- Improve model monitoring and evaluation.

## Author

**Manasa Naik**

Computer Engineering Student

GitHub: [mansannaik-dev](https://github.com/mansannaik-dev)
