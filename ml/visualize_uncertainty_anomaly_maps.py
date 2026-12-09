
import csv
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image
from torchvision import transforms


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.feature_processing import FeatureProcessor
from ml.anomaly_scorer import NearestNeighborAnomalyScorer


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DEVICE = torch.device("cpu")

IMAGE_SIZE = 224

MEMORY_BANK_PATH = (
    PROJECT_ROOT
    / "models"
    / "bottle_memory_bank_calibrated.pt"
)

EVALUATION_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "uncertainty_policy_evaluation.csv"
)

TEST_DIR = (
    PROJECT_ROOT
    / "data"
    / "bottle"
    / "test"
)

GROUND_TRUTH_DIR = (
    PROJECT_ROOT
    / "data"
    / "bottle"
    / "ground_truth"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "uncertainty_anomaly_maps_contact_sheet.png"
)

GAUSSIAN_KERNEL = (7, 7)
GAUSSIAN_SIGMA = 1.5


# --------------------------------------------------
# IDENTIFY DIFFICULT CASES
# --------------------------------------------------

def load_difficult_cases():

    if not EVALUATION_CSV.is_file():
        raise FileNotFoundError(EVALUATION_CSV)

    difficult_cases = []

    with open(
        EVALUATION_CSV,
        "r",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        reader = csv.DictReader(csv_file)

        required_columns = {
            "image",
            "category",
            "actual_label",
            "image_score",
            "normal_reference_p_value",
            "uncertainty_decision",
        }

        if (
            reader.fieldnames is None
            or not required_columns.issubset(
                set(reader.fieldnames)
            )
        ):
            raise ValueError(
                "Evaluation CSV is missing required columns."
            )

        for row in reader:

            actual_label = int(row["actual_label"])
            decision = row["uncertainty_decision"]

            false_negative = (
                actual_label == 1
                and decision == "NORMAL CANDIDATE"
            )

            manual_review = (
                decision == "MANUAL REVIEW"
            )

            false_positive = (
                actual_label == 0
                and decision == "ANOMALY SUSPECTED"
            )

            if (
                false_negative
                or manual_review
                or false_positive
            ):
                difficult_cases.append(row)

    if len(difficult_cases) != 8:
        raise RuntimeError(
            f"Expected 8 difficult cases, "
            f"but found {len(difficult_cases)}."
        )

    return difficult_cases


# --------------------------------------------------
# LOAD GROUND-TRUTH MASK
# --------------------------------------------------

def load_ground_truth(category, image_name):

    if category == "good":
        return np.zeros(
            (IMAGE_SIZE, IMAGE_SIZE),
            dtype=np.uint8,
        ), "Normal image: empty defect mask"

    stem = Path(image_name).stem

    mask_path = (
        GROUND_TRUTH_DIR
        / category
        / f"{stem}_mask.png"
    )

    if not mask_path.is_file():
        raise FileNotFoundError(
            f"Ground-truth mask not found: {mask_path}"
        )

    with Image.open(mask_path) as opened_mask:

        mask = opened_mask.convert("L")

        mask = mask.resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.NEAREST,
        )

        mask_array = np.asarray(mask)

    binary_mask = (
        mask_array > 0
    ).astype(np.uint8) * 255

    return binary_mask, "Ground-truth defect mask"


# --------------------------------------------------
# EXTRACT ANOMALY MAP
# --------------------------------------------------

@torch.no_grad()
def generate_anomaly_map(
    image_path,
    processor,
    scorer,
    transform,
):

    with Image.open(image_path) as opened_image:

        original_image = opened_image.convert("RGB")

        display_image = original_image.resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        )

        input_tensor = transform(
            original_image
        ).unsqueeze(0).to(DEVICE)

    feature_map = processor(input_tensor)

    _, channels, height, width = feature_map.shape

    patches = (
        feature_map
        .permute(0, 2, 3, 1)
        .reshape(-1, channels)
    )

    patch_scores = scorer.score_patches(patches)

    image_score = float(
        patch_scores.max().item()
    )

    anomaly_map = patch_scores.reshape(
        1, 1, height, width
    )

    anomaly_map = F.interpolate(
        anomaly_map,
        size=(IMAGE_SIZE, IMAGE_SIZE),
        mode="bilinear",
        align_corners=False,
    )

    anomaly_map = (
        anomaly_map
        .squeeze()
        .cpu()
        .numpy()
    )

    smoothed_map = cv2.GaussianBlur(
        anomaly_map,
        GAUSSIAN_KERNEL,
        sigmaX=GAUSSIAN_SIGMA,
    )

    return (
        np.asarray(display_image),
        smoothed_map,
        image_score,
        (height, width),
    )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 70)
    print("PROMETHEUS-X | UNCERTAINTY ANOMALY MAP VISUALIZATION")
    print("=" * 70)

    if not MEMORY_BANK_PATH.is_file():
        raise FileNotFoundError(MEMORY_BANK_PATH)

    difficult_cases = load_difficult_cases()

    print(f"\nDifficult cases: {len(difficult_cases)}")
    print(f"Gaussian kernel: {GAUSSIAN_KERNEL}")
    print(f"Gaussian sigma: {GAUSSIAN_SIGMA}")

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])

    print("\nLoading feature processor...")

    processor = FeatureProcessor().to(DEVICE)
    processor.eval()

    print("\nLoading calibrated memory bank...")

    scorer = NearestNeighborAnomalyScorer(
        str(MEMORY_BANK_PATH)
    )

    visualization_records = []

    # --------------------------------------------------
    # GENERATE ALL ANOMALY MAPS
    # --------------------------------------------------

    print("\nGenerating anomaly maps...\n")

    for index, case in enumerate(
        difficult_cases,
        start=1,
    ):

        image_name = case["image"]
        category = case["category"]

        image_path = (
            TEST_DIR
            / category
            / image_name
        )

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        original_image, anomaly_map, image_score, feature_shape = (
            generate_anomaly_map(
                image_path,
                processor,
                scorer,
                transform,
            )
        )

        ground_truth_mask, mask_label = (
            load_ground_truth(
                category,
                image_name,
            )
        )

        visualization_records.append({
            "image": image_name,
            "category": category,
            "actual_label": int(case["actual_label"]),
            "decision": case["uncertainty_decision"],
            "p_value": float(
                case["normal_reference_p_value"]
            ),
            "image_score": image_score,
            "original": original_image,
            "anomaly_map": anomaly_map,
            "ground_truth": ground_truth_mask,
            "mask_label": mask_label,
            "feature_shape": feature_shape,
        })

        print(
            f"[{index}/{len(difficult_cases)}] "
            f"{category}/{image_name} | "
            f"Score: {image_score:.6f} | "
            f"Decision: {case['uncertainty_decision']}"
        )

    # --------------------------------------------------
    # COMMON HEATMAP SCALE
    # --------------------------------------------------

    global_max = max(
        float(record["anomaly_map"].max())
        for record in visualization_records
    )

    if global_max <= 0:
        raise RuntimeError(
            "Anomaly maps contain no positive scores."
        )

    print(f"\nCommon heatmap maximum: {global_max:.6f}")

    # --------------------------------------------------
    # CREATE CONTACT SHEET
    # --------------------------------------------------

    columns = 4
    rows = len(visualization_records)

    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(16, rows * 3.8),
        squeeze=False,
    )

    panel_titles = [
        "Original image",
        "Smoothed anomaly heatmap",
        "Anomaly overlay",
        "Ground truth",
    ]

    for row_index, record in enumerate(
        visualization_records
    ):

        original = record["original"]
        anomaly_map = record["anomaly_map"]

        # Use the same scale for all eight images.
        heatmap_uint8 = np.clip(
            anomaly_map / global_max * 255.0,
            0,
            255,
        ).astype(np.uint8)

        colored_heatmap = cv2.applyColorMap(
            heatmap_uint8,
            cv2.COLORMAP_JET,
        )

        colored_heatmap = cv2.cvtColor(
            colored_heatmap,
            cv2.COLOR_BGR2RGB,
        )

        overlay = cv2.addWeighted(
            original,
            0.55,
            colored_heatmap,
            0.45,
            0,
        )

        panels = [
            original,
            colored_heatmap,
            overlay,
            record["ground_truth"],
        ]

        title = (
            f"{record['category']}/{record['image']} | "
            f"Actual: "
            f"{'DEFECTIVE' if record['actual_label'] else 'NORMAL'}\n"
            f"Score: {record['image_score']:.6f} | "
            f"Normal-reference p: {record['p_value']:.6f}\n"
            f"Decision: {record['decision']}"
        )

        print(
            f"Preparing panel: "
            f"{record['category']}/{record['image']}"
        )

        for column_index, panel in enumerate(panels):

            axis = axes[row_index, column_index]

            if column_index == 3:
                axis.imshow(
                    panel,
                    cmap="gray",
                    vmin=0,
                    vmax=255,
                )

                axis.set_title(
                    f"{panel_titles[column_index]}\n"
                    f"{record['mask_label']}",
                    fontsize=8,
                )

            else:
                axis.imshow(panel)

                axis.set_title(
                    panel_titles[column_index],
                    fontsize=9,
                )

            axis.axis("off")

        axes[row_index, 0].set_ylabel(
            title,
            fontsize=8,
            rotation=0,
            labelpad=105,
            va="center",
        )

    figure.suptitle(
        "PROMETHEUS-X — Uncertainty Cases and Anomaly Maps",
        fontsize=16,
        fontweight="bold",
    )

    figure.text(
        0.5,
        0.003,
        (
            "Heatmaps use one shared intensity scale across these "
            "eight cases. Colors represent anomaly scores, "
            "not defect probabilities."
        ),
        ha="center",
        fontsize=9,
    )

    figure.tight_layout(
        rect=[0.08, 0.015, 1, 0.985]
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure.savefig(
        OUTPUT_PATH,
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(figure)

    print("\n" + "=" * 70)
    print("ANOMALY MAP VISUALIZATION COMPLETED")
    print("=" * 70)

    print(f"Cases visualized: {len(visualization_records)}")
    print(f"Feature map: 112 x 112")
    print(f"Display map: {IMAGE_SIZE} x {IMAGE_SIZE}")
    print(f"Output: {OUTPUT_PATH}")

    print("\nImportant:")
    print(
        "Heatmap intensity is not a probability of defect."
    )

    print("=" * 70)


if __name__ == "__main__":
    main()
