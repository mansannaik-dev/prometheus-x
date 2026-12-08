
from pathlib import Path
from collections import Counter
from PIL import Image


# Project and dataset paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "data" / "bottle"

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


def get_images(folder):
    """Return all image files inside a folder."""

    if not folder.exists():
        return []

    return sorted(
        file for file in folder.iterdir()
        if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
    )


def inspect_dataset():
    print("=" * 55)
    print("PROMETHEUS-X | DATASET INSPECTION")
    print("=" * 55)

    if not DATASET_DIR.exists():
        print(f"ERROR: Dataset not found at: {DATASET_DIR}")
        return

    # 1. Inspect normal training images
    train_folder = DATASET_DIR / "train" / "good"
    train_images = get_images(train_folder)

    print("\n1. TRAINING DATA")
    print(f"Normal training images: {len(train_images)}")

    # 2. Inspect test images and ground-truth masks
    test_folder = DATASET_DIR / "test"
    ground_truth_folder = DATASET_DIR / "ground_truth"

    print("\n2. TEST DATA")

    total_test_images = 0
    total_masks = 0
    all_masks_match = True

    if not test_folder.exists():
        print("ERROR: Test folder not found.")
        return

    for category_folder in sorted(test_folder.iterdir()):

        if not category_folder.is_dir():
            continue

        category = category_folder.name
        images = get_images(category_folder)

        total_test_images += len(images)

        print(f"\n{category}: {len(images)} images")

        if category == "good":
            continue

        mask_folder = ground_truth_folder / category
        masks = get_images(mask_folder)

        total_masks += len(masks)

        image_names = {
            image.stem for image in images
        }

        # Remove the _mask suffix from mask filenames
        mask_names = {
            mask.stem.removesuffix("_mask")
            for mask in masks
        }

        missing_masks = image_names - mask_names
        extra_masks = mask_names - image_names

        print(f"  Ground-truth masks: {len(masks)}")
        print(f"  Missing masks: {len(missing_masks)}")
        print(f"  Extra masks: {len(extra_masks)}")

        if missing_masks or extra_masks:
            all_masks_match = False

    print(f"\nTotal test images: {total_test_images}")
    print(f"Total ground-truth masks: {total_masks}")

    # 3. Inspect a sample training image
    print("\n3. IMAGE DIMENSIONS")

    if train_images:

        sample_image = train_images[0]

        try:
            with Image.open(sample_image) as image:
                image.verify()

            with Image.open(sample_image) as image:
                print(f"Sample image: {sample_image.name}")
                print(f"Image dimensions: {image.size}")
                print(f"Image format: {image.format}")
                print(f"Image mode: {image.mode}")

        except Exception as error:
            print(f"Image reading error: {error}")

    # 4. Final dataset summary
    print("\n4. DATASET SUMMARY")
    print(f"Training images: {len(train_images)}")
    print(f"Test images: {total_test_images}")
    print(f"Ground-truth masks: {total_masks}")

    if all_masks_match:
        print("Mask matching: PASSED")
    else:
        print("Mask matching: NEEDS ATTENTION")

    print("\nDataset inspection completed.")
    print("=" * 55)


if __name__ == "__main__":
    inspect_dataset()
