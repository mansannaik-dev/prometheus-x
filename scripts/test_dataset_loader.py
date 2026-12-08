
import sys
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.dataset import BottleTrainDataset, BottleTestDataset


def main():
    print("=" * 55)
    print("PROMETHEUS-X | DATASET LOADER TEST")
    print("=" * 55)

    train_dataset = BottleTrainDataset()
    test_dataset = BottleTestDataset()

    print("\n1. TRAINING DATASET")
    print(f"Training samples: {len(train_dataset)}")

    train_sample = train_dataset[0]

    print(f"Image tensor shape: {train_sample['image'].shape}")
    print(f"Label: {train_sample['label']}")
    print(f"Image path: {Path(train_sample['image_path']).name}")

    print("\n2. TEST DATASET")
    print(f"Test samples: {len(test_dataset)}")

    category_counts = Counter(
        sample["category"] for sample in test_dataset.samples
    )

    for category, count in sorted(category_counts.items()):
        print(f"{category}: {count}")

    print("\n3. SAMPLE DEFECT IMAGE")

    defect_index = next(
        index for index, sample in enumerate(test_dataset.samples)
        if sample["label"] == 1
    )

    defect_sample = test_dataset[defect_index]

    print(f"Category: {defect_sample['category']}")
    print(f"Image tensor shape: {defect_sample['image'].shape}")
    print(f"Label: {defect_sample['label']}")
    print(f"Mask shape: {defect_sample['mask'].shape}")

    print("\n4. LOADER SUMMARY")
    print("Dataset loader test completed successfully.")
    print("=" * 55)


if __name__ == "__main__":
    main()
