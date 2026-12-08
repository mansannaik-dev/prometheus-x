
import sys
from pathlib import Path

from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.dataset import BottleTrainDataset, BottleTestDataset


def main():
    print("=" * 55)
    print("PROMETHEUS-X | PYTORCH DATALOADER TEST")
    print("=" * 55)

    train_dataset = BottleTrainDataset()
    test_dataset = BottleTestDataset()

    # Load training images in batches of 8
    train_loader = DataLoader(
        train_dataset,
        batch_size=8,
        shuffle=True,
        num_workers=0,
    )

    # Load test images in batches of 8
    test_loader = DataLoader(
        test_dataset,
        batch_size=8,
        shuffle=False,
        num_workers=0,
    )

    print("\n1. TRAINING DATALOADER")

    train_batch = next(iter(train_loader))

    print(f"Batch image shape: {train_batch['image'].shape}")
    print(f"Batch labels shape: {train_batch['label'].shape}")
    print(f"Total training batches: {len(train_loader)}")

    print("\n2. TEST DATALOADER")

    test_batch = next(iter(test_loader))

    print(f"Batch image shape: {test_batch['image'].shape}")
    print(f"Batch labels shape: {test_batch['label'].shape}")
    print(f"Total test batches: {len(test_loader)}")

    print("\n3. VALIDATION")

    assert train_batch["image"].shape == (8, 3, 224, 224)
    assert test_batch["image"].shape == (8, 3, 224, 224)

    print("Training batch: PASSED")
    print("Test batch: PASSED")

    print("\nDataLoader test completed successfully.")
    print("=" * 55)


if __name__ == "__main__":
    main()
