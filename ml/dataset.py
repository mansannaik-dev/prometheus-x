
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "data" / "bottle"

IMAGE_SIZE = 224

# Convert images into PyTorch tensors and resize consistently.
IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
])


class BottleTrainDataset(Dataset):
    """Dataset containing only normal training images."""

    def __init__(self):
        self.image_dir = DATASET_DIR / "train" / "good"

        if not self.image_dir.exists():
            raise FileNotFoundError(
                f"Training directory not found: {self.image_dir}"
            )

        self.image_paths = sorted(
            path for path in self.image_dir.iterdir()
            if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
        )

        if not self.image_paths:
            raise ValueError("No training images found.")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image_path = self.image_paths[index]

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image_tensor = IMAGE_TRANSFORM(image)

        return {
            "image": image_tensor,
            "label": 0,
            "image_path": str(image_path),
        }


class BottleTestDataset(Dataset):
    """Dataset containing normal and defective test images."""

    def __init__(self):
        self.test_dir = DATASET_DIR / "test"
        self.samples = []

        if not self.test_dir.exists():
            raise FileNotFoundError(
                f"Test directory not found: {self.test_dir}"
            )

        for category_dir in sorted(self.test_dir.iterdir()):

            if not category_dir.is_dir():
                continue

            category = category_dir.name
            label = 0 if category == "good" else 1

            for image_path in sorted(category_dir.iterdir()):

                if image_path.suffix.lower() not in {
                    ".png", ".jpg", ".jpeg", ".bmp"
                }:
                    continue

                mask_path = None

                if label == 1:
                    mask_path = (
                        DATASET_DIR
                        / "ground_truth"
                        / category
                        / f"{image_path.stem}_mask.png"
                    )

                    if not mask_path.exists():
                        raise FileNotFoundError(
                            f"Ground-truth mask missing: {mask_path}"
                        )

                self.samples.append({
                    "image_path": image_path,
                    "category": category,
                    "label": label,
                    "mask_path": mask_path,
                })

        if not self.samples:
            raise ValueError("No test images found.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]

        with Image.open(sample["image_path"]) as image:
            image = image.convert("RGB")
            image_tensor = IMAGE_TRANSFORM(image)

        mask_tensor = None

        if sample["mask_path"] is not None:
            with Image.open(sample["mask_path"]) as mask:
                mask = mask.convert("L")
                mask = mask.resize(
                    (IMAGE_SIZE, IMAGE_SIZE),
                    Image.Resampling.NEAREST,
                )

                mask_tensor = transforms.ToTensor()(mask)
                mask_tensor = (mask_tensor > 0).float()

        return {
            "image": image_tensor,
            "label": sample["label"],
            "category": sample["category"],
            "image_path": str(sample["image_path"]),
            "mask": mask_tensor,
        }
