
from pathlib import Path
from collections import defaultdict
import hashlib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "data" / "bottle"

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


def calculate_hash(file_path):
    """Calculate SHA-256 hash of a file."""

    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def check_duplicates():
    print("=" * 55)
    print("PROMETHEUS-X | DUPLICATE IMAGE CHECK")
    print("=" * 55)

    image_hashes = defaultdict(list)

    folders = [
        DATASET_DIR / "train" / "good",
        DATASET_DIR / "test" / "good",
        DATASET_DIR / "test" / "broken_large",
        DATASET_DIR / "test" / "broken_small",
        DATASET_DIR / "test" / "contamination",
    ]

    total_images = 0

    for folder in folders:

        if not folder.exists():
            print(f"WARNING: Folder not found: {folder}")
            continue

        for image_path in folder.iterdir():

            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            file_hash = calculate_hash(image_path)
            image_hashes[file_hash].append(image_path)

            total_images += 1

    duplicates = {
        file_hash: paths
        for file_hash, paths in image_hashes.items()
        if len(paths) > 1
    }

    print(f"\nImages checked: {total_images}")
    print(f"Unique image contents: {len(image_hashes)}")
    print(f"Duplicate groups: {len(duplicates)}")

    if duplicates:
        print("\nDuplicate files found:")

        for paths in duplicates.values():
            print("\nMatching files:")

            for path in paths:
                print(f"  {path.relative_to(PROJECT_ROOT)}")

    else:
        print("\nNo exact duplicate images found.")

    print("\nDuplicate check completed.")
    print("=" * 55)


if __name__ == "__main__":
    check_duplicates()
