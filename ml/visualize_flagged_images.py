from pathlib import Path
from PIL import Image, ImageDraw
import json

ROOT = Path(__file__).resolve().parent.parent

TEST_DIR = ROOT / "data" / "bottle" / "test" / "good"
TRAIN_DIR = ROOT / "data" / "bottle" / "train" / "good"
SPLIT_FILE = ROOT / "configs" / "bottle_calibration_split.json"
OUTPUT_DIR = ROOT / "outputs"

FLAGGED_IMAGES = ["007.png", "015.png", "019.png"]
NORMAL_IMAGES = ["002.png", "064.png", "160.png"]

THUMBNAIL_SIZE = (280, 280)
BACKGROUND = "white"


def main():
    with open(SPLIT_FILE, "r", encoding="utf-8") as file:
        split = json.load(file)

    calibration_images = set(split["calibration_images"])

    for name in NORMAL_IMAGES:
        if name not in calibration_images:
            raise ValueError(
                f"{name} is not in the calibration split."
            )

    selections = [
        ("FLAGGED TEST", TEST_DIR, FLAGGED_IMAGES),
        ("NORMAL CALIBRATION", TRAIN_DIR, NORMAL_IMAGES),
    ]

    columns = 3
    rows = len(selections)
    label_height = 35

    canvas = Image.new(
        "RGB",
        (
            columns * THUMBNAIL_SIZE[0],
            rows * (THUMBNAIL_SIZE[1] + label_height),
        ),
        BACKGROUND,
    )

    draw = ImageDraw.Draw(canvas)

    for row, (group_name, folder, filenames) in enumerate(selections):
        for column, filename in enumerate(filenames):
            image_path = folder / filename

            if not image_path.is_file():
                raise FileNotFoundError(image_path)

            with Image.open(image_path) as source:
                image = source.convert("RGB")
                image.thumbnail(THUMBNAIL_SIZE)

            x = column * THUMBNAIL_SIZE[0]
            y = row * (THUMBNAIL_SIZE[1] + label_height)

            canvas.paste(image, (x, y + label_height))

            draw.text(
                (x + 8, y + 10),
                f"{group_name}: {filename}",
                fill="black",
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "flagged_image_visual_comparison.png"
    canvas.save(output_path)

    print("=" * 65)
    print("PROMETHEUS-X | FLAGGED IMAGE VISUAL COMPARISON")
    print("=" * 65)
    print(f"Flagged images: {', '.join(FLAGGED_IMAGES)}")
    print(f"Normal images:  {', '.join(NORMAL_IMAGES)}")
    print(f"Saved: {output_path}")
    print("Visual comparison created successfully.")


if __name__ == "__main__":
    main()