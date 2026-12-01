
import json
import shutil
from pathlib import Path

# ---------------- CONFIGURATION ----------------

ANNOTATION_DIR = Path("data/dtools/cattle-detection-and-counting-in-uav-images-DatasetNinja/Dataset1/ann")
IMAGE_DIR = Path("data/dtools/cattle-detection-and-counting-in-uav-images-DatasetNinja/Dataset1/img")

OUTPUT_DIR = Path("dataset/cow_aerial_dataset")

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Classes to include
VALID_CLASSES = {"cattle", "cow"}

# ------------------------------------------------


def convert_annotation(annotation_file):
    """Convert one JSON annotation file into YOLO format."""

    with open(annotation_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    image_width = data["size"]["width"]
    image_height = data["size"]["height"]

    labels = []

    for obj in data.get("objects", []):

        # Only process cattle annotations
        class_name = obj.get("classTitle", "").lower()

        if class_name not in VALID_CLASSES:
            continue

        # Only support rectangular annotations
        if obj.get("geometryType") != "rectangle":
            continue

        points = obj["points"]["exterior"]

        if len(points) != 2:
            print(f"Invalid bounding box in {annotation_file}")
            continue

        # Extract coordinates
        x1, y1 = points[0]
        x2, y2 = points[1]

        # Ensure correct coordinate ordering
        x_min = min(x1, x2)
        x_max = max(x1, x2)
        y_min = min(y1, y2)
        y_max = max(y1, y2)

        # Clip coordinates to image boundaries
        x_min = max(0, min(x_min, image_width))
        x_max = max(0, min(x_max, image_width))
        y_min = max(0, min(y_min, image_height))
        y_max = max(0, min(y_max, image_height))

        # Skip invalid boxes
        if x_max <= x_min or y_max <= y_min:
            print(f"Invalid box dimensions in {annotation_file}")
            continue

        # Convert to YOLO normalized coordinates
        x_center = ((x_min + x_max) / 2) / image_width
        y_center = ((y_min + y_max) / 2) / image_height

        width = (x_max - x_min) / image_width
        height = (y_max - y_min) / image_height

        # Class ID 0 = cow
        labels.append(
            f"0 {x_center:.6f} {y_center:.6f} "
            f"{width:.6f} {height:.6f}"
        )

    return labels


# Find all annotation files
annotation_files = sorted(ANNOTATION_DIR.glob("*.json"))

print(f"Found {len(annotation_files)} annotation files")

# Build dataset entries
dataset = []

for annotation_file in annotation_files:

    # Remove the final .json extension
    # auto1_DJI_0001.JPG.json -> auto1_DJI_0001.JPG
    image_name = annotation_file.name[:-5]

    image_path = IMAGE_DIR / image_name

    if not image_path.exists():
        print(f"Missing image: {image_path}")
        continue

    labels = convert_annotation(annotation_file)

    dataset.append({
        "image": image_path,
        "name": image_name,
        "labels": labels
    })


# Sort by filename to maintain sequence order
dataset.sort(key=lambda x: x["name"])

# Split into contiguous sections.
# This is preferable to random splitting when images
# come from a sequence of nearby drone photographs.

total = len(dataset)

train_end = int(total * TRAIN_RATIO)
val_end = train_end + int(total * VAL_RATIO)

splits = {
    "train": dataset[:train_end],
    "val": dataset[train_end:val_end],
    "test": dataset[val_end:]
}


# Create output directories and copy files
for split_name, entries in splits.items():

    image_dir = OUTPUT_DIR / "images" / split_name
    label_dir = OUTPUT_DIR / "labels" / split_name

    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    for entry in entries:

        # Copy image
        destination = image_dir / entry["name"]

        shutil.copy2(entry["image"], destination)

        # Create YOLO annotation file
        label_name = Path(entry["name"]).stem + ".txt"
        label_path = label_dir / label_name

        label_path.write_text(
            "\n".join(entry["labels"]),
            encoding="utf-8"
        )


# Generate YOLO YAML configuration
yaml_content = f"""path: {json.dumps(OUTPUT_DIR.resolve().as_posix())}
train: images/train
val: images/val
test: images/test

nc: 1
names:
  0: cow
"""

(OUTPUT_DIR / "cows.yaml").write_text(
    yaml_content,
    encoding="utf-8"
)


# Print summary
print("\nConversion complete!")
print(f"Total images: {total}")

for split_name, entries in splits.items():

    total_cows = sum(len(e["labels"]) for e in entries)

    print(
        f"{split_name}: {len(entries)} images, "
        f"{total_cows} annotated cows"
    )

print(f"\nOutput directory: {OUTPUT_DIR.resolve()}")
