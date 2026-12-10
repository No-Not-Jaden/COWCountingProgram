
import xml.etree.ElementTree as ET
from pathlib import Path
import random
import shutil

# ---------------- CONFIGURATION ----------------

XML_FILE = Path("data/kagglehub/annotations.xml")
IMAGE_ROOT = Path("data/kagglehub")

OUTPUT_DIR = Path("dataset/cow_dataset_vis")

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

RANDOM_SEED = 42

# Class IDs
VISIBLE_COW = 0
NOT_VISIBLE_COW = 1

# ------------------------------------------------

random.seed(RANDOM_SEED)

# Parse XML
tree = ET.parse(XML_FILE)
root = tree.getroot()

# Collect images and annotations
images = []

for image in root.findall("image"):

    image_name = image.get("name")
    width = float(image.get("width"))
    height = float(image.get("height"))

    boxes = []
    visible_count = 0
    not_visible_count = 0

    for box in image.findall("box"):

        if box.get("label") != "cow":
            continue

        # Check visibility attribute
        visible_attr = box.find("attribute[@name='is_visible']")

        # Default to visible if attribute is missing
        is_visible = (
            visible_attr is None
            or visible_attr.text.strip().lower() == "true"
        )

        # Assign class ID
        if is_visible:
            class_id = VISIBLE_COW
            visible_count += 1
        else:
            class_id = NOT_VISIBLE_COW
            not_visible_count += 1

        # Read bounding box
        xtl = float(box.get("xtl"))
        ytl = float(box.get("ytl"))
        xbr = float(box.get("xbr"))
        ybr = float(box.get("ybr"))

        # Normalize coordinates
        x_center = ((xtl + xbr) / 2) / width
        y_center = ((ytl + ybr) / 2) / height

        box_width = (xbr - xtl) / width
        box_height = (ybr - ytl) / height

        boxes.append(
            f"{class_id} {x_center:.6f} {y_center:.6f} "
            f"{box_width:.6f} {box_height:.6f}"
        )

    images.append({
        "name": image_name,
        "boxes": boxes,
        "visible": visible_count,
        "not_visible": not_visible_count
    })


# Shuffle and split dataset
random.shuffle(images)

total = len(images)
train_end = int(total * TRAIN_RATIO)
val_end = train_end + int(total * VAL_RATIO)

splits = {
    "train": images[:train_end],
    "val": images[train_end:val_end],
    "test": images[val_end:]
}


# Create directories and copy files
for split_name, split_images in splits.items():

    image_dir = OUTPUT_DIR / "images" / split_name
    label_dir = OUTPUT_DIR / "labels" / split_name

    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    for item in split_images:

        source = IMAGE_ROOT / item["name"]

        if not source.exists():
            print(f"Missing image: {source}")
            continue

        # Copy image
        destination = image_dir / Path(item["name"]).name
        shutil.copy2(source, destination)

        # Write YOLO annotations
        label_file = label_dir / (destination.stem + ".txt")

        label_file.write_text(
            "\n".join(item["boxes"]),
            encoding="utf-8"
        )


# Generate YAML configuration
yaml_content = f"""path: {OUTPUT_DIR.resolve().as_posix()}
train: images/train
val: images/val
test: images/test

nc: 2
names:
  0: visible_cow
  1: not_visible_cow
"""

(OUTPUT_DIR / "cows.yaml").write_text(
    yaml_content,
    encoding="utf-8"
)


# Print summary
print("\nConversion complete!")
print(f"Total images: {total}")

for split_name, split_images in splits.items():

    visible = sum(i["visible"] for i in split_images)
    not_visible = sum(i["not_visible"] for i in split_images)

    print(f"\n{split_name}:")
    print(f"  Images: {len(split_images)}")
    print(f"  Visible cows: {visible}")
    print(f"  Not visible cows: {not_visible}")
    print(f"  Total cows: {visible + not_visible}")

print(f"\nOutput directory: {OUTPUT_DIR.resolve()}")
