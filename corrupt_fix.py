
from pathlib import Path
from PIL import Image, ImageFile
import shutil
import yaml

# Allow Pillow to recover partially truncated JPEGs
ImageFile.LOAD_TRUNCATED_IMAGES = True

# Configuration
SOURCE_DIR = Path("dataset/cow_aerial_dataset")
OUTPUT_DIR = Path("dataset/cow_aerial_dataset_clean")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

repaired = 0
failed = []

# Process each dataset split
for split in ["train", "val", "test"]:

    source_images = SOURCE_DIR / "images" / split
    output_images = OUTPUT_DIR / "images" / split

    output_images.mkdir(parents=True, exist_ok=True)

    for image_path in source_images.iterdir():

        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        output_path = output_images / image_path.name

        try:
            with Image.open(image_path) as img:
                img.load()
                img = img.convert("RGB")

                # Re-encode as a fresh JPEG
                img.save(
                    output_path,
                    format="JPEG",
                    quality=95,
                    optimize=True
                )

            repaired += 1

        except Exception as e:
            print(f"Failed: {image_path} - {e}")
            failed.append(image_path)

    # Copy corresponding YOLO annotations
    source_labels = SOURCE_DIR / "labels" / split
    output_labels = OUTPUT_DIR / "labels" / split

    if source_labels.exists():
        shutil.copytree(
            source_labels,
            output_labels,
            dirs_exist_ok=True
        )

# Create new YAML configuration
yaml_content = f"""path: {OUTPUT_DIR.resolve().as_posix()}
train: images/train
val: images/val
test: images/test

nc: 1
names:
  0: cow
"""

(OUTPUT_DIR / "cows.yaml").write_text(yaml_content)

print("\nImage processing complete!")
print(f"Successfully processed: {repaired}")
print(f"Failed: {len(failed)}")

if failed:
    print("\nImages requiring manual inspection:")
    for path in failed:
        print(path)
