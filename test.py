
from ultralytics import YOLO
from multiprocessing import freeze_support


def main():

    # Load trained model
    model = YOLO(
        "runs/detect/cow_aerial_super_high_res/ground_level_baseline-2/weights/best.pt"
    )

    # Evaluate on the test dataset
    metrics = model.val(
        data="dataset/cow_aerial_dataset_clean/cows.yaml",
        split="test",
        device=0
    )

    # Predict on an image
    results = model(
        "dataset/cow_aerial_dataset_clean/images/test/auto7_DJI_0083.JPG"
    )

    results[0].show()


if __name__ == "__main__":
    freeze_support()
    main()
