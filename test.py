
from ultralytics import YOLO
from multiprocessing import freeze_support


def main():

    # Load trained model
    model = YOLO(
        "runs/detect/cow_n_3000_supertrain/ground_level_baseline/weights/best.pt"
    )

    # Evaluate on the test dataset
    metrics = model.val(
        data="dataset/cow_aerial_dataset_clean/cows.yaml",
        split="test",
        device=0
    )

    # Predict on an image
    results = model(
        "dataset/cow_aerial_dataset_clean/images/test2/auto6_DJI_0010.JPG",
    )

    results[0].show()
    results[0].save("annotated_img_10.JPG")
    print(f'There are {len(results[0].boxes)} cows in this image')
    # "There are 5 cows in this image"

    results = model(
        "dataset/cow_aerial_dataset_clean/images/test2/auto6_DJI_0037.JPG",
    )

    results[0].show()
    results[0].save("annotated_img_37.JPG")
    print(f'There are {len(results[0].boxes)} cows in this image')
    # "There are 14 cows in this image"

if __name__ == "__main__":
    freeze_support()
    main()
