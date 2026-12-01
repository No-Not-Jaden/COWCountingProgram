from ultralytics import YOLO
import torch

# https://github.com/ultralytics/ultralytics
if __name__ == "__main__":

    assert torch.cuda.is_available(), "CUDA is unavailable!"

    print("Training on:", torch.cuda.get_device_name(0))

    model = YOLO("yolo26n.pt")

    results = model.train(
        data="dataset/cow_aerial_dataset_clean/cows.yaml",

        epochs=150,
        imgsz=3000,
        batch=1,

        device=0,
        workers=1,

        amp=True,
        patience=15,

        project="cow_aerial_super_high_res",
        name="ground_level_baseline",
        exist_ok=False
    )

    # Evaluate on the test dataset
    model = YOLO(
        "runs/detect/cow_aerial_high_res/ground_level_baseline2/weights/best.pt"
    )

    metrics = model.val(
        data="dataset/cow_aerial_dataset_clean/cows.yaml",
        split="test",
        device=0
    )


    # Export the model to ONNX format for deployment
    #path = model.export(format="onnx")  # Returns the path to the exported model
    #print("Exported Model Path: ", path)