from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("yolo26s.pt")

    results = model.train(
        data="box-dataset/data.yaml",
        epochs=100,
        imgsz=640,
        batch=16,
        device=0,
        project="runs/train",
        name="yolo26_custom"
    )