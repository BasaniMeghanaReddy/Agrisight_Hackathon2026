from ultralytics import YOLO

# Load a model
model = YOLO("yolo11s-seg.pt")  # load a pretrained model (recommended for training)

# Train the model
results = model.train(data="data.yaml", epochs=100, imgsz=640, device="mps",
    project="Task_1",
    name="training_plot_seg_v2", resume=False)
