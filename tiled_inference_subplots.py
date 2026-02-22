import os
import csv
import glob
import numpy as np
from pathlib import Path
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

from ultralytics import YOLO


# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------
MODEL_PATH   = "training_corn4/weights/best.pt"          # path to your trained YOLO model
IMAGE_DIR    = "corn_subplots_png"           # folder with large images
OUTPUT_CSV   = "corn_counts.csv"
OUTPUT_VIZ   = "inference_viz"    # folder to save annotated images (set None to skip)

TILE_SIZE    = 640                # tile size matching your training imgsz
OVERLAP      = 100                # pixel overlap between tiles to catch edge objects
CONF_THRESH  = 0.25               # confidence threshold
IOU_THRESH   = 0.45               # NMS IoU threshold for deduplication
DEVICE       = "cuda"             # "cuda", "mps", or "cpu"


# ------------------------------------------------------------------
# NMS (Non-Maximum Suppression)
# Applied after merging all tile detections back to image space
# to eliminate duplicate detections at tile boundaries
# ------------------------------------------------------------------

def box_iou(box, boxes):
    """Compute IoU between one box and an array of boxes. Format: [x1,y1,x2,y2]"""
    ix1 = np.maximum(box[0], boxes[:, 0])
    iy1 = np.maximum(box[1], boxes[:, 1])
    ix2 = np.minimum(box[2], boxes[:, 2])
    iy2 = np.minimum(box[3], boxes[:, 3])

    inter = np.maximum(0, ix2 - ix1) * np.maximum(0, iy2 - iy1)
    area_box   = (box[2]  - box[0])  * (box[3]  - box[1])
    area_boxes = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    union = area_box + area_boxes - inter

    return np.where(union > 0, inter / union, 0.0)


def nms(detections, iou_threshold=0.45):
    """
    Non-Maximum Suppression on merged detections.

    Args:
        detections: list of [x1, y1, x2, y2, conf, class_id]

    Returns:
        filtered list after NMS
    """
    if not detections:
        return []

    dets  = np.array(detections, dtype=np.float32)
    boxes = dets[:, :4]
    confs = dets[:, 4]

    # Sort by confidence descending
    order = np.argsort(-confs)
    kept  = []

    while len(order) > 0:
        idx = order[0]
        kept.append(dets[idx])
        if len(order) == 1:
            break

        rest   = order[1:]
        ious   = box_iou(boxes[idx], boxes[rest])
        order  = rest[ious <= iou_threshold]

    return kept


# ------------------------------------------------------------------
# Tiled inference
# ------------------------------------------------------------------

def run_tiled_inference(model, image_path, tile_size=640, overlap=100,
                         conf=0.25, iou=0.45, device="cuda"):
    """
    Runs YOLO inference on overlapping tiles of a large image,
    merges detections back to full-image coordinates, then applies NMS.

    Returns:
        detections after NMS: list of [x1, y1, x2, y2, conf, class_id]
        image size: (W, H)
    """
    img    = Image.open(image_path).convert("RGB")
    W, H   = img.size
    stride = tile_size - overlap

    all_detections = []

    # Generate tile grid
    x_starts = list(range(0, W, stride))
    y_starts = list(range(0, H, stride))

    # Ensure last tile reaches the right/bottom edge
    if x_starts[-1] + tile_size < W:
        x_starts.append(W - tile_size)
    if y_starts[-1] + tile_size < H:
        y_starts.append(H - tile_size)

    total_tiles = len(x_starts) * len(y_starts)
    print(f"  Image: {W}x{H}  Tiles: {len(x_starts)}x{len(y_starts)} = {total_tiles}")

    for y0 in y_starts:
        for x0 in x_starts:
            x1_tile = min(x0 + tile_size, W)
            y1_tile = min(y0 + tile_size, H)
            x0_tile = max(0, x1_tile - tile_size)
            y0_tile = max(0, y1_tile - tile_size)

            # Crop tile
            tile = img.crop((x0_tile, y0_tile, x1_tile, y1_tile))

            # Run inference
            results = model.predict(
                tile,
                conf=conf,
                iou=iou,
                device=device,
                verbose=False
            )

            # Parse detections and remap to full image coords
            for result in results:
                if result.boxes is None:
                    continue
                for box in result.boxes:
                    bx1, by1, bx2, by2 = box.xyxy[0].tolist()
                    bconf  = float(box.conf[0])
                    bcls   = int(box.cls[0])

                    # Remap tile coords → full image coords
                    fx1 = bx1 + x0_tile
                    fy1 = by1 + y0_tile
                    fx2 = bx2 + x0_tile
                    fy2 = by2 + y0_tile

                    all_detections.append([fx1, fy1, fx2, fy2, bconf, bcls])

    print(f"  Raw detections (before NMS): {len(all_detections)}")

    # Apply global NMS to remove duplicates from tile overlaps
    final = nms(all_detections, iou_threshold=iou)
    print(f"  Final detections (after NMS): {len(final)}")

    return final, (W, H)


# ------------------------------------------------------------------
# Visualization
# ------------------------------------------------------------------

def save_visualization(image_path, detections, output_path,
                        class_names=None, display_scale=0.3):
    """Draw bounding boxes on the full image and save."""
    from PIL import ImageDraw, ImageFont

    img  = Image.open(image_path).convert("RGB")
    W, H = img.size
    draw = ImageDraw.Draw(img)

    colors = [(60, 200, 60), (255, 60, 60), (60, 60, 255),
              (255, 180, 0), (180, 60, 255)]

    for det in detections:
        x1, y1, x2, y2, conf, cls = det[:6]
        cls   = int(cls)
        color = colors[cls % len(colors)]

        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

        label = f"{class_names[cls] if class_names else cls} {conf:.2f}"
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
        except Exception:
            font = ImageFont.load_default()

        bbox = draw.textbbox((0, 0), label, font=font)
        tw   = bbox[2] - bbox[0]
        th   = bbox[3] - bbox[1]
        draw.rectangle([x1, y1 - th - 4, x1 + tw + 6, y1], fill=color)
        draw.text((x1 + 3, y1 - th - 2), label, fill=(0, 0, 0), font=font)

    # Downscale for easier viewing
    if display_scale != 1.0:
        new_w = max(1, int(W * display_scale))
        new_h = max(1, int(H * display_scale))
        img   = img.resize((new_w, new_h), Image.LANCZOS)

    img.save(output_path)


# ------------------------------------------------------------------
# Main pipeline
# ------------------------------------------------------------------

def run_inference_pipeline(
    model_path=MODEL_PATH,
    image_dir=IMAGE_DIR,
    output_csv=OUTPUT_CSV,
    output_viz=OUTPUT_VIZ,
    tile_size=TILE_SIZE,
    overlap=OVERLAP,
    conf=CONF_THRESH,
    iou=IOU_THRESH,
    device=DEVICE,
    class_names=None,
    display_scale=0.3
):
    """
    Runs tiled YOLO inference on all images in a folder.
    Saves results to CSV with Sub_Plot and Corn_count columns.
    """
    # Load model
    print(f"Loading model: {model_path}")
    model = YOLO(model_path)

    if output_viz:
        os.makedirs(output_viz, exist_ok=True)

    # Find images
    image_files = sorted(
        glob.glob(os.path.join(image_dir, "*.png")) +
        glob.glob(os.path.join(image_dir, "*.jpg")) +
        glob.glob(os.path.join(image_dir, "*.jpeg")) +
        glob.glob(os.path.join(image_dir, "*.tif")) +
        glob.glob(os.path.join(image_dir, "*.tiff"))
    )

    if not image_files:
        print(f"No images found in '{image_dir}'")
        return

    print(f"Found {len(image_files)} image(s)\n")

    csv_rows = []

    for img_path in image_files:
        img_name = os.path.basename(img_path)
        print(f"[{img_name}]")

        try:
            detections, (W, H) = run_tiled_inference(
                model, img_path,
                tile_size=tile_size,
                overlap=overlap,
                conf=conf,
                iou=iou,
                device=device
            )
        except Exception as e:
            print(f"  ERROR: {e}")
            csv_rows.append({"Sub_Plot": img_name, "Corn_count": "ERROR"})
            continue

        corn_count = len(detections)
        csv_rows.append({"Sub_Plot": img_name, "Corn_count": corn_count})
        print(f"  Corn count: {corn_count}\n")

        # Save visualization
        if output_viz:
            stem     = Path(img_path).stem
            viz_path = os.path.join(output_viz, stem + "_viz.jpg")
            save_visualization(img_path, detections, viz_path,
                               class_names=class_names,
                               display_scale=display_scale)

    # Save CSV
    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["Sub_Plot", "Corn_count"])
        writer.writeheader()
        writer.writerows(csv_rows)

    print("=" * 50)
    print(f"CSV saved : {output_csv}")
    print(f"Results:")
    for row in csv_rows:
        print(f"  {row['Sub_Plot']:40s}  {row['Corn_count']}")
    print("=" * 50)


# ------------------------------------------------------------------
# Usage
# ------------------------------------------------------------------
if __name__ == "__main__":
    run_inference_pipeline(
        model_path="best.pt",           # your trained model
        image_dir="images",             # folder with large images
        output_csv="corn_counts.csv",
        output_viz="inference_viz",     # set None to skip visualization
        tile_size=640,                  # match your training imgsz
        overlap=100,                    # overlap between tiles in pixels
        conf=0.25,                      # confidence threshold
        iou=0.45,                       # NMS IoU threshold
        device="cuda",                  # "cuda", "mps", or "cpu"
        class_names=["corn"],           # your class names
        display_scale=0.3               # scale down viz images (0.3 = 30%)
    )