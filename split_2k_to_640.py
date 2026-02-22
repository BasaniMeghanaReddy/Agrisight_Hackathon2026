import os
import glob
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

Image.MAX_IMAGE_PIXELS = None

# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------
WEED_ID  = 0
CORN_ID  = 1
TILE_W   = 640
TILE_H   = 640
SRC_W    = 2048
SRC_H    = 2048

# 4 tiles covering 2048x2048: offset = 2048 - 640 = 1408
TILE_OFFSETS = [
    (0,    0),      # top-left
    (1408, 0),      # top-right
    (0,    1408),   # bottom-left
    (1408, 1408),   # bottom-right
]

COLORS = {
    WEED_ID: (255, 60,  60),   # red
    CORN_ID: (60,  200, 60),   # green
}
CLASS_NAMES = {WEED_ID: "weed", CORN_ID: "corn"}


# ------------------------------------------------------------------
# YOLO bbox helpers
# YOLO format: class_id  cx  cy  w  h   (all normalized 0-1)
# ------------------------------------------------------------------

def load_labels(txt_path):
    """Load YOLO bbox labels → list of (class_id, cx, cy, w, h)"""
    boxes = []
    if not os.path.exists(txt_path):
        return boxes
    with open(txt_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            class_id = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:])
            boxes.append((class_id, cx, cy, bw, bh))
    return boxes


def save_labels(txt_path, boxes):
    with open(txt_path, "w") as f:
        for class_id, cx, cy, bw, bh in boxes:
            f.write(f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")


def remap_bbox_to_tile(cx, cy, bw, bh,
                        tile_x, tile_y,
                        src_w, src_h,
                        tile_w, tile_h,
                        min_visible=0.1):
    """
    Remap a YOLO bbox from full-image normalized space to tile-normalized space.

    Args:
        cx, cy      : bbox center normalized to full image
        bw, bh      : bbox width/height normalized to full image
        tile_x/y    : tile top-left corner in full image pixels
        src_w/h     : full image size in pixels
        tile_w/h    : tile size in pixels
        min_visible : minimum fraction of bbox that must be inside tile to keep it

    Returns (cx_t, cy_t, bw_t, bh_t) in tile-normalized coords, or None
    """
    # Convert normalized → full image pixels
    cx_px = cx * src_w
    cy_px = cy * src_h
    bw_px = bw * src_w
    bh_px = bh * src_h

    # Bbox edges in full image pixel space
    x1 = cx_px - bw_px / 2
    y1 = cy_px - bh_px / 2
    x2 = cx_px + bw_px / 2
    y2 = cy_px + bh_px / 2

    # Tile edges in full image pixel space
    tx1 = tile_x
    ty1 = tile_y
    tx2 = tile_x + tile_w
    ty2 = tile_y + tile_h

    # Check overlap
    if x2 <= tx1 or x1 >= tx2 or y2 <= ty1 or y1 >= ty2:
        return None  # no overlap at all

    # Clip bbox to tile bounds (pixel space)
    cx1 = max(x1, tx1)
    cy1 = max(y1, ty1)
    cx2 = min(x2, tx2)
    cy2 = min(y2, ty2)

    # Check how much of the bbox is visible in this tile
    original_area = bw_px * bh_px
    clipped_area  = (cx2 - cx1) * (cy2 - cy1)
    if original_area > 0 and clipped_area / original_area < min_visible:
        return None  # too small a fraction visible — skip

    # Convert clipped bbox to tile-local pixel coords
    clipped_cx_px = (cx1 + cx2) / 2 - tile_x
    clipped_cy_px = (cy1 + cy2) / 2 - tile_y
    clipped_bw_px = cx2 - cx1
    clipped_bh_px = cy2 - cy1

    # Normalize to tile size
    new_cx = clipped_cx_px / tile_w
    new_cy = clipped_cy_px / tile_h
    new_bw = clipped_bw_px / tile_w
    new_bh = clipped_bh_px / tile_h

    # Clamp to [0,1]
    new_cx = max(0.0, min(1.0, new_cx))
    new_cy = max(0.0, min(1.0, new_cy))
    new_bw = max(0.0, min(1.0, new_bw))
    new_bh = max(0.0, min(1.0, new_bh))

    if new_bw < 1e-4 or new_bh < 1e-4:
        return None

    return new_cx, new_cy, new_bw, new_bh


# ------------------------------------------------------------------
# Visualization
# ------------------------------------------------------------------

def _load_font(size):
    for path in [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    return ImageFont.load_default()


def draw_bboxes(img, boxes, class_filter=None,
                line_width=2, font_size=14, alpha=50):
    """Draw YOLO bboxes on image with colored fill + outline + label."""
    img      = img.convert("RGBA")
    W, H     = img.size
    overlay  = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw_ov  = ImageDraw.Draw(overlay)
    draw_img = ImageDraw.Draw(img)
    font     = _load_font(font_size)

    for class_id, cx, cy, bw, bh in boxes:
        if class_filter is not None and class_id != class_filter:
            continue

        color = COLORS.get(class_id, (255, 255, 255))

        # Denormalize to pixel coords
        x1 = int((cx - bw / 2) * W)
        y1 = int((cy - bh / 2) * H)
        x2 = int((cx + bw / 2) * W)
        y2 = int((cy + bh / 2) * H)

        # Clamp
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W, x2), min(H, y2)

        # Semi-transparent fill
        draw_ov.rectangle([x1, y1, x2, y2], fill=color + (alpha,))

        # Solid outline
        draw_img.rectangle([x1, y1, x2, y2], outline=color, width=line_width)

        # Label
        label = CLASS_NAMES.get(class_id, str(class_id))
        bbox  = draw_img.textbbox((0, 0), label, font=font)
        tw    = bbox[2] - bbox[0]
        th    = bbox[3] - bbox[1]
        tx    = x1
        ty    = max(0, y1 - th - 6)

        draw_img.rectangle([tx, ty, tx + tw + 6, ty + th + 4], fill=(0, 0, 0, 200))
        draw_img.text((tx + 3, ty + 2), label, fill=color, font=font)

    return Image.alpha_composite(img, overlay).convert("RGB")


# ------------------------------------------------------------------
# Main pipeline
# ------------------------------------------------------------------

def process_dataset(
    input_dir,
    output_base="output_640",
    visualize=True,
    display_scale=1.0,
    min_visible=0.1        # keep bbox if at least 10% is inside tile
):
    """
    Cuts 2048x2048 YOLO bbox dataset into 4x 640x640 tiles.
    Separates corn (class 1) and weed (class 0) into separate folders.
    """
    dirs = {}
    for cls in ["corn", "weed"]:
        dirs[cls] = {
            "images": os.path.join(output_base, cls, "images"),
            "labels": os.path.join(output_base, cls, "labels"),
            "viz"   : os.path.join(output_base, cls, "viz"),
        }
        for d in dirs[cls].values():
            os.makedirs(d, exist_ok=True)

    image_files = sorted(
        glob.glob(os.path.join(input_dir, "*.png")) +
        glob.glob(os.path.join(input_dir, "*.jpg")) +
        glob.glob(os.path.join(input_dir, "*.jpeg"))
    )
    print(f"Found {len(image_files)} image(s) in '{input_dir}'\n")

    total_tiles = total_corn = total_weed = 0

    for img_path in image_files:
        stem     = Path(img_path).stem
        txt_path = os.path.join(input_dir, stem + ".txt")

        if not os.path.exists(txt_path):
            print(f"  [SKIP] No label: {stem}.txt")
            continue

        boxes = load_labels(txt_path)
        img   = Image.open(img_path).convert("RGB")
        W, H  = img.size

        corn_orig = sum(1 for c, *_ in boxes if c == CORN_ID)
        weed_orig = sum(1 for c, *_ in boxes if c == WEED_ID)
        print(f"[{stem}]  {W}x{H}  "
              f"total={len(boxes)}  corn={corn_orig}  weed={weed_orig}")

        if len(boxes) == 0:
            print(f"  Warning: empty label file\n")
            continue

        for tile_idx, (tx, ty) in enumerate(TILE_OFFSETS):
            tile_name = f"{stem}_tile{tile_idx}"
            tile_img  = img.crop((tx, ty, tx + TILE_W, ty + TILE_H))

            corn_boxes = []
            weed_boxes = []

            for class_id, cx, cy, bw, bh in boxes:
                result = remap_bbox_to_tile(
                    cx, cy, bw, bh,
                    tx, ty, W, H, TILE_W, TILE_H,
                    min_visible=min_visible
                )
                if result is None:
                    continue
                new_cx, new_cy, new_bw, new_bh = result
                if class_id == CORN_ID:
                    corn_boxes.append((class_id, new_cx, new_cy, new_bw, new_bh))
                elif class_id == WEED_ID:
                    weed_boxes.append((class_id, new_cx, new_cy, new_bw, new_bh))

            print(f"  tile{tile_idx} ({tx:4d},{ty:4d})  "
                  f"corn={len(corn_boxes):3d}  weed={len(weed_boxes):3d}")

            # ---- Save CORN ----
            tile_img.save(
                os.path.join(dirs["corn"]["images"], tile_name + ".png"),
                compress_level=1
            )
            save_labels(
                os.path.join(dirs["corn"]["labels"], tile_name + ".txt"),
                corn_boxes
            )
            if visualize:
                viz = draw_bboxes(tile_img, corn_boxes, class_filter=CORN_ID)
                if display_scale != 1.0:
                    viz = viz.resize(
                        (int(TILE_W * display_scale),
                         int(TILE_H * display_scale)), Image.LANCZOS
                    )
                viz.save(
                    os.path.join(dirs["corn"]["viz"], tile_name + "_viz.png"),
                    compress_level=1
                )

            # ---- Save WEED ----
            tile_img.save(
                os.path.join(dirs["weed"]["images"], tile_name + ".png"),
                compress_level=1
            )
            save_labels(
                os.path.join(dirs["weed"]["labels"], tile_name + ".txt"),
                weed_boxes
            )
            if visualize:
                viz = draw_bboxes(tile_img, weed_boxes, class_filter=WEED_ID)
                if display_scale != 1.0:
                    viz = viz.resize(
                        (int(TILE_W * display_scale),
                         int(TILE_H * display_scale)), Image.LANCZOS
                    )
                viz.save(
                    os.path.join(dirs["weed"]["viz"], tile_name + "_viz.png"),
                    compress_level=1
                )

            total_tiles += 1
            total_corn  += len(corn_boxes)
            total_weed  += len(weed_boxes)

        print()

    print("=" * 55)
    print(f"Total tiles      : {total_tiles}")
    print(f"Corn annotations : {total_corn}")
    print(f"Weed annotations : {total_weed}")
    print(f"Output           : {output_base}/")
    print("=" * 55)


# ------------------------------------------------------------------
# Usage
# ------------------------------------------------------------------
if __name__ == "__main__":
    process_dataset(
        input_dir="",   # folder with 2048x2048 .png + .txt
        output_base="output_640",
        visualize=True,
        display_scale=1.0,
        min_visible=0.1   # keep bbox if ≥10% visible in tile, set 0.0 to keep all
    )