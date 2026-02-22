import os
import cv2
import glob
import random
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from pathlib import Path

random.seed(42)
np.random.seed(42)

# ------------------------------------------------------------------
# YOLO polygon utils
# ------------------------------------------------------------------

def load_yolo_labels(txt_path):
    """Load YOLO segmentation labels → list of (class_id, [(x,y),...])"""
    shapes = []
    if not os.path.exists(txt_path):
        return shapes
    with open(txt_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 7:  # need at least 3 points (6 coords + class)
                continue
            class_id = int(parts[0])
            coords   = list(map(float, parts[1:]))
            points   = [(coords[i], coords[i+1]) for i in range(0, len(coords), 2)]
            shapes.append((class_id, points))
    return shapes


def save_yolo_labels(txt_path, shapes):
    """Save list of (class_id, [(x,y),...]) to YOLO txt."""
    with open(txt_path, "w") as f:
        for class_id, points in shapes:
            coords_str = " ".join(f"{x:.6f} {y:.6f}" for x, y in points)
            f.write(f"{class_id} {coords_str}\n")


def clip_polygon(points, margin=0.001):
    """Clip normalized polygon coords to [0,1]."""
    return [(max(margin, min(1 - margin, x)),
             max(margin, min(1 - margin, y))) for x, y in points]


def transform_points_affine(points, M, W, H):
    """Apply affine matrix M to normalized polygon points."""
    transformed = []
    for nx, ny in points:
        px, py = nx * W, ny * H
        pt     = np.array([px, py, 1.0])
        new_pt = M @ pt
        transformed.append((new_pt[0] / W, new_pt[1] / H))
    return clip_polygon(transformed)


def is_valid_polygon(points, min_area=1e-6):
    """Check if polygon has reasonable area after transformation."""
    if len(points) < 3:
        return False
    arr = np.array(points)
    # Shoelace formula for area
    n   = len(arr)
    area = 0.0
    for i in range(n):
        j    = (i + 1) % n
        area += arr[i, 0] * arr[j, 1]
        area -= arr[j, 0] * arr[i, 1]
    return abs(area) / 2 > min_area


# ------------------------------------------------------------------
# Individual augmentation functions
# Each returns (augmented_image_np, augmented_shapes)
# ------------------------------------------------------------------

def aug_horizontal_flip(img, shapes):
    """1. Horizontal flip"""
    aug = cv2.flip(img, 1)
    new_shapes = []
    for class_id, points in shapes:
        new_pts = [(1.0 - x, y) for x, y in points]
        new_shapes.append((class_id, new_pts))
    return aug, new_shapes


def aug_vertical_flip(img, shapes):
    """2. Vertical flip"""
    aug = cv2.flip(img, 0)
    new_shapes = []
    for class_id, points in shapes:
        new_pts = [(x, 1.0 - y) for x, y in points]
        new_shapes.append((class_id, new_pts))
    return aug, new_shapes


def aug_rotate_90(img, shapes):
    """3. Rotate 90° clockwise"""
    aug = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    new_shapes = []
    for class_id, points in shapes:
        new_pts = [(1.0 - y, x) for x, y in points]
        new_shapes.append((class_id, clip_polygon(new_pts)))
    return aug, new_shapes


def aug_rotate_random(img, shapes, angle_range=(-20, 20)):
    """4. Random rotation (-20 to +20 degrees)"""
    H, W  = img.shape[:2]
    angle = random.uniform(*angle_range)
    cx, cy = W / 2, H / 2
    M      = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    aug    = cv2.warpAffine(img, M, (W, H),
                            flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REFLECT_101)
    new_shapes = []
    for class_id, points in shapes:
        new_pts = transform_points_affine(points, M, W, H)
        if is_valid_polygon(new_pts):
            new_shapes.append((class_id, new_pts))
    return aug, new_shapes


def aug_zoom_in(img, shapes, zoom_range=(1.1, 1.4)):
    """5. Zoom in (crop center and resize back)"""
    H, W   = img.shape[:2]
    scale  = random.uniform(*zoom_range)
    new_w  = int(W / scale)
    new_h  = int(H / scale)
    x_off  = random.randint(0, W - new_w)
    y_off  = random.randint(0, H - new_h)

    cropped = img[y_off:y_off + new_h, x_off:x_off + new_w]
    aug     = cv2.resize(cropped, (W, H), interpolation=cv2.INTER_LINEAR)

    new_shapes = []
    for class_id, points in shapes:
        new_pts = []
        for nx, ny in points:
            # Map normalized coords through the crop
            px = nx * W - x_off
            py = ny * H - y_off
            new_pts.append((px / new_w, py / new_h))
        new_pts = clip_polygon(new_pts)
        if is_valid_polygon(new_pts):
            new_shapes.append((class_id, new_pts))
    return aug, new_shapes


def aug_zoom_out(img, shapes, zoom_range=(0.6, 0.85)):
    """6. Zoom out (shrink image, pad with black)"""
    H, W  = img.shape[:2]
    scale = random.uniform(*zoom_range)
    new_w = int(W * scale)
    new_h = int(H * scale)
    x_off = random.randint(0, W - new_w)
    y_off = random.randint(0, H - new_h)

    aug = np.zeros_like(img)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    aug[y_off:y_off + new_h, x_off:x_off + new_w] = resized

    new_shapes = []
    for class_id, points in shapes:
        new_pts = []
        for nx, ny in points:
            px = nx * new_w + x_off
            py = ny * new_h + y_off
            new_pts.append((px / W, py / H))
        new_pts = clip_polygon(new_pts)
        if is_valid_polygon(new_pts):
            new_shapes.append((class_id, new_pts))
    return aug, new_shapes


def aug_translate(img, shapes, shift_range=(-0.15, 0.15)):
    """7. Random translation"""
    H, W = img.shape[:2]
    tx   = random.uniform(*shift_range) * W
    ty   = random.uniform(*shift_range) * H
    M    = np.float32([[1, 0, tx], [0, 1, ty]])
    aug  = cv2.warpAffine(img, M, (W, H),
                          borderMode=cv2.BORDER_REFLECT_101)
    new_shapes = []
    for class_id, points in shapes:
        new_pts = transform_points_affine(points, M, W, H)
        if is_valid_polygon(new_pts):
            new_shapes.append((class_id, new_pts))
    return aug, new_shapes


def aug_shear(img, shapes, shear_range=(-0.1, 0.1)):
    """8. Shear transformation"""
    H, W  = img.shape[:2]
    shear = random.uniform(*shear_range)
    M     = np.float32([[1, shear, 0], [0, 1, 0]])
    aug   = cv2.warpAffine(img, M, (W, H),
                           borderMode=cv2.BORDER_REFLECT_101)
    new_shapes = []
    for class_id, points in shapes:
        new_pts = transform_points_affine(points, M, W, H)
        if is_valid_polygon(new_pts):
            new_shapes.append((class_id, new_pts))
    return aug, new_shapes


def aug_brightness(img, shapes, factor_range=(0.5, 1.8)):
    """9. Random brightness adjustment"""
    pil    = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    factor = random.uniform(*factor_range)
    aug    = ImageEnhance.Brightness(pil).enhance(factor)
    return cv2.cvtColor(np.array(aug), cv2.COLOR_RGB2BGR), shapes


def aug_contrast(img, shapes, factor_range=(0.5, 2.0)):
    """10. Random contrast adjustment"""
    pil    = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    factor = random.uniform(*factor_range)
    aug    = ImageEnhance.Contrast(pil).enhance(factor)
    return cv2.cvtColor(np.array(aug), cv2.COLOR_RGB2BGR), shapes


def aug_saturation(img, shapes, factor_range=(0.3, 2.5)):
    """11. Random saturation adjustment"""
    pil    = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    factor = random.uniform(*factor_range)
    aug    = ImageEnhance.Color(pil).enhance(factor)
    return cv2.cvtColor(np.array(aug), cv2.COLOR_RGB2BGR), shapes


def aug_gaussian_blur(img, shapes, kernel_range=(3, 9)):
    """12. Gaussian blur"""
    k   = random.choice([3, 5, 7, 9])
    aug = cv2.GaussianBlur(img, (k, k), 0)
    return aug, shapes


def aug_gaussian_noise(img, shapes, std_range=(5, 30)):
    """13. Gaussian noise"""
    std   = random.uniform(*std_range)
    noise = np.random.normal(0, std, img.shape).astype(np.float32)
    aug   = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return aug, shapes


def aug_hue_shift(img, shapes, hue_range=(-20, 20)):
    """14. Hue shift in HSV space"""
    hsv        = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    shift      = random.uniform(*hue_range)
    hsv[:,:,0] = (hsv[:,:,0] + shift) % 180
    aug        = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return aug, shapes


def aug_gamma(img, shapes, gamma_range=(0.4, 2.2)):
    """15. Gamma correction"""
    gamma    = random.uniform(*gamma_range)
    inv_gamma = 1.0 / gamma
    table    = np.array([((i / 255.0) ** inv_gamma) * 255
                         for i in range(256)]).astype(np.uint8)
    aug      = cv2.LUT(img, table)
    return aug, shapes


def aug_cutout(img, shapes, n_holes=3, size_range=(0.05, 0.15)):
    """16. Cutout / random erasing (photometric only, labels unchanged)"""
    aug = img.copy()
    H, W = img.shape[:2]
    for _ in range(n_holes):
        size = random.uniform(*size_range)
        w    = int(size * W)
        h    = int(size * H)
        x    = random.randint(0, W - w)
        y    = random.randint(0, H - h)
        aug[y:y+h, x:x+w] = random.randint(0, 255)
    return aug, shapes


def aug_elastic(img, shapes, alpha_range=(20, 60), sigma=6):
    """17. Elastic distortion"""
    H, W = img.shape[:2]
    alpha = random.uniform(*alpha_range)
    dx    = cv2.GaussianBlur(
        np.random.randn(H, W).astype(np.float32), (0, 0), sigma
    ) * alpha
    dy    = cv2.GaussianBlur(
        np.random.randn(H, W).astype(np.float32), (0, 0), sigma
    ) * alpha
    x, y  = np.meshgrid(np.arange(W), np.arange(H))
    map_x = (x + dx).astype(np.float32)
    map_y = (y + dy).astype(np.float32)
    aug   = cv2.remap(img, map_x, map_y,
                      interpolation=cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REFLECT_101)
    # Apply same displacement to polygon points
    new_shapes = []
    for class_id, points in shapes:
        new_pts = []
        for nx, ny in points:
            px = int(np.clip(nx * W, 0, W - 1))
            py = int(np.clip(ny * H, 0, H - 1))
            new_x = (px + dx[py, px]) / W
            new_y = (py + dy[py, px]) / H
            new_pts.append((new_x, new_y))
        new_pts = clip_polygon(new_pts)
        if is_valid_polygon(new_pts):
            new_shapes.append((class_id, new_pts))
    return aug, new_shapes


def aug_sharpen(img, shapes):
    """18. Sharpen filter"""
    kernel = np.array([[-1, -1, -1],
                       [-1,  9, -1],
                       [-1, -1, -1]])
    aug = cv2.filter2D(img, -1, kernel)
    return aug, shapes


def aug_clahe(img, shapes):
    """19. CLAHE histogram equalization (per channel)"""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab   = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[:,:,0] = clahe.apply(lab[:,:,0])
    aug   = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return aug, shapes


def aug_rgb_shift(img, shapes, shift_range=(-30, 30)):
    """20. Independent RGB channel shift"""
    aug = img.copy().astype(np.int32)
    for c in range(3):
        shift = random.randint(*shift_range)
        aug[:,:,c] = np.clip(aug[:,:,c] + shift, 0, 255)
    return aug.astype(np.uint8), shapes


# ------------------------------------------------------------------
# Augmentation registry
# ------------------------------------------------------------------
AUGMENTATIONS = {
    "hflip":          aug_horizontal_flip,
    "vflip":          aug_vertical_flip,
    "rotate90":       aug_rotate_90,
    "rotate_random":  aug_rotate_random,
    "zoom_in":        aug_zoom_in,
    "zoom_out":       aug_zoom_out,
    "translate":      aug_translate,
    "shear":          aug_shear,
    "brightness":     aug_brightness,
    "contrast":       aug_contrast,
    "saturation":     aug_saturation,
    "blur":           aug_gaussian_blur,
    "noise":          aug_gaussian_noise,
    "hue_shift":      aug_hue_shift,
    "gamma":          aug_gamma,
    "cutout":         aug_cutout,
    "elastic":        aug_elastic,
    "sharpen":        aug_sharpen,
    "clahe":          aug_clahe,
    "rgb_shift":      aug_rgb_shift,
}


# ------------------------------------------------------------------
# Main augmentation pipeline
# ------------------------------------------------------------------
def augment_dataset(
    input_dir,
    output_dir=None,
    augmentations=None,
    copies_per_image=4,
    copy_originals=True,
    image_extensions=(".png", ".jpg", ".jpeg")
):
    """
    Applies data augmentation to a YOLO segmentation dataset.

    Args:
        input_dir        : Folder with images + .txt label files
        output_dir       : Output folder (default: input_dir/augmented)
        augmentations    : List of augmentation names to apply.
                           None = use all 20.
        copies_per_image : How many augmented versions per image
        copy_originals   : Also copy original images to output
        image_extensions : Image file types to process
    """
    if output_dir is None:
        output_dir = os.path.join(input_dir, "augmented")
    os.makedirs(output_dir, exist_ok=True)

    if augmentations is None:
        aug_list = list(AUGMENTATIONS.keys())
    else:
        aug_list = augmentations

    print(f"Input dir    : {input_dir}")
    print(f"Output dir   : {output_dir}")
    print(f"Augmentations: {aug_list}")
    print(f"Copies/image : {copies_per_image}\n")

    # Find all images
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(input_dir, f"*{ext}")))
        image_files.extend(glob.glob(os.path.join(input_dir, f"*{ext.upper()}")))
    image_files = sorted(set(image_files))

    print(f"Found {len(image_files)} image(s)\n")

    total_saved = 0

    for img_path in image_files:
        stem     = Path(img_path).stem
        txt_path = os.path.join(input_dir, stem + ".txt")

        # Load image
        img = cv2.imread(img_path)
        if img is None:
            print(f"  [SKIP] Cannot read: {img_path}")
            continue

        # Load labels (empty list if no annotation file)
        shapes = load_yolo_labels(txt_path)

        # Copy original to output
        if copy_originals:
            out_img = os.path.join(output_dir, os.path.basename(img_path))
            out_txt = os.path.join(output_dir, stem + ".txt")
            cv2.imwrite(out_img, img)
            if shapes:
                save_yolo_labels(out_txt, shapes)
            elif os.path.exists(txt_path):
                import shutil
                shutil.copy2(txt_path, out_txt)

        # Apply augmentations
        for i in range(copies_per_image):
            # Pick a random augmentation (or combine two)
            n_augs = random.choices([1, 2], weights=[0.5, 0.5])[0]
            chosen = random.sample(aug_list, min(n_augs, len(aug_list)))

            aug_img    = img.copy()
            aug_shapes = [s for s in shapes]  # shallow copy
            aug_names  = []

            for aug_name in chosen:
                try:
                    aug_fn     = AUGMENTATIONS[aug_name]
                    aug_img, aug_shapes = aug_fn(aug_img, aug_shapes)
                    aug_names.append(aug_name)
                except Exception as e:
                    print(f"  [WARN] {aug_name} failed on {stem}: {e}")
                    continue

            if not aug_names:
                continue

            # Save augmented image + label
            suffix   = "_".join(aug_names)
            out_stem = f"{stem}_aug{i:03d}_{suffix}"
            ext      = Path(img_path).suffix
            out_img  = os.path.join(output_dir, out_stem + ext)
            out_txt  = os.path.join(output_dir, out_stem + ".txt")

            cv2.imwrite(out_img, aug_img)
            if aug_shapes:
                save_yolo_labels(out_txt, aug_shapes)

            total_saved += 1

        print(f"  {stem}  →  {copies_per_image} augmented copies")

    print(f"\nDone.")
    print(f"Total augmented images saved : {total_saved}")
    print(f"Output folder               : {output_dir}")


# ------------------------------------------------------------------
# Usage
# ------------------------------------------------------------------
if __name__ == "__main__":
    augment_dataset(
        input_dir="",
        output_dir="",

        # Pick specific augmentations or set None to use all 20
        augmentations=[
            "hflip",
            "vflip",
            "rotate90",
            "rotate_random",
            "zoom_in",
            "zoom_out",
            "translate",
            "shear",
            "brightness",
            "contrast",
            "saturation",
            "blur",
            "noise",
            "hue_shift",
            "gamma",
            "cutout",
            "elastic",
            "sharpen",
            "clahe",
            "rgb_shift",
        ],

        copies_per_image=6,    # how many augmented versions per original
        copy_originals=True,   # include originals in output folder
    )