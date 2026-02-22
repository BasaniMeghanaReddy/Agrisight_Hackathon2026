"""
task4_complete.py
==================
TASK 4: BIOMASS ESTIMATION — Full Pipeline

Step 1: Detect subplot boundaries from 0731_RGB.tif directly
         (same approach as subplot_detector_v2.py but on the July 31 image)
Step 2: Filter to wheat-only subplots using crop map
Step 3: Segment wheat plants within those subplots using SAM2 + NDVI
Step 4: Output TeamName_Wheat.json

This avoids any cross-date coordinate transfer issues.
"""

import json, os, sys
import numpy as np
import rasterio
import rasterio.features
from rasterio.warp import reproject, Resampling
import geopandas as gpd
from shapely.geometry import Polygon
from shapely.ops import unary_union
from scipy.ndimage import uniform_filter1d
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# =============================================================
# FILE PATHS
# =============================================================
RGB_PATH  = "../Ortho_3Dates/0731_RGB.tif"
NIR_PATH  = "../Ortho_3Dates/0731_NIR.tif"
RED_PATH  = "../Ortho_3Dates/0731_Red.tif"
SHP_PATH  = "../Shape_AoI/F12B1_HackAOI.shp"
OUTPUT_JSON = "TeamName_Wheat.json"

# =============================================================
# FIELD LAYOUT  (from field map — same for all dates)
# =============================================================
NUM_COLS          = 4
NUM_ROWS          = 5
SUBPLOTS_PER_PLOT = 3

CROP_MAP = {
    (1,1):'Corn',  (2,1):'Wheat', (3,1):'BuckW', (4,1):'SoyB',
    (1,2):'Wheat', (2,2):'Corn',  (3,2):'SoyB',  (4,2):'BuckW',
    (1,3):'DryB',  (2,3):'BuckW', (3,3):'Corn',  (4,3):'Wheat',
    (1,4):'SoyB',  (2,4):'DryB',  (3,4):'DryB',  (4,4):'DryB',
    (1,5):'BuckW', (2,5):'SoyB',  (3,5):'Wheat', (4,5):'Corn',
}
WHEAT_SUBPLOT_IDS = {
    c*1000 + r*10 + k
    for (c,r), crop in CROP_MAP.items()
    if crop == 'Wheat'
    for k in [1,2,3]
}
print(f"Wheat subplot IDs: {sorted(WHEAT_SUBPLOT_IDS)}")

# =============================================================
# SUBPLOT DETECTION PARAMS  (tuned for v2)
# =============================================================
plots_rows        = 4    # NUM_COLS = 4 strips across field
plots_cols        = 5    # NUM_ROWS = 5 rows along field
subplots_per_plot = 3
buffer_px         = 5
blur_ksize        = 17
sobel_ksize       = 3
snap_win_frac     = 0.10
min_snap_win_px   = 10
low_ndvi_w        = 0.6
edge_w            = 0.4
alley_blur_px     = 7

# =============================================================
# SEGMENTATION PARAMS
# =============================================================
NDVI_VEG_THRESH   = 0.15   # lowered: capture more wheat pixels (was 0.25)
MIN_PLANT_BLOB_PX = 80     # lowered: catch smaller wheat clusters (was 150)
MAX_PLANT_BLOB_PX = 200000 # raised: allow large connected wheat patches (was 80000)
EXG_WEED_PCTILE   = 90     # raised: only top 10% ExG = weed, rest = wheat (was 72)
SAM2_SCORE_THRESH = 0.5    # lowered: accept more SAM2 masks (was 0.7)
GSD_CM            = 0.22

# =============================================================
# HELPERS
# =============================================================
def norm1d(v):
    mn, mx = v.min(), v.max()
    return (v - mn) / (mx - mn + 1e-8)

def snap_to_peak(profile, n_cells, start, nominal_step, snap_win):
    bounds = []
    L = len(profile)
    for i in range(n_cells + 1):
        xexp = int(round(start + i * nominal_step))
        lo = max(0, xexp - snap_win)
        hi = min(L-1, xexp + snap_win)
        bounds.append(int(np.argmax(profile[lo:hi+1]) + lo))
    return bounds

def enforce_monotonic(bounds, min_sep, max_val):
    out = [bounds[0]]
    for v in bounds[1:]:
        out.append(min(max_val, max(v, out[-1] + min_sep)))
    return out

# =============================================================
# STEP 1: LOAD 0731 IMAGERY + NDVI
# =============================================================
print("\n=== STEP 1: Loading 0731 imagery ===")

with rasterio.open(RGB_PATH) as src:
    IMG_W, IMG_H = src.width, src.height
    tf_rgb = src.transform
    crs    = src.crs
    R_f = src.read(1).astype(np.float32)
    G_f = src.read(2).astype(np.float32)
    B_f = src.read(3).astype(np.float32)

R = R_f / (R_f.max() or 1)
G = G_f / (G_f.max() or 1)
B = B_f / (B_f.max() or 1)
ExG = 2*G - R - B
print(f"  RGB: {IMG_W} x {IMG_H}")

with rasterio.open(NIR_PATH) as s:
    nir_raw = s.read(1).astype(np.float32); nir_tf = s.transform; nir_crs = s.crs
with rasterio.open(RED_PATH) as s:
    red_raw = s.read(1).astype(np.float32); red_tf = s.transform

nir_r = np.zeros((IMG_H, IMG_W), np.float32)
red_r = np.zeros((IMG_H, IMG_W), np.float32)
reproject(nir_raw, nir_r, src_transform=nir_tf, src_crs=nir_crs,
           dst_transform=tf_rgb, dst_crs=crs, resampling=Resampling.bilinear)
reproject(red_raw, red_r, src_transform=red_tf, src_crs=crs,
           dst_transform=tf_rgb, dst_crs=crs, resampling=Resampling.bilinear)
d = nir_r + red_r; d[d==0] = 1e-6
ndvi_arr = (nir_r - red_r) / d
print(f"  NDVI: {ndvi_arr.min():.3f} – {ndvi_arr.max():.3f}")

# =============================================================
# STEP 2: AOI MASK
# =============================================================
print("\n=== STEP 2: AOI mask ===")

aoi_gdf = gpd.read_file(SHP_PATH).to_crs(crs)
aoi_geom = unary_union(aoi_gdf.geometry.values)

# Rasterize AOI onto NDVI grid
mask_full = rasterio.features.rasterize(
    [(aoi_geom, 1)], out_shape=(IMG_H, IMG_W),
    transform=tf_rgb, fill=0, dtype=np.uint8)

ys, xs = np.where(mask_full > 0)
x0, x1 = int(xs.min()), int(xs.max())
y0, y1 = int(ys.min()), int(ys.max())

# Crop everything to AOI bounding box
ndvi_crop_full = ndvi_arr[y0:y1+1, x0:x1+1]
ms_crop_full   = mask_full[y0:y1+1, x0:x1+1]
ch, cw         = ndvi_crop_full.shape

# Build uint8 for rotation/edge detection
valid = (ms_crop_full > 0) & np.isfinite(ndvi_crop_full)
p2, p98 = np.nanpercentile(ndvi_crop_full[valid], [2, 98])
nd_norm = np.clip((ndvi_crop_full - p2) / (p98 - p2 + 1e-6), 0, 1)
nd_u8   = (np.nan_to_num(nd_norm, nan=0.0) * 255).astype(np.uint8)
nd_u8[ms_crop_full == 0] = 0
print(f"  AOI crop: {cw} x {ch} px")

# =============================================================
# STEP 3: ROTATION
# =============================================================
print("\n=== STEP 3: Rotation ===")

mrr    = aoi_geom.minimum_rotated_rectangle
coords = list(mrr.exterior.coords)
edges  = [((coords[i+1][0]-coords[i][0])**2 + (coords[i+1][1]-coords[i][1])**2,
            coords[i+1][0]-coords[i][0], coords[i+1][1]-coords[i][1])
           for i in range(4)]
edges.sort(reverse=True)
_, dxw, dyw = edges[0]
rot_deg = -float(np.degrees(np.arctan2(dyw, dxw)))
print(f"  Rotation: {rot_deg:.3f}°")

pcx, pcy = (cw-1)/2.0, (ch-1)/2.0
M = cv2.getRotationMatrix2D((pcx, pcy), rot_deg, 1.0)
corners = np.array([[0,0],[cw-1,0],[cw-1,ch-1],[0,ch-1]], dtype=np.float32)
rc = (M @ np.hstack([corners, np.ones((4,1),np.float32)]).T).T
minx,miny = float(rc[:,0].min()), float(rc[:,1].min())
maxx,maxy = float(rc[:,0].max()), float(rc[:,1].max())
newW = int(np.ceil(maxx-minx+1)); newH = int(np.ceil(maxy-miny+1))
M2 = M.copy(); M2[0,2] -= minx; M2[1,2] -= miny

nd_rot = cv2.warpAffine(nd_u8,          M2, (newW,newH), flags=cv2.INTER_LINEAR,  borderValue=0)
ms_rot = cv2.warpAffine(ms_crop_full,   M2, (newW,newH), flags=cv2.INTER_NEAREST, borderValue=0)

# Also rotate float NDVI for composite score
nd_float_rot = cv2.warpAffine(
    np.nan_to_num(nd_norm, nan=0.0), M2, (newW,newH),
    flags=cv2.INTER_LINEAR, borderValue=0).astype(np.float32)
ms_rot_f = cv2.warpAffine(ms_crop_full.astype(np.float32), M2, (newW,newH),
                           flags=cv2.INTER_NEAREST, borderValue=0)
nd_float_rot[ms_rot_f < 0.5] = 0.0

yy, xx = np.where(ms_rot > 0)
rx0,rx1 = int(xx.min()),int(xx.max())
ry0,ry1 = int(yy.min()),int(yy.max())
nd_crop     = nd_rot[ry0:ry1+1, rx0:rx1+1]
ms_crop     = ms_rot[ry0:ry1+1, rx0:rx1+1]
ndvi_rcrop  = nd_float_rot[ry0:ry1+1, rx0:rx1+1]
rch, rcw    = nd_crop.shape

# =============================================================
# STEP 4: WEED-ROBUST BOUNDARY DETECTION  (v2 composite score)
# =============================================================
print("\n=== STEP 4: Subplot boundary detection ===")

bk = blur_ksize if blur_ksize%2==1 else blur_ksize+1
nd_blur = cv2.GaussianBlur(nd_crop, (bk,bk), 0)
gx = cv2.Sobel(nd_blur, cv2.CV_32F, 1, 0, ksize=sobel_ksize)
gy = cv2.Sobel(nd_blur, cv2.CV_32F, 0, 1, ksize=sobel_ksize)
B_edge = (np.abs(gx)+np.abs(gy)).astype(np.float32) * (ms_crop > 0)
B_norm = B_edge / (B_edge.max() + 1e-6)

ndvi_safe = np.clip(np.where(ms_crop>0, ndvi_rcrop, 0.0), 0, 1)

# Composite alley score: low NDVI + high edge = alley/boundary
low_ndvi_col = (1.0 - ndvi_safe) * (ms_crop > 0)
Px_low  = low_ndvi_col.sum(axis=0)
Px_edge = B_norm.sum(axis=0)
Px = uniform_filter1d(low_ndvi_w*norm1d(Px_low) + edge_w*norm1d(Px_edge), size=alley_blur_px)

low_ndvi_row = (1.0 - ndvi_safe) * (ms_crop > 0)
Py_low  = low_ndvi_row.sum(axis=1)
Py_edge = B_norm.sum(axis=1)
Py = uniform_filter1d(low_ndvi_w*norm1d(Py_low) + edge_w*norm1d(Py_edge), size=alley_blur_px)

mxs = np.where(ms_crop.sum(axis=0) > 0)[0]
mys = np.where(ms_crop.sum(axis=1) > 0)[0]
bx0,bx1 = int(mxs.min()),int(mxs.max())
by0,by1 = int(mys.min()),int(mys.max())
gridW = bx1-bx0; gridH = by1-by0

# NOTE: plots_cols=5 along long axis (rows), plots_rows=4 across short axis (cols)
dx_nom = gridW / float(plots_cols)
dy_nom = gridH / float(plots_rows)
snap_x = int(max(min_snap_win_px, snap_win_frac*dx_nom))
snap_y = int(max(min_snap_win_px, snap_win_frac*dy_nom))

xb = snap_to_peak(Px, plots_cols, bx0, dx_nom, snap_x)
yb = snap_to_peak(Py, plots_rows, by0, dy_nom, snap_y)
xb = enforce_monotonic(xb, int(max(5,0.35*dx_nom)), len(Px)-1)
yb = enforce_monotonic(yb, int(max(5,0.35*dy_nom)), len(Py)-1)
print(f"  xb: {xb}")
print(f"  yb: {yb}")

# =============================================================
# STEP 5: BUILD SUBPLOT POLYGONS WITH CORRECT IDs
# =============================================================
print("\n=== STEP 5: Building subplot polygons ===")

A = np.array([[M2[0,0],M2[0,1],M2[0,2]],
              [M2[1,0],M2[1,1],M2[1,2]],
              [0,      0,      1      ]], dtype=np.float64)
Ainv = np.linalg.inv(A)

px_sz    = abs(tf_rgb.a); py_sz = abs(tf_rgb.e)
buf_world = buffer_px * max(px_sz, py_sz)

all_subplots   = []   # (subplot_id, world_poly, pixel_pts, crop, is_wheat)

for r_idx in range(plots_rows):       # r_idx=0 = top of image
    for c_idx in range(plots_cols):   # c_idx=0 = left of image
        xL,xR = xb[c_idx], xb[c_idx+1]
        yT,yB = yb[r_idx], yb[r_idx+1]

        # ID mapping: col_label left→right, row_label bottom→top
        col_label = r_idx + 1        # across-field direction = columns 1-4
        row_label = c_idx + 1        # along-field direction = rows 1-5 (1=bottom/south)

        plot_id = col_label*100 + row_label
        crop    = CROP_MAP.get((col_label, row_label), 'Unknown')

        xL, xR = xb[c_idx], xb[c_idx+1]
        yT, yB = yb[r_idx], yb[r_idx+1]

        # ── Find internal subplot boundaries using NDVI profile ──
        plot_ndvi    = ndvi_rcrop[yT:yB+1, xL:xR+1] * (ms_crop[yT:yB+1, xL:xR+1] > 0)
        row_profile  = uniform_filter1d(plot_ndvi.mean(axis=1).astype(float), size=15)
        plot_h       = yB - yT
        nom_sub_h    = plot_h / subplots_per_plot

        internal_ys = [yT]
        for ksub in range(1, subplots_per_plot):
            expected = int(round(ksub * nom_sub_h))
            win = int(max(10, 0.15 * nom_sub_h))
            lo  = max(0, expected - win)
            hi  = min(len(row_profile)-1, expected + win)
            valley = int(np.argmin(row_profile[lo:hi+1]) + lo)
            internal_ys.append(yT + valley)
        internal_ys.append(yB)

        for k in range(subplots_per_plot):
            sy0 = internal_ys[k]
            sy1 = internal_ys[k+1]
            sx0, sx1 = xL, xR

            subplot_id = plot_id*10 + (k+1)

            # Rotated-crop → original crop pixel coords → world coords
            corners_rc = np.array([(sx0,sy0),(sx1,sy0),(sx1,sy1),(sx0,sy1)],
                                   dtype=np.float64)
            corners_rc[:,0] += rx0; corners_rc[:,1] += ry0
            corners_h  = np.hstack([corners_rc, np.ones((4,1))])
            orig       = (Ainv @ corners_h.T).T
            # orig[:,0] = col (x), orig[:,1] = row (y) in cropped NDVI space
            # add back the crop offset to get full image pixel coords
            ox = orig[:,0] + x0   # col in full NDVI image
            oy = orig[:,1] + y0   # row in full NDVI image

            # rasterio.transform.xy(transform, row, col) → (x_world, y_world)
            world_xy = [tf_rgb * (float(col_px), float(row_px))
                        for col_px, row_px in zip(ox, oy)]
            poly_world = Polygon(world_xy)

            min_dim = min(poly_world.bounds[2]-poly_world.bounds[0],
                          poly_world.bounds[3]-poly_world.bounds[1])
            buf_use = min(buf_world, 0.45*min_dim)
            poly_buf = poly_world.buffer(-buf_use)
            if poly_buf.is_empty or poly_buf.area <= 0:
                poly_buf = poly_world

            inv_rgb = ~tf_rgb
            px_pts = []
            for xw, yw in list(poly_buf.exterior.coords[:-1]):
                # inv transform: world (x,y) → (col, row) in pixel space
                c_px, r_px = inv_rgb * (float(xw), float(yw))
                px_pts.append((float(c_px), float(r_px)))

            all_subplots.append({
                "subplot_id": subplot_id,
                "plot_id":    plot_id,
                "col":        col_label,
                "row":        row_label,
                "sub":        k+1,
                "crop":       crop,
                "is_wheat":   crop == 'Wheat',
                "world_poly": poly_buf,
                "px_pts":     px_pts,
            })

wheat_subs = [s for s in all_subplots if s['is_wheat']]
print(f"  Total subplots: {len(all_subplots)}")
print(f"  Wheat subplots: {len(wheat_subs)}")
print(f"  Wheat IDs: {sorted(s['subplot_id'] for s in wheat_subs)}")

# Sanity check — pixel coords should be within image bounds
print("\n  Coordinate sanity check:")
for sp in wheat_subs:
    pts = np.array(sp['px_pts'])
    cx, cy = pts[:,0].mean(), pts[:,1].mean()
    in_bounds = (0 <= pts[:,0]).all() and (pts[:,0] < IMG_W).all() and \
                (0 <= pts[:,1]).all() and (pts[:,1] < IMG_H).all()
    print(f"    {sp['subplot_id']}: center=({cx:.0f},{cy:.0f})  "
          f"x=[{pts[:,0].min():.0f},{pts[:,0].max():.0f}]  "
          f"y=[{pts[:,1].min():.0f},{pts[:,1].max():.0f}]  "
          f"{'OK' if in_bounds else '*** OUT OF BOUNDS ***'}")

# =============================================================
# STEP 6: LOAD SAM2
# =============================================================
print("\n=== STEP 6: Loading SAM2 ===")

USE_SAM2 = True
predictor = None
SAM2_CHECKPOINT = "./sam2_hiera_large.pt"
SAM2_CONFIG     = "sam2_hiera_l.yaml"

try:
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam2_model = build_sam2(SAM2_CONFIG, SAM2_CHECKPOINT, device=device)
    predictor  = SAM2ImagePredictor(sam2_model)
    USE_SAM2   = True
    print(f"  SAM2 loaded on {device}")
except Exception as e:
    print(f"  SAM2 unavailable: {e} — using NDVI fallback")

if USE_SAM2:
    rgb_uint8 = np.stack([
        np.clip(R_f/R_f.max()*255,0,255).astype(np.uint8),
        np.clip(G_f/G_f.max()*255,0,255).astype(np.uint8),
        np.clip(B_f/B_f.max()*255,0,255).astype(np.uint8),
    ], axis=2)

# =============================================================
# STEP 7: SEGMENT WHEAT — SAM2 box prompt + NDVI mask intersection
# =============================================================
# Strategy: use SAM2 with the subplot BOUNDING BOX as the prompt.
# SAM2 box prompts give full-canopy masks, not individual plants.
# Then intersect with NDVI vegetation mask to remove soil/weed pixels.
print(f"\n=== STEP 7: Segmenting wheat (box prompt + NDVI intersection) ===")

# =============================================================
# STEP 7: SEGMENT WHEAT — dense NDVI canopy mask per subplot
# =============================================================
print(f"\n=== STEP 7: Dense canopy segmentation ===")

all_annotations = []
ann_id = 1
total_segs = 0

def make_mask(pts, h, w):
    arr = np.array(pts, dtype=np.int32)
    m   = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [arr], 1)
    return m

def shoelace(pts):
    x,y = pts[:,0].astype(float), pts[:,1].astype(float)
    return 0.5*abs(np.dot(x,np.roll(y,-1))-np.dot(y,np.roll(x,-1)))

def contours_to_annotations(mask, bx0s, by0s, sid, min_area=100):
    """Extract contour polygons from a binary mask and add to all_annotations."""
    global ann_id, total_segs
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    added = 0
    for cnt in cnts:
        if cv2.contourArea(cnt) < min_area:
            continue
        eps    = 0.005 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, eps, True)
        if len(approx) < 3:
            continue
        pts_a = approx.reshape(-1,2).astype(float)
        pts_a[:,0] += bx0s; pts_a[:,1] += by0s
        area_v = shoelace(pts_a)
        xs_p, ys_p = pts_a[:,0], pts_a[:,1]
        all_annotations.append({
            "id":           ann_id,
            "image_id":     1,
            "category_id":  1,
            "subplot_id":   int(sid),
            "segmentation": [[float(v) for p in pts_a for v in p]],
            "area":         float(area_v),
            "bbox":         [float(xs_p.min()), float(ys_p.min()),
                             float(xs_p.max()-xs_p.min()),
                             float(ys_p.max()-ys_p.min())],
            "iscrowd":      0,
        })
        ann_id += 1; total_segs += 1; added += 1
    return added

for sp in wheat_subs:
    sid    = sp['subplot_id']
    px_pts = sp['px_pts']

    sub_mask = make_mask(px_pts, IMG_H, IMG_W)
    ys_m, xs_m = np.where(sub_mask > 0)
    if len(xs_m) == 0:
        continue

    bx0s = int(xs_m.min()); bx1s = int(xs_m.max())
    by0s = int(ys_m.min()); by1s = int(ys_m.max())
    sub_m    = sub_mask[by0s:by1s+1, bx0s:bx1s+1]
    ndvi_sub = ndvi_arr[by0s:by1s+1, bx0s:bx1s+1]
    exg_sub  = ExG[by0s:by1s+1, bx0s:bx1s+1]

    # ── NDVI vegetation mask ──────────────────────────────────
    veg = (ndvi_sub > NDVI_VEG_THRESH).astype(np.uint8) * sub_m
    if veg.sum() < 50:
        continue

    # ── ExG weed removal ─────────────────────────────────────
    veg_exg   = exg_sub[veg > 0]
    exg_thr   = np.percentile(veg_exg, EXG_WEED_PCTILE) if len(veg_exg) > 50 else 999
    ndvi_wheat = ((veg > 0) & (exg_sub <= exg_thr)).astype(np.uint8)

    if USE_SAM2:
        try:
            # ── SAM2 BOX PROMPT ───────────────────────────────
            # Give SAM2 the whole subplot as a box — it returns
            # one mask covering the dominant object (wheat canopy)
            crop_rgb = rgb_uint8[by0s:by1s+1, bx0s:bx1s+1]
            predictor.set_image(crop_rgb)

            box = np.array([0, 0, bx1s-bx0s, by1s-by0s], dtype=np.float32)
            masks, scores, _ = predictor.predict(
                point_coords=None,
                point_labels=None,
                box=box[np.newaxis, :],
                multimask_output=True,   # get 3 candidates, pick best
            )
            # Pick the mask with highest score
            best = int(np.argmax(scores))
            sam2_mask = masks[best].astype(np.uint8)

            # ── Intersect SAM2 mask with NDVI wheat mask ──────
            # SAM2 gives clean boundaries, NDVI removes non-veg pixels
            # Together they give precise wheat-only coverage
            final_mask = sam2_mask * ndvi_wheat * sub_m

            # Small morphological close to fill tiny gaps
            k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7,7))
            final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, k7)
            final_mask = final_mask * sub_m

            added = contours_to_annotations(final_mask, bx0s, by0s, sid,
                                             min_area=MIN_PLANT_BLOB_PX)
            coverage = final_mask.sum() / (sub_m.sum() + 1e-6) * 100
            print(f"  Subplot {sid}: SAM2 score={scores[best]:.2f}, "
                  f"{added} polygons, {coverage:.1f}% coverage")

        except Exception as e:
            print(f"  SAM2 error {sid}: {e} — NDVI fallback")
            USE_SAM2 = False

    if not USE_SAM2:
        # Fallback: just use NDVI wheat mask directly
        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
        fallback = cv2.morphologyEx(ndvi_wheat, cv2.MORPH_CLOSE, k5)
        fallback = fallback * sub_m
        added    = contours_to_annotations(fallback, bx0s, by0s, sid,
                                            min_area=MIN_PLANT_BLOB_PX)
        coverage = fallback.sum() / (sub_m.sum() + 1e-6) * 100
        print(f"  Subplot {sid}: NDVI fallback, {added} polygons, {coverage:.1f}% coverage")

print(f"\n  Total segments: {total_segs}")

# =============================================================
# STEP 8: WRITE JSON
# =============================================================
print("\n=== STEP 8: Writing JSON ===")

output = {
    "info":    {"description": "Student submission - COCO segmentation format (Wheat)"},
    "licenses": [],
    "images":  [{"id":1,"file_name":"0731_RGB.tif","width":IMG_W,"height":IMG_H}],
    "annotations": all_annotations,
    "categories": [{"id":1,"name":"wheat","supercategory":"object"}],
}
with open(OUTPUT_JSON,'w') as f:
    json.dump(output, f, indent=2)
print(f"  Saved: {OUTPUT_JSON}  ({len(all_annotations)} annotations)")

# =============================================================
# STEP 9: VISUALIZATION
# =============================================================
print("\n=== STEP 9: Visualization ===")

SCALE = 8
with rasterio.open(RGB_PATH) as src:
    rgb_s = src.read([1,2,3],
                      out_shape=(3,IMG_H//SCALE,IMG_W//SCALE),
                      resampling=Resampling.bilinear)
rgb_s = np.clip(np.moveaxis(rgb_s,0,-1),0,255).astype(np.uint8)

fig, ax = plt.subplots(figsize=(14,14))
ax.imshow(rgb_s)
ax.set_title(f"Task 4 — Wheat Segmentation from 0731 subplots\n"
             f"{'SAM2' if USE_SAM2 else 'NDVI blobs'}  |  {total_segs} segments", fontsize=11)

# Draw wheat segments
for ann in all_annotations[:5000]:
    seg = ann["segmentation"][0]
    pts = np.array([[seg[i]/SCALE,seg[i+1]/SCALE] for i in range(0,len(seg),2)])
    if len(pts)>=3:
        ax.add_patch(plt.Polygon(pts,fill=True,facecolor='lime',
                                  edgecolor='darkgreen',alpha=0.35,lw=0.5))

# Draw subplot boundaries (all + wheat highlighted)
for sp in all_subplots:
    pts = sp['px_pts']
    xs_p = [p[0]/SCALE for p in pts]+[pts[0][0]/SCALE]
    ys_p = [p[1]/SCALE for p in pts]+[pts[0][1]/SCALE]
    color = 'red' if sp['is_wheat'] else 'white'
    lw    = 1.5   if sp['is_wheat'] else 0.5
    ax.plot(xs_p, ys_p, '-', color=color, lw=lw, alpha=0.8)
    cx = np.mean([p[0]/SCALE for p in pts])
    cy = np.mean([p[1]/SCALE for p in pts])
    ax.text(cx, cy, str(sp['subplot_id']), fontsize=4, color='white',
            ha='center', va='center',
            bbox=dict(boxstyle='round,pad=0.1',fc='black',alpha=0.5))

plt.tight_layout()
plt.savefig("wheat_segmentation_v2.png", dpi=150, bbox_inches='tight')
print("  Saved: wheat_segmentation_v2.png")
plt.close()

# Biomass summary
subplot_area = {}
for ann in all_annotations:
    sid = ann["subplot_id"]
    subplot_area[sid] = subplot_area.get(sid,0.0) + ann["area"]

print("\n  Biomass proxy per wheat subplot:")
for sid in sorted(subplot_area):
    m2 = subplot_area[sid] * (GSD_CM/100)**2
    print(f"    Subplot {sid}: {subplot_area[sid]:10.0f} px² = {m2:.4f} m²")

print("\n=== DONE ===")
print(f"  Submit: {OUTPUT_JSON}")