import csv
import fiona
import rasterio
from pyproj import Transformer
from shapely.geometry import shape as shapely_shape


def weed_locations_to_csv(shp_path, tif_path, output_csv="weed_locations.csv"):

    # Read TIF info
    with rasterio.open(tif_path) as src:
        b          = src.bounds
        tif_crs    = src.crs
        px_size_x  = abs(src.transform.a)
        px_size_y  = abs(src.transform.e)
        tif_left   = b.left
        tif_top    = b.top

    print(f"TIF CRS    : {tif_crs}")
    print(f"TIF bounds : left={tif_left:.2f} top={tif_top:.2f}")
    print(f"Pixel size : {px_size_x:.6f} m/px")

    # Read SHP info
    with fiona.open(shp_path, "r") as shp:
        shp_crs  = shp.crs
        features = list(shp)

    print(f"SHP CRS    : {shp_crs}")
    print(f"Polygons   : {len(features)}")

    # Reproject from EPSG:4326 (lon/lat) → EPSG:32614 (UTM meters)
    # always_xy=True ensures input is (longitude, latitude) order
    transformer = Transformer.from_crs(
        shp_crs, tif_crs, always_xy=True
    )
    print(f"Reprojecting {shp_crs} → {tif_crs}\n")

    rows = []
    for feature in features:
        geom = shapely_shape(feature["geometry"])

        # Reproject all polygon vertices
        coords     = list(geom.exterior.coords)
        new_coords = [transformer.transform(lon, lat) for lon, lat in coords]

        # Get bbox in projected (UTM) space
        xs = [c[0] for c in new_coords]
        ys = [c[1] for c in new_coords]
        minx, maxx = min(xs), max(xs)
        miny, maxy = min(ys), max(ys)

        # Convert UTM coords → pixel coords
        # col = (x - left) / px_size_x
        # row = (top  - y) / px_size_y
        col_min = (minx - tif_left) / px_size_x
        col_max = (maxx - tif_left) / px_size_x
        row_min = (tif_top - maxy)  / px_size_y
        row_max = (tif_top - miny)  / px_size_y

        x      = round(col_min, 2)
        y      = round(row_min, 2)
        width  = round(col_max - col_min, 2)
        height = round(row_max - row_min, 2)
        area   = round(width * height, 2)

        rows.append({"x": x, "y": y, "width": width, "height": height, "area": area})

    # Save CSV
    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["x", "y", "width", "height", "area"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved : {output_csv}  ({len(rows)} weeds)")
    print(f"\nSample (first 5):")
    for r in rows[:5]:
        print(f"  {r}")


if __name__ == "__main__":
    weed_locations_to_csv(
        shp_path="/0710_RGB.shp",
        tif_path="/0710_RGB.tif",
        output_csv="/AgriSight_Weed.csv"
    )