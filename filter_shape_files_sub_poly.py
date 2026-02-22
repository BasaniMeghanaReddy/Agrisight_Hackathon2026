import os
import fiona
from shapely.geometry import shape as shapely_shape, mapping
from shapely.ops import unary_union
from pyproj import Transformer
import warnings
warnings.filterwarnings("ignore")


def filter_weeds_within_plots(
    plots_shp,      # shapefile A — plot polygons (boundary mask)
    weeds_shp,      # shapefile B — weed polygons (thousands of them)
    output_shp,     # shapefile C — weeds that fall inside plots
    method="intersects"   # "intersects" = any overlap kept, "within" = fully inside only
):
    """
    Keeps only weed polygons (B) that fall inside plot polygons (A).
    Handles CRS mismatch automatically by reprojecting weeds to plot CRS.
    Writes result to shapefile C.
    """

    # --------------------------------------------------
    # Step 1: Load plot polygons (A) and merge into one boundary
    # --------------------------------------------------
    with fiona.open(plots_shp, "r") as shp:
        plots_crs  = shp.crs
        plot_geoms = [shapely_shape(f["geometry"]) for f in shp
                      if f["geometry"] is not None]

    plot_boundary = unary_union(plot_geoms)
    print(f"Plots (A)    : {plots_shp}")
    print(f"Plots CRS    : {plots_crs}")
    print(f"Plot count   : {len(plot_geoms)}")
    print(f"Plots bbox   : {[round(v, 4) for v in plot_boundary.bounds]}")

    # --------------------------------------------------
    # Step 2: Load weed polygons (B)
    # --------------------------------------------------
    with fiona.open(weeds_shp, "r") as shp:
        weeds_crs = shp.crs
        schema    = shp.schema.copy()
        driver    = shp.driver
        features  = list(shp)

    print(f"\nWeeds (B)    : {weeds_shp}")
    print(f"Weeds CRS    : {weeds_crs}")
    print(f"Weed count   : {len(features)}")

    # --------------------------------------------------
    # Step 3: Reproject weeds to plot CRS if needed
    # --------------------------------------------------
    transformer = None
    if str(weeds_crs) != str(plots_crs):
        print(f"\nCRS mismatch — reprojecting weeds: {weeds_crs} → {plots_crs}")
        transformer = Transformer.from_crs(
            weeds_crs, plots_crs, always_xy=True
        )

    # --------------------------------------------------
    # Step 4: Filter — keep weeds inside any plot polygon
    # --------------------------------------------------
    kept    = []
    removed = 0

    for i, feature in enumerate(features):
        if feature["geometry"] is None:
            removed += 1
            continue

        geom = shapely_shape(feature["geometry"])

        # Reproject weed geometry if CRS differs
        if transformer:
            coords     = list(geom.exterior.coords)
            new_coords = [transformer.transform(x, y) for x, y in coords]
            from shapely.geometry import Polygon
            geom = Polygon(new_coords)

        # Check if weed falls inside any plot
        if method == "within":
            keep = plot_boundary.contains(geom)
        else:
            keep = plot_boundary.intersects(geom)

        if keep:
            kept.append(feature)
        else:
            removed += 1

        # Progress update every 500 features
        if (i + 1) % 500 == 0:
            print(f"  Processed {i+1}/{len(features)}  "
                  f"kept={len(kept)}  removed={removed}")

    print(f"\nMethod       : {method}")
    print(f"Kept         : {len(kept)}")
    print(f"Removed      : {removed}")

    # --------------------------------------------------
    # Step 5: Save to shapefile C
    # --------------------------------------------------
    os.makedirs(os.path.dirname(os.path.abspath(output_shp)), exist_ok=True)

    with fiona.open(
        output_shp, "w",
        driver=driver,
        crs=weeds_crs,   # keep original weed CRS in output
        schema=schema
    ) as out:
        for feature in kept:
            out.write(feature)

    print(f"\nSaved (C)    : {output_shp}")
    print(f"  {len(kept)} weed polygons inside plots out of {len(features)} total")
    return output_shp


# ------------------------------------------------------------------
# Usage
# ------------------------------------------------------------------
if __name__ == "__main__":
    filter_weeds_within_plots(
        plots_shp="corn_subplots.shp",
        weeds_shp="/0626_RGB.shp",
        output_shp="weeds_inside_plots_v3.shp",
        method="intersects"    # change to "within" to only keep fully enclosed weeds
    )