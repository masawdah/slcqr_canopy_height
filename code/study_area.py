"""Figure 1: Sentinel-2 true colour around the G-LiHT coverage.

download_context_data() made the two files in data/context/ with Google Earth
Engine; it is kept to show how they were made and is not needed to reproduce
the figure. plot_context() draws Figure 1 from those files.

    data/context/sentinel2_rgb_context.tif   Sentinel-2 B4/B3/B2 median, UTM 10N
    data/context/oregon_boundary.geojson     Oregon outline for the locator map
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as ps  # noqa: E402

CHM_PATH = "CHM_10m_summary.tif"        # relative to the data folder
CONTEXT_DIR = "context"                  # relative to the data folder
RGB_NAME = "sentinel2_rgb_context.tif"
OREGON_NAME = "oregon_boundary.geojson"
UTM_CRS = "EPSG:32610"


def _study_bounds(root: Path):
    import rasterio
    with rasterio.open(root / CHM_PATH) as src:
        return src.bounds, src.crs


# --------------------------------------------------------------- step 1: GEE
def download_context_data(root: Path, buffer_m: float = 8000,
                          start: str = "2019-07-01", end: str = "2019-09-30",
                          scale: float = 10, max_cloud: float = 20,
                          project: str | None = None) -> None:
    """Download a cloud-masked Sentinel-2 median (B4, B3, B2) for the study
    area plus `buffer_m` on each side, and the Oregon boundary."""
    import ee
    import geemap

    try:
        ee.Initialize(project=project)
    except Exception as err:
        raise RuntimeError(
            "Earth Engine could not start. If you have never signed in on this "
            "computer, run `earthengine authenticate` in a terminal once (or "
            "ee.Authenticate(auth_mode='localhost') in the notebook). Check also that "
            f"`project` is your Cloud project ID, e.g. 'ee-yourname'. Original error: {err}"
        ) from err

    root = Path(root)
    out = root / CONTEXT_DIR
    out.mkdir(parents=True, exist_ok=True)

    b, _ = _study_bounds(root)
    region = ee.Geometry.Rectangle(
        [b.left - buffer_m, b.bottom - buffer_m, b.right + buffer_m, b.top + buffer_m],
        proj=UTM_CRS, geodesic=False)

    def mask_scl(img):
        scl = img.select("SCL")
        # drop cloud shadow (3), cloud medium/high (8, 9), cirrus (10), snow (11)
        good = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(11))
        return img.updateMask(good)

    s2 = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
          .filterBounds(region)
          .filterDate(start, end)
          .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", max_cloud))
          )
    print("Sentinel-2 scenes used:", s2.size().getInfo())
    bands = ["B4", "B3", "B2"]
    clear = s2.map(mask_scl).median().select(bands)
    # pixels masked in every scene (late snow, bright rock flagged as cloud)
    # are filled from the unmasked median, so the image has no holes
    rgb = clear.unmask(s2.median().select(bands)).toUint16().clip(region)

    rgb_path = out / RGB_NAME
    try:
        geemap.ee_export_image(rgb, filename=str(rgb_path), scale=scale,
                               region=region, crs=UTM_CRS, file_per_band=False)
    except Exception as err:  # request too large: retry coarser
        print(f"Export at {scale} m failed ({err}); retrying at {2 * scale} m.")
        geemap.ee_export_image(rgb, filename=str(rgb_path), scale=2 * scale,
                               region=region, crs=UTM_CRS, file_per_band=False)
    if not rgb_path.exists():
        raise RuntimeError("Sentinel-2 export did not produce a file; try scale=20.")

    oregon = ee.FeatureCollection("TIGER/2018/States").filter(ee.Filter.eq("NAME", "Oregon"))
    geemap.ee_to_gdf(oregon).to_file(out / OREGON_NAME, driver="GeoJSON")
    print("Saved:", rgb_path, "and", out / OREGON_NAME)


# ------------------------------------------------------------- step 2: plot
def _fill_nodata(rgb: np.ndarray) -> np.ndarray:
    """Fill no-data pixels (all bands 0) with the nearest valid pixel."""
    from scipy import ndimage
    empty = (rgb == 0).all(0) | ~np.isfinite(rgb).all(0)
    if not empty.any():
        return rgb
    idx = ndimage.distance_transform_edt(empty, return_distances=False, return_indices=True)
    return rgb[:, idx[0], idx[1]]


def _stretch(rgb: np.ndarray, low=1, high=99, gamma=1.3) -> np.ndarray:
    """Linear stretch with one range for all three bands (keeps the true
    colour balance), then gamma brightening. rgb shape: 3, rows, cols."""
    valid = np.isfinite(rgb).all(0) & (rgb > 0).all(0)
    lo, hi = np.percentile(rgb[:, valid], [low, high])
    out = np.clip((np.moveaxis(rgb, 0, -1) - lo) / (hi - lo), 0, 1)
    return out ** (1 / gamma)


def _coverage_mask(root: Path):
    """Outline of the G-LiHT coverage: valid CHM cells, gaps closed."""
    import rasterio
    from scipy import ndimage
    with rasterio.open(root / CHM_PATH) as src:
        valid = np.isfinite(src.read(1, masked=True).astype(float).filled(np.nan))
        b = src.bounds
    valid = ndimage.binary_closing(valid, structure=np.ones((5, 5)), iterations=2)
    valid = ndimage.binary_fill_holes(valid)
    return valid.astype(float), (b.left, b.right, b.bottom, b.top)


def _scale_bar(ax, length_m=None, pad=.05):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    if length_m is None:  # about a fifth of the map width: 1, 2, 5 or 10 km
        target = (x1 - x0) / 5
        length_m = max(v for v in (500, 1000, 2000, 5000, 10000) if v <= max(target, 500))
    x = x0 + pad * (x1 - x0)
    y = y0 + pad * (y1 - y0)
    h = .012 * (y1 - y0)
    for k, colour in enumerate(("black", "white")):
        ax.add_patch(plt.Rectangle((x + k * length_m / 2, y), length_m / 2, h,
                                   facecolor=colour, edgecolor="black", lw=.6, zorder=6))
    ax.text(x + length_m / 2, y + 1.8 * h, (f"{length_m / 1000:g} km" if length_m >= 1000 else f"{length_m:g} m"), ha="center",
            va="bottom", fontsize=ps.TICK_FONTSIZE, zorder=6,
            bbox=dict(facecolor="white", edgecolor="none", alpha=.75, pad=1))


def _north_arrow(ax, x=.94, y=.86):
    ax.annotate("N", xy=(x, y + .08), xytext=(x, y), xycoords="axes fraction",
                ha="center", va="center", fontsize=ps.LABEL_FONTSIZE, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1.0),
                bbox=dict(facecolor="white", edgecolor="none", alpha=.75, pad=1))


def plot_context(root: Path, gamma: float = 1.3, view_buffer_m: float | None = 800,
                 scale_bar_m: float | None = 1000,
                 outline_colour: str = "#FFD700", inset: bool = True,
                 inset_loc: str = "upper right",
                 width_in: float = 6.5, height_in: float = 5.6):
    """Draw the Sentinel-2 map with the G-LiHT coverage outlined; returns the figure."""
    import geopandas as gpd
    import rasterio
    from matplotlib.lines import Line2D
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    from pyproj import Transformer

    root = Path(root)
    with rasterio.open(root / CONTEXT_DIR / RGB_NAME) as src:
        rgb = src.read().astype(float)
        e = src.bounds
    image = _stretch(_fill_nodata(rgb), gamma=gamma)
    mask, mext = _coverage_mask(root)
    if view_buffer_m is None:
        view = (e.left, e.right, e.bottom, e.top)
    else:  # show only the study area plus view_buffer_m on each side
        view = (max(e.left, mext[0] - view_buffer_m), min(e.right, mext[1] + view_buffer_m),
                max(e.bottom, mext[2] - view_buffer_m), min(e.top, mext[3] + view_buffer_m))

    fig, ax = plt.subplots(figsize=(width_in, height_in))
    ax.imshow(image, extent=(e.left, e.right, e.bottom, e.top), origin="upper",
              interpolation="bilinear")
    ax.contour(mask, levels=[.5], extent=mext, origin="upper",
               colors=outline_colour, linewidths=1.3, zorder=5)
    ax.set_xlim(view[0], view[1])
    ax.set_ylim(view[2], view[3])
    ax.set_aspect("equal")
    ax.set_xlabel("Easting (m)", fontsize=ps.LABEL_FONTSIZE)
    ax.set_ylabel("Northing (m)", fontsize=ps.LABEL_FONTSIZE)
    ax.tick_params(axis="both", labelsize=ps.TICK_FONTSIZE)
    ax.ticklabel_format(style="plain", useOffset=False)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_linewidth(ps.FRAME_LINEWIDTH)
    _scale_bar(ax, scale_bar_m)  # None = automatic length
    # north arrow on the side opposite the inset
    _north_arrow(ax, x=.06 if "right" in inset_loc else .94)
    ax.legend([Line2D([0], [0], color=outline_colour, lw=1.6)], ["Study area"],
              loc="lower right", fontsize=ps.LEGEND_FONTSIZE, frameon=True, framealpha=.85)

    if inset and (root / CONTEXT_DIR / OREGON_NAME).exists():
        oregon = gpd.read_file(root / CONTEXT_DIR / OREGON_NAME).to_crs("EPSG:5070")
        to_albers = Transformer.from_crs(UTM_CRS, "EPSG:5070", always_xy=True)
        cx, cy = to_albers.transform((mext[0] + mext[1]) / 2, (mext[2] + mext[3]) / 2)
        ins = inset_axes(ax, width="30%", height="26%", loc=inset_loc, borderpad=.6)
        oregon.plot(ax=ins, facecolor="0.92", edgecolor="black", linewidth=.6)
        ins.plot(cx, cy, marker="s", ms=5, color=ps_red(), markeredgecolor="black", mew=.5)
        ins.text(.55, .32, "Oregon", transform=ins.transAxes, ha="center",
                 fontsize=ps.TICK_FONTSIZE)
        ins.set_xticks([])
        ins.set_yticks([])
        ins.set_xlabel("")
        ins.set_ylabel("")
        ins.set_facecolor("white")
        for sp in ins.spines.values():
            sp.set_linewidth(.6)

    fig.subplots_adjust(left=.12, right=.98, top=.98, bottom=.09)
    return fig


def ps_red():
    return "#D55E00"  # Okabe-Ito vermillion, as ORANGE in figures.py
