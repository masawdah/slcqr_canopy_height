"""Draw the paper figures from the saved results.

Each figure is saved as figures/<name>.pdf and figures/<name>.png, named by
its number in the paper (figure01 ... figure15, figureA16, figureA17,
figureB18, figureB19). reproduce_paper.ipynb draws the figures of each step
right after that step, with draw_step(cfg, step).

    step        figures                          reads
    data        1, 2*, 3*                        data/
    variogram   6                                results/variogram/
    exp1        7, 8, A.16, A.17                 results/exp1/
    exp2        3, 9, B.18, B.19                 results/exp2/
    exp3        4, 5, 10, 11, 12, 13             results/exp3/
    exp4        2, 14, 15                        results/exp4/

    * Figure 2 needs the Experiment 4 footprints and Figure 3 the Experiment
      2 layouts, so they are drawn after those experiments.

Pixel maps (Figures 7 and 11-15) draw every test location as one square
marker on its 10 m cell; nothing is interpolated between locations.
"""

from __future__ import annotations

import json
import math
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize, PowerNorm, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import style as ps  # noqa: E402

REPO_DIR = CODE_DIR.parent
DESIGNS = ("Uniform random", "Spatially balanced", "Clustered",
           "Artificial gap", "GEDI-like tracks")
BLUE, GREEN, ORANGE, GREY = "#0072B2", "#009E73", "#D55E00", "0.45"
UNAVAILABLE_LABEL = "Unavailable Interval"
UNAVAILABLE_COLOR = "0.45"
MINIMUM_PAIR_FRACTION = 0.50   # a location needs pairs in half of the evaluations
DISPLAY_PERCENTILE = 98.0      # upper end of the colour scales of the pixel maps


@dataclass
class Config:
    """Input, result and figure folders, and the marker size of each pixel map
    (matplotlib ``s``, points squared)."""

    data_dir: Path = REPO_DIR / "data"
    results_dir: Path = REPO_DIR / "results"
    figures_dir: Path = REPO_DIR / "figures"
    figure03_sample_size: int = 200
    figure07_marker_size: float = 2
    figure11_marker_size: float = 5
    figure11_width_in: float = 4.875       # printed at 0.75 \textwidth
    figure12_marker_size: float = 4
    figure13_marker_size: float = 4
    figure14_marker_size: float = 5
    figure15_marker_size: float = 4

    @property
    def split_data(self) -> Path:
        return Path(self.data_dir, "final_model_data_with_split.parquet")

    @property
    def chm_raster(self) -> Path:
        return Path(self.data_dir, "CHM_10m_summary.tif")

    @property
    def out(self) -> Path:
        out = Path(self.figures_dir)
        out.mkdir(parents=True, exist_ok=True)
        return out

    def results(self, name: str) -> Path:
        return Path(self.results_dir, name)


# --------------------------------------------------------------------- helpers
def _save(fig, cfg: Config, name: str) -> Path:
    for ext in ("pdf", "png"):
        fig.savefig(cfg.out / f"{name}.{ext}", dpi=300, bbox_inches="tight",
                    pad_inches=.05, facecolor="white")
    plt.close(fig)
    return cfg.out / f"{name}.png"


def _frame(ax, linewidth=ps.FRAME_LINEWIDTH):
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(linewidth)
        spine.set_color("black")


def _no_ticks(ax):
    ax.tick_params(axis="both", which="both", labelbottom=False, labelleft=False,
                   bottom=False, left=False)


def _calibration_coordinates(cfg: Config) -> np.ndarray:
    """Calibration-pool coordinates in the order the experiments index them."""
    data = pd.read_parquet(cfg.split_data, columns=["split", "x", "y"])
    return data.loc[data["split"].eq("calibration"), ["x", "y"]].to_numpy(float)


def _raster_extent(cfg: Config):
    import rasterio
    with rasterio.open(cfg.chm_raster) as src:
        b = src.bounds
    return (b.left, b.right, b.bottom, b.top)


def _example_footprints(cfg: Config) -> pd.DataFrame:
    """Footprints of the Experiment 3 realization closest to the median
    displacement, response change and score change at 10 m error."""
    res = pd.read_csv(cfg.results("exp3") / "results.csv")
    diag = (res.loc[res["geolocation_sigma_m"].eq(10.0)
                    & res["method"].eq("SLCQR")
                    & np.isclose(res["bandwidth_multiplier"], 1.0),
                    ["repetition", "mean_realized_track_error_m",
                     "mean_absolute_response_change_m", "mean_score_change"]]
            .set_index("repetition").sort_index())
    scale = diag.quantile(.75) - diag.quantile(.25)
    scale = scale.mask(~np.isfinite(scale) | scale.eq(0), 1.0)
    pair = int(((diag - diag.median()).abs() / scale).sum(axis=1).idxmin())
    chunks = pd.read_csv(cfg.results("exp3") / "footprint_effects.csv.gz", chunksize=200_000)
    return pd.concat(c[c["repetition"].eq(pair)] for c in chunks)


def _pixel_map(fig, ax, xy, values, support, colorbar_label, marker_size, *,
               cmap="magma", percent=False, diverging=False, vmax=None,
               panel_letter=None, colorbar_kw=None, add_colorbar=True):
    """Draw each test location as a square marker; grey = no interval.
    Returns the colour bar, or the plotted artist when add_colorbar=False."""
    valid = np.asarray(support, bool) & np.isfinite(values)
    ref = np.abs(values[valid]) if diverging else values[valid]
    upper = float(np.quantile(ref, DISPLAY_PERCENTILE / 100.0)) if valid.any() else 1.0
    if not np.isfinite(upper) or upper <= 0:
        upper = 1.0
    if diverging:
        scale = dict(norm=TwoSlopeNorm(vmin=-upper, vcenter=0.0, vmax=upper))
        extend = "both"
    elif vmax is not None:
        scale = dict(vmin=0.0, vmax=vmax)
        extend = "neither"
    else:
        scale = dict(vmin=0.0, vmax=upper)
        extend = "max"

    square = dict(marker="s", s=marker_size, linewidths=0, edgecolors="none",
                  antialiaseds=False, rasterized=True)
    ax.set_facecolor("white")
    ax.scatter(xy[~valid, 0], xy[~valid, 1], c=UNAVAILABLE_COLOR, **square)
    artist = ax.scatter(xy[valid, 0], xy[valid, 1], c=values[valid], cmap=cmap,
                        **scale, **square)
    (xmin, ymin), (xmax, ymax) = xy.min(axis=0), xy.max(axis=0)
    xpad, ypad = .015 * (xmax - xmin), .015 * (ymax - ymin)
    ax.set(xlim=(xmin - xpad, xmax + xpad), ylim=(ymin - ypad, ymax + ypad), aspect="equal")
    ps.style_map_axis(ax, keep_ticks=False, keep_labels=False)
    ax.set_xlabel("")
    ax.set_ylabel("")
    if panel_letter:
        ax.text(.015, .985, f"({panel_letter})", transform=ax.transAxes,
                ha="left", va="top", fontsize=ps.LABEL_FONTSIZE, fontweight="bold",
                bbox=dict(facecolor="white", edgecolor="none", alpha=.75, pad=1.2),
                zorder=20)
    if not add_colorbar:
        return artist
    cbar = fig.colorbar(artist, ax=ax, extend=extend, **(colorbar_kw or {}))
    if percent:
        cbar.ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=None))
    ps.style_colorbar(cbar, colorbar_label)
    cbar.ax.yaxis.labelpad = 5
    return cbar


def _unavailable_legend(fig):
    fig.legend(handles=[Patch(facecolor=UNAVAILABLE_COLOR, label=UNAVAILABLE_LABEL)],
               loc="outside lower center", frameon=False, fontsize=ps.LEGEND_FONTSIZE)


def _exp3_maps(cfg: Config) -> dict:
    """Experiment 3 per-location summaries used by Figures 11-13."""
    with np.load(cfg.results("exp3") / "pointwise_results.npz", allow_pickle=False) as z:
        names = z["paired_change_metric_names"].astype(str).tolist()
        abs_change = np.asarray(z["paired_absolute_change_mean"], float)[0]
        min_pairs = int(math.ceil(MINIMUM_PAIR_FRACTION * int(z["n_paired_evaluations"])))
        min_layouts = int(math.ceil(MINIMUM_PAIR_FRACTION * int(z["n_layouts"])))
        sigma = np.asarray(z["geolocation_sigma_levels_m"], float)
        s10 = int(np.flatnonzero(np.isclose(sigma, 10.0))[0])
        final_names = z["final_output_metric_names"].astype(str).tolist()
        fw = final_names.index("interval_width_m")
        q_levels = np.asarray(z["final_output_quantile_levels"], float)
        q05 = int(np.flatnonzero(np.isclose(q_levels, .05))[0])
        q95 = int(np.flatnonzero(np.isclose(q_levels, .95))[0])
        final_q = np.asarray(z["final_output_layout_balanced_quantiles"], float)[0]
        final_count = np.asarray(z["final_output_layout_count"], float)[0]
        adverse_names = z["adverse_tail_metric_names"].astype(str).tolist()
        aw = adverse_names.index("interval_width_change_p90_m")
        return {
            "xy": np.asarray(z["test_coordinates"], float),
            "support": np.asarray(z["paired_available_count"], float)[0] >= min_pairs,
            "coverage_flip": np.asarray(z["coverage_flip_frequency"], float)[0],
            "abs_width_change": abs_change[names.index("interval_width_m")],
            "abs_score_change": abs_change[names.index("interval_score")],
            "final_width_mean": np.asarray(z["mean_interval_width_m"], float)[s10, 0],
            "final_width_range": final_q[fw, q95] - final_q[fw, q05],
            "final_width_support": final_count[fw] >= min_layouts,
            "worst_case_widening": np.asarray(z["adverse_tail_layout_balanced_mean"], float)[0, aw],
            "worst_case_support": np.asarray(z["adverse_tail_layout_count"], float)[0, aw] >= min_layouts,
        }


def _exp4_maps(cfg: Config) -> dict:
    """Experiment 4 per-location summaries used by Figures 14 and 15."""
    with np.load(cfg.results("exp4") / "pointwise_results.npz", allow_pickle=False) as z:
        sigma = np.asarray(z["geolocation_sigma_levels_m"], float)
        s0 = int(np.flatnonzero(np.isclose(sigma, 0.0))[0])
        s10 = int(np.flatnonzero(np.isclose(sigma, 10.0))[0])
        coverage = np.asarray(z["coverage_frequency"], float)
        n_real = int(z["n_geolocation_realizations"])
        min_pairs = max(2, int(math.ceil(MINIMUM_PAIR_FRACTION * n_real)))
        min_adverse = int(math.ceil(MINIMUM_PAIR_FRACTION * n_real))
        names = z["paired_change_metric_names"].astype(str).tolist()
        samples = np.asarray(z["final_width_samples_10m"], float)
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            width_mean = np.nanmean(samples, axis=0)
            width_range = (np.nanquantile(samples, .95, axis=0)
                           - np.nanquantile(samples, .05, axis=0))
        return {
            "xy": np.asarray(z["test_coordinates"], float),
            "coverage_0m": coverage[s0, 0],
            "coverage_10m": coverage[s10, 0],
            "final_width_mean": width_mean,
            "final_width_range": width_range,
            "final_width_support": np.sum(np.isfinite(samples), axis=0) >= min_pairs,
            "abs_width_change": np.asarray(z["paired_absolute_change_mean"], float)[0][
                names.index("interval_width_m")],
            "support": np.asarray(z["paired_available_count"], float)[0] >= min_pairs,
            "worst_case_widening": np.asarray(z["paired_width_change_p90_m"], float),
            "worst_case_support": np.asarray(z["adverse_pair_count"], float) >= min_adverse,
        }


# -------------------------------------------------------------------- Figure 1
def figure01(cfg: Config) -> Path:
    """Study area: Sentinel-2 true colour with the G-LiHT coverage and an
    Oregon locator map."""
    import study_area
    return _save(study_area.plot_context(cfg.data_dir), cfg, "figure01")


# -------------------------------------------------------------------- Figure 2
def figure02(cfg: Config) -> Path:
    """10 m P95 canopy height with the 142 GEDI footprints of Experiment 4."""
    import rasterio

    with rasterio.open(cfg.chm_raster) as src:
        canopy = src.read(1, masked=True).astype(float).filled(np.nan)
        extent = (src.bounds.left, src.bounds.right, src.bounds.bottom, src.bounds.top)
    effects = pd.read_csv(cfg.results("exp4") / "footprint_effects.csv.gz",
                          usecols=["reported_x", "reported_y"])
    gx, gy = effects.drop_duplicates().to_numpy(float).T

    cmap = plt.colormaps["viridis"].copy()
    cmap.set_bad("white")
    upper = float(np.nanpercentile(canopy, 99))
    fig, ax = plt.subplots(figsize=(6.5, 4.75))
    im = ax.imshow(np.ma.masked_invalid(canopy), extent=extent, origin="upper", aspect="equal",
                   cmap=cmap, norm=Normalize(0, upper), interpolation="nearest")
    ax.scatter(gx, gy, s=18, color=ORANGE, edgecolors="black", linewidths=.18,
               marker="o", rasterized=True, zorder=5, label=f"Valid GEDI points ({len(gx)})")
    ax.set_xlabel("Easting (m)", fontsize=ps.LABEL_FONTSIZE)
    ax.set_ylabel("Northing (m)", fontsize=ps.LABEL_FONTSIZE)
    ax.tick_params(axis="both", labelsize=ps.TICK_FONTSIZE)
    _frame(ax)
    ax.legend(loc="upper right", fontsize=ps.LEGEND_FONTSIZE, frameon=True)
    cb = fig.colorbar(im, ax=ax, fraction=.046, pad=.04)
    cb.set_label("Canopy height (m)", fontsize=ps.LABEL_FONTSIZE)
    cb.ax.tick_params(labelsize=ps.TICK_FONTSIZE)
    fig.subplots_adjust(left=.12, right=.98, top=.97, bottom=.10)
    return _save(fig, cfg, "figure02")


# -------------------------------------------------------------------- Figure 3
def figure03(cfg: Config) -> Path:
    """One example calibration layout per sampling design (n = 200)."""
    coords = _calibration_coordinates(cfg)
    n = cfg.figure03_sample_size
    rep = pd.read_csv(cfg.results("exp2") / "representative_realizations.csv")
    members = pd.read_csv(cfg.results("exp2") / "nested_calibration_membership.csv.gz")
    background = coords[::max(1, len(coords) // 15000)]

    fig, axes = plt.subplots(1, len(DESIGNS), figsize=(6.5, 1.95), constrained_layout=True)
    for ax, design in zip(axes, DESIGNS):
        r = int(rep.loc[rep.n_calibration.eq(n) & rep.design.eq(design), "repetition"].iloc[0])
        idx = members.loc[members.n_calibration.eq(n) & members.design.eq(design)
                          & members.repetition.eq(r), "calibration_pool_index"].to_numpy(int)
        sel = coords[idx]
        ax.scatter(background[:, 0], background[:, 1], s=1, color="0.82",
                   linewidths=0, rasterized=True)
        ax.scatter(sel[:, 0], sel[:, 1], s=2, color="black", linewidths=0, rasterized=True)
        ps.style_title(ax, design)
        ax.set_aspect("equal")
        _no_ticks(ax)
        _frame(ax, .6)
        if design in ("Clustered", "GEDI-like tracks"):
            # 500 m zoom on the densest part of the layout
            half = 250.0
            d = np.hypot(*(sel[:, None, :] - sel[None, :, :]).transpose(2, 0, 1))
            cx, cy = sel[np.argmax((d <= half).sum(1))]
            box = (cx - half, cx + half, cy - half, cy + half)
            ax.add_patch(plt.Rectangle((box[0], box[2]), 2 * half, 2 * half, fill=False,
                                       edgecolor="black", linewidth=.6, zorder=6))
            inset = ax.inset_axes([0.02, 0.02, 0.36, 0.36])
            near = coords[(coords[:, 0] >= box[0]) & (coords[:, 0] <= box[1])
                          & (coords[:, 1] >= box[2]) & (coords[:, 1] <= box[3])]
            inset.scatter(near[:, 0], near[:, 1], s=1, color="0.82", linewidths=0,
                          rasterized=True)
            inset.scatter(sel[:, 0], sel[:, 1], s=2, color="black", linewidths=0,
                          rasterized=True)
            inset.set(xlim=box[:2], ylim=box[2:], aspect="equal")
            inset.set_facecolor("white")
            _no_ticks(inset)
            _frame(inset, .6)
    return _save(fig, cfg, "figure03")


# -------------------------------------------------------------------- Figure 4
def figure04(cfg: Config, n_tracks: int = 5) -> Path:
    """Track-level geolocation error in the example Experiment 3 realization:
    reported footprints of a few tracks and the shift of each track."""
    fp = _example_footprints(cfg)
    coords = _calibration_coordinates(cfg)
    background = coords[::max(1, len(coords) // 15000)]
    shifts = (fp.assign(dx=fp.actual_x - fp.reported_x, dy=fp.actual_y - fp.reported_y)
                .groupby("track_id")[["dx", "dy"]].first())
    tracks = fp["track_id"].to_numpy()
    reported = fp[["reported_x", "reported_y"]].to_numpy(float)

    track_list = np.unique(tracks)
    if 0 < n_tracks < len(track_list):
        long_tracks = [t for t in track_list if np.sum(tracks == t) >= 10] or list(track_list)
        centred = reported - reported.mean(axis=0)
        across = np.linalg.svd(centred, full_matrices=False)[2][1]
        order = sorted(long_tracks, key=lambda t: float((centred[tracks == t] @ across).mean()))
        shown = [order[i] for i in np.round(np.linspace(0, len(order) - 1,
                                                        min(n_tracks, len(order)))).astype(int)]
    else:
        shown = list(track_list)
    colors = {t: plt.get_cmap("tab10")(i % 10) for i, t in enumerate(shown)}
    vec = shifts.loc[shown].to_numpy(float)
    extent = max(12.0, float(np.max(np.abs(vec))) * 1.25)

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.25), constrained_layout=True)
    axes[0].scatter(background[:, 0], background[:, 1], s=1, color="0.88", rasterized=True)
    for t in shown:
        m = tracks == t
        axes[0].plot(reported[m, 0], reported[m, 1], ".", markersize=3, color=colors[t])
    axes[0].set_aspect("equal")
    axes[0].set_box_aspect(1)
    axes[0].ticklabel_format(useOffset=False, style="plain")
    axes[0].set_xlabel("Easting (m)", fontsize=ps.LABEL_FONTSIZE)
    axes[0].set_ylabel("Northing (m)", fontsize=ps.LABEL_FONTSIZE)
    axes[0].xaxis.set_major_locator(MaxNLocator(nbins=4))
    axes[0].yaxis.set_major_locator(MaxNLocator(nbins=4))

    axes[1].axhline(0, color="0.75", linewidth=.8)
    axes[1].axvline(0, color="0.75", linewidth=.8)
    axes[1].quiver(np.zeros(len(vec)), np.zeros(len(vec)), vec[:, 0], vec[:, 1],
                   color=[colors[t] for t in shown], angles="xy", scale_units="xy",
                   scale=1.0, width=.008)
    axes[1].set(xlim=(-extent, extent), ylim=(-extent, extent), aspect="equal")
    axes[1].set_box_aspect(1)
    axes[1].set_xlabel("Eastward displacement (m)", fontsize=ps.LABEL_FONTSIZE)
    axes[1].set_ylabel("Northward displacement (m)", fontsize=ps.LABEL_FONTSIZE)
    for ax in axes:
        ax.tick_params(labelsize=ps.TICK_FONTSIZE)
        _frame(ax)
    return _save(fig, cfg, "figure04")


# -------------------------------------------------------------------- Figure 5
def figure05(cfg: Config) -> Path:
    """Schematic: how geolocation error changes the nonconformity score of one
    footprint. The response y_i* is read at the centre of the cell the
    displaced footprint falls in; the prediction stays at x_i."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

    blue, blue_fill = "#1772b5", "#dceeff"
    orange, orange_fill, red = "#d47b00", "#fff0cf", "#c43d3d"
    n_cells = 4                                   # 4 x 4 grid of 10 m cells
    reported = np.array([1.5, 1.5])
    displaced = reported + np.array([1.3, 0.78])
    cell_centre = np.floor(displaced) + .5

    fig = plt.figure(figsize=(6.5, 2.55))
    gs = fig.add_gridspec(1, 3, width_ratios=(1.0, 1.0, 1.45), wspace=.18,
                          left=.01, right=.99, top=.88, bottom=.04)

    def grid(ax):
        ax.set(xlim=(0, n_cells), ylim=(0, n_cells), aspect="equal")
        _no_ticks(ax)
        for x in range(n_cells):
            for y in range(n_cells):
                ax.add_patch(Rectangle((x, y), 1, 1, facecolor="#f4f6f8",
                                       edgecolor="#b7c0c8", linewidth=.6))
        _frame(ax)

    # (a) reported location
    ax = ax_a = fig.add_subplot(gs[0, 0])
    grid(ax)
    ax.add_patch(Rectangle((1, 1), 1, 1, facecolor=blue_fill, edgecolor=blue, linewidth=1.6))
    ax.scatter(*reported, s=28, color=blue, edgecolor="white", linewidth=.8, zorder=5)
    ax.annotate("reported location", xy=reported, xytext=(.2, 3.75),
                arrowprops=dict(arrowstyle="->", color=blue, linewidth=.9),
                ha="left", va="top", color=blue, fontsize=ps.TICK_FONTSIZE)
    ax.text(1.5, 1.2, r"$y_i$", ha="center", va="center", color=blue,
            fontsize=ps.LABEL_FONTSIZE)
    ps.style_title(ax, "(a) No geolocation error")

    # (b) displaced location
    ax = fig.add_subplot(gs[0, 1])
    grid(ax)
    ax.add_patch(Rectangle((1, 1), 1, 1, facecolor=blue_fill, edgecolor=blue, linewidth=1.3))
    ax.add_patch(Rectangle(tuple(np.floor(displaced)), 1, 1, facecolor=orange_fill,
                           edgecolor=orange, linewidth=1.6))
    ax.scatter(*reported, s=24, color=blue, edgecolor="white", linewidth=.8, zorder=5)
    ax.add_patch(FancyArrowPatch(reported, displaced, arrowstyle="-|>", mutation_scale=10,
                                 linewidth=1.5, color=red, zorder=6))
    ax.scatter(*displaced, s=45, marker="*", color=red, edgecolor="white", linewidth=.6, zorder=7)
    ax.scatter(*cell_centre, s=22, marker="o", facecolor=orange, edgecolor="white",
               linewidth=.7, zorder=6)
    ax.text(3.9, 1.85, "displaced\nlocation", ha="right", va="top", color=red,
            fontsize=ps.TICK_FONTSIZE, linespacing=.95)
    ax.text(2.27, 2.66, r"$y_i^{*}$", ha="center", va="center", color=orange,
            fontsize=ps.LABEL_FONTSIZE)
    ps.style_title(ax, "(b) With geolocation error")

    # (c) the two scores
    ax = fig.add_subplot(gs[0, 2])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ps.style_title(ax, "(c) Nonconformity score")
    boxes = [
        (.56, "Without geolocation error",
         r"$s_i = \max\{\hat{q}_{\mathrm{lower}}(x_i) - y_i,\; y_i - \hat{q}_{\mathrm{upper}}(x_i)\}$",
         blue_fill, blue),
        (.10, "With geolocation error",
         r"$s_i^{*} = \max\{\hat{q}_{\mathrm{lower}}(x_i) - y_i^{*},\; y_i^{*} - \hat{q}_{\mathrm{upper}}(x_i)\}$",
         orange_fill, orange),
    ]
    for y, label, equation, face, edge in boxes:
        ax.add_patch(FancyBboxPatch((.02, y), .96, .34, boxstyle="round,pad=0.01,rounding_size=0.03",
                                    facecolor=face, edgecolor=edge, linewidth=1.0))
        ax.text(.5, y + .245, label, ha="center", va="center", fontsize=ps.TICK_FONTSIZE)
        ax.text(.5, y + .105, equation, ha="center", va="center", fontsize=ps.TICK_FONTSIZE)
    # same height as the square grids, so the three titles sit on one line
    ax_a.apply_aspect()
    pa, pc = ax_a.get_position(), ax.get_position()
    ax.set_position([pc.x0, pa.y0, pc.width, pa.height])
    return _save(fig, cfg, "figure05")


# -------------------------------------------------------------------- Figure 6
def figure06(cfg: Config) -> Path:
    """Empirical variogram of the calibration nonconformity scores and its
    generalized exponential fit."""
    folder = cfg.results("variogram")
    vg = pd.read_csv(folder / "score_variogram.csv")
    fit = json.loads((folder / "generalized_exponential_fit.json").read_text())
    nugget, psill, scale, shape = (fit["nugget"], fit["partial_sill"],
                                   fit["scale_m"], fit["shape"])
    sill = nugget + psill
    range_99 = scale * (-np.log(0.01)) ** (1 / shape)
    lags = np.linspace(0.001, vg.lag_m.max(), 1500)
    curve = nugget + psill * (1 - np.exp(-(lags / scale) ** shape))

    fig, ax = plt.subplots(figsize=(6.5, 4.75), constrained_layout=True)
    ax.plot(vg.lag_m, vg.semivariance, marker="o", markersize=3.5, linewidth=1.1,
            color=BLUE, label="Observed variogram")
    ax.plot(lags, curve, color="black", linewidth=2.2, label="Generalized exponential fit")
    ax.axhline(sill, color=ORANGE, linestyle=":", linewidth=1.3, label=f"Sill (γ) = {sill:.2f}")
    ax.axvline(range_99, color=GREEN, linestyle="--", linewidth=1.3,
               label=f"Range = {range_99:.0f} m")
    ax.set_xlabel("Spatial lag h (m)", fontsize=ps.LABEL_FONTSIZE)
    ax.set_ylabel("Semivariance γ(h)", fontsize=ps.LABEL_FONTSIZE)
    ax.tick_params(labelsize=ps.TICK_FONTSIZE)
    ax.legend(fontsize=ps.LEGEND_FONTSIZE, frameon=False)
    _frame(ax)
    return _save(fig, cfg, "figure06")


# -------------------------------------------------------------------- Figure 7
def figure07(cfg: Config) -> Path:
    """Interval width at each test location for QR, GCQR and SLCQR (three
    bandwidths); uncovered test locations in grey (Experiment 1)."""
    z = np.load(cfg.results("exp1") / "pointwise_results.npz")
    xy = np.asarray(z["test_coords"], float)
    methods = [str(x) for x in z["method_names"]]
    flat = np.asarray(z["width"], float).ravel()
    lo, hi = np.nanpercentile(flat[np.isfinite(flat)], [1, 99])
    norm = PowerNorm(gamma=.72, vmin=float(lo), vmax=float(hi))
    size = cfg.figure07_marker_size
    fig, axes = plt.subplots(1, len(methods), figsize=(6.5, 2.35), squeeze=False)
    axes = axes[0]
    for j, (ax, name, values) in enumerate(zip(axes, methods, z["width"])):
        values = np.asarray(values, float)
        valid = np.isfinite(values)
        uncovered = (np.asarray(z["coverage"][j], float) == 0) & valid
        ax.scatter(xy[valid, 0], xy[valid, 1], c=values[valid], cmap=ps.CMAP_INTERVAL_WIDTH,
                   norm=norm, s=size, marker="s", linewidths=0, edgecolors="none", rasterized=True)
        ax.scatter(xy[uncovered, 0], xy[uncovered, 1], c="#9e9e9e", s=size, marker="s",
                   linewidths=0, edgecolors="none", zorder=3, rasterized=True)
        ps.style_title(ax, name.replace(" (b = ", "\n(b = "))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor("white")
        _frame(ax)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=ps.CMAP_INTERVAL_WIDTH)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=axes.tolist(), orientation="horizontal", fraction=.055,
                      pad=.005, aspect=45)
    cb.set_label("Mean interval width (m)", fontsize=ps.LABEL_FONTSIZE, labelpad=2)
    cb.ax.tick_params(labelsize=ps.TICK_FONTSIZE)
    fig.legend([Line2D([0], [0], marker="s", color="none", markerfacecolor="#9e9e9e",
                       markeredgecolor="none", markersize=6)],
               ["Uncovered test observation"], loc="lower left",
               bbox_to_anchor=(.02, .14), frameon=False, fontsize=ps.LEGEND_FONTSIZE)
    fig.subplots_adjust(left=.02, right=.98, bottom=.27, top=.82, wspace=.03)
    return _save(fig, cfg, "figure07")


# ------------------------------------------------ Figure 8, Figures A.16, A.17
def _block_maps(cfg: Config, block_size: int, name: str) -> Path:
    """Coverage, interval width and interval score averaged over square blocks
    (Experiment 1), smoothed for display with a Gaussian of sigma = 0.35 x
    block side weighted by the number of test locations used per cell."""
    from scipy.signal import fftconvolve

    rows = [("coverage", "Empirical coverage (%)", "YlGnBu"),
            ("width", "Mean interval width (m)", ps.CMAP_INTERVAL_WIDTH),
            ("interval_score", "Mean interval score (m)", "magma")]
    z = np.load(cfg.results("exp1") / f"blocks/blocks_{block_size}m.npz")
    names = [str(x) for x in z["method_names"]]
    transform = z["transform"]
    h, w = z["land_mask"].shape
    extent = (transform[2], transform[2] + transform[0] * w,
              transform[5] + transform[4] * h, transform[5])
    sigma = 0.35 * block_size / abs(float(transform[0]))
    radius = int(np.ceil(3.0 * sigma))
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    kernel = np.exp(-0.5 * (xx ** 2 + yy ** 2) / sigma ** 2)
    density = np.asarray(z["used_density"], float)

    fig = plt.figure(figsize=(6.5, 7.15))
    outer = fig.add_gridspec(6, 1, height_ratios=[1.0, .40, 1.0, .40, 1.0, .40], hspace=.02)
    for r, (key, label, cmap_name) in enumerate(rows):
        arr = np.asarray(z[key], float)
        if key == "coverage":
            arr = arr * 100 if np.nanmax(arr) <= 1.5 else arr
        smooth = np.empty_like(arr)
        for j in range(arr.shape[0]):
            density_j = density[j] if density.ndim == 3 else density
            valid = (z["land_mask"] & np.isfinite(arr[j]) & np.isfinite(density_j)
                     & (density_j > 0))
            denom = fftconvolve(np.where(valid, density_j, 0.0), kernel, mode="same")
            numer = fftconvolve(np.where(valid, arr[j] * density_j, 0.0), kernel, mode="same")
            smooth[j] = np.divide(numer, denom, out=np.full_like(numer, np.nan),
                                  where=valid & (denom > 1e-12))
        vals = smooth[np.isfinite(smooth)]
        norm = Normalize(float(np.nanpercentile(vals, 1)), float(np.nanpercentile(vals, 99)))
        cmap = plt.get_cmap(cmap_name).copy()
        cmap.set_bad("white")
        row_spec = outer[2 * r].subgridspec(1, len(names), wspace=.025)
        im = None
        for j, method in enumerate(names):
            ax = fig.add_subplot(row_spec[0, j])
            im = ax.imshow(np.ma.masked_invalid(smooth[j]), extent=extent, origin="upper",
                           cmap=cmap, norm=norm, interpolation="bicubic", aspect="equal")
            if r == 0:
                ps.style_title(ax, method.replace(" (b = ", "\n(b = "))
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
        cb_spec = outer[2 * r + 1].subgridspec(2, 1, height_ratios=[.68, .32], hspace=0)
        cb_row = cb_spec[0].subgridspec(3, 3, height_ratios=[.35, .30, .35],
                                        width_ratios=[.16, .68, .16])
        cb_ax = fig.add_subplot(cb_row[1, 1])
        label_ax = fig.add_subplot(cb_spec[1, 0])
        label_ax.axis("off")
        label_ax.text(.5, -.35, label, ha="center", va="center", fontsize=ps.LABEL_FONTSIZE)
        cb = fig.colorbar(im, cax=cb_ax, orientation="horizontal")
        cb.ax.xaxis.set_label_position("bottom")
        cb.ax.tick_params(labelsize=ps.TICK_FONTSIZE)
    fig.subplots_adjust(left=.02, right=.98, top=.94, bottom=.07)
    return _save(fig, cfg, name)


def figure08(cfg: Config) -> Path:
    """Block maps, 500 m blocks (Experiment 1)."""
    return _block_maps(cfg, 500, "figure08")


def figureA16(cfg: Config) -> Path:
    """Block maps, 250 m blocks (Experiment 1)."""
    return _block_maps(cfg, 250, "figureA16")


def figureA17(cfg: Config) -> Path:
    """Block maps, 1 km blocks (Experiment 1)."""
    return _block_maps(cfg, 1000, "figureA17")


# ----------------------------------------- Figure 9, Figures B.18 and B.19
def _layout_status(cfg: Config, n: int, name: str) -> Path:
    """Representative calibration layout, interval availability and coverage
    status for each sampling design (Experiment 2)."""
    coords = _calibration_coordinates(cfg)
    extent = _raster_extent(cfg)
    rep = pd.read_csv(cfg.results("exp2") / "representative_realizations.csv")
    members = pd.read_csv(cfg.results("exp2") / "nested_calibration_membership.csv.gz")
    status = pd.read_csv(cfg.results("exp2") / "representative_pointwise_results.csv.gz")
    point_size, calibration_size = 4, 8

    n_rows, n_cols = 3, len(DESIGNS)
    left, right, top, bottom, wsp, hsp = .55, .08, .25, .40, .05, .12
    aspect = abs(extent[3] - extent[2]) / abs(extent[1] - extent[0])
    pw = (6.5 - left - right) / (n_cols + wsp * (n_cols - 1))
    fh = pw * aspect * (n_rows + hsp * (n_rows - 1)) + top + bottom
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.5, fh), squeeze=False,
                             gridspec_kw=dict(wspace=wsp, hspace=hsp, left=left / 6.5,
                                              right=1 - right / 6.5, top=1 - top / fh,
                                              bottom=bottom / fh))
    for col, design in enumerate(DESIGNS):
        st = status[status.n_calibration.eq(n) & status.design.eq(design)].sort_values("test_id")
        xy = st[["easting", "northing"]].to_numpy(float)
        available = st["available"].astype(bool).to_numpy()
        covered = st["covered"].fillna(False).astype(bool).to_numpy()
        r = int(rep.loc[rep.n_calibration.eq(n) & rep.design.eq(design), "repetition"].iloc[0])
        idx = members.loc[members.n_calibration.eq(n) & members.design.eq(design)
                          & members.repetition.eq(r), "calibration_pool_index"].to_numpy(int)
        panels = [
            [(np.ones(len(xy), bool), "0.72")],
            [(~available, GREY), (available, GREEN)],
            [(~available, GREY), (available & covered, BLUE), (available & ~covered, ORANGE)],
        ]
        for row in range(3):
            ax = axes[row, col]
            ax.set_facecolor("white")
            ax.set(xlim=extent[:2], ylim=extent[2:], aspect="equal")
            _no_ticks(ax)
            _frame(ax)
            for mask, color in panels[row]:
                ax.scatter(xy[mask, 0], xy[mask, 1], s=point_size, c=color,
                           linewidths=0, rasterized=True)
            if row == 0:
                # calibration points in black, so blue only means "covered"
                ax.scatter(coords[idx, 0], coords[idx, 1], s=calibration_size, c="black",
                           linewidths=0, rasterized=True)
                ps.style_title(ax, design)
        if col == 0:
            for row, label in enumerate(("Calibration\nlayout", "Interval\navailability",
                                         "Coverage\nstatus")):
                axes[row, 0].set_ylabel(label, fontsize=ps.LABEL_FONTSIZE, linespacing=.95)
    fig.legend(handles=[Line2D([], [], marker="o", linestyle="none", markersize=4,
                               markerfacecolor="black", markeredgecolor="none",
                               label="Calibration point"),
                        Patch(facecolor=GREEN, label="Available Interval"),
                        Patch(facecolor=GREY, label="Unavailable Interval"),
                        Patch(facecolor=BLUE, label="Covered"),
                        Patch(facecolor=ORANGE, label="Uncovered")],
               loc="lower center", ncol=5, frameon=False, columnspacing=1.0,
               handlelength=1.2, handletextpad=.4,
               fontsize=ps.LEGEND_FONTSIZE, bbox_to_anchor=(.5, 0))
    return _save(fig, cfg, name)


def figure09(cfg: Config) -> Path:
    """Representative layouts and interval status, n = 200 (Experiment 2)."""
    return _layout_status(cfg, 200, "figure09")


def figureB18(cfg: Config) -> Path:
    """Representative layouts and interval status, n = 100 (Experiment 2)."""
    return _layout_status(cfg, 100, "figureB18")


def figureB19(cfg: Config) -> Path:
    """Representative layouts and interval status, n = 300 (Experiment 2)."""
    return _layout_status(cfg, 300, "figureB19")


# ------------------------------------------------------------------- Figure 10
def figure10(cfg: Config) -> Path:
    """Nonconformity scores without and with geolocation error, example
    Experiment 3 realization."""
    fp = _example_footprints(cfg)
    a = fp["nominal_score"].to_numpy(float)
    b = fp["misregistered_score"].to_numpy(float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    lo, hi = float(min(a.min(), b.min())), float(max(a.max(), b.max()))
    lim = (lo - .04 * (hi - lo), hi + .04 * (hi - lo))
    fig, ax = plt.subplots(figsize=(4.6, 4.3), constrained_layout=True)
    ax.scatter(a, b, s=14, alpha=.55, color=ORANGE, edgecolors="none", rasterized=True)
    ax.plot(lim, lim, color="black", linestyle="--", linewidth=1.2)
    ax.set(xlim=lim, ylim=lim, aspect="equal")
    ax.set_xlabel("Score without geolocation error", fontsize=ps.LABEL_FONTSIZE)
    ax.set_ylabel("Score with geolocation error", fontsize=ps.LABEL_FONTSIZE)
    ax.tick_params(direction="out", length=3.5, width=ps.FRAME_LINEWIDTH,
                   labelsize=ps.TICK_FONTSIZE)
    _frame(ax)
    return _save(fig, cfg, "figure10")


# ------------------------------------------------------------------- Figure 11
def figure11(cfg: Config) -> Path:
    """How often geolocation error changed the coverage of each test location
    (Experiment 3)."""
    d = _exp3_maps(cfg)
    width = cfg.figure11_width_in
    fig, ax = plt.subplots(figsize=(width, width * 5.0 / 6.5), constrained_layout=True)
    _pixel_map(fig, ax, d["xy"], d["coverage_flip"], d["support"], "Coverage change frequency",
               cfg.figure11_marker_size, cmap=ps.CMAP_COVERAGE_CHANGE, percent=True,
               colorbar_kw=dict(shrink=.8, pad=.02))
    if (~d["support"]).any():
        _unavailable_legend(fig)
    return _save(fig, cfg, "figure11")


# ------------------------------------------------------------------- Figure 12
def figure12(cfg: Config) -> Path:
    """Mean absolute change in interval width and interval score
    (Experiment 3)."""
    d = _exp3_maps(cfg)
    panels = ((d["abs_width_change"], "Mean absolute width change (m)"),
              (d["abs_score_change"], "Mean absolute score change (m)"))
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.55), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=.04, wspace=.06)
    for ax, (values, label) in zip(axes, panels):
        _pixel_map(fig, ax, d["xy"], values, d["support"], label, cfg.figure12_marker_size,
                   cmap=ps.CMAP_ABSOLUTE_CHANGE,
                   colorbar_kw=dict(shrink=.92, pad=.02, fraction=.05))
    if (~d["support"]).any():
        _unavailable_legend(fig)
    return _save(fig, cfg, "figure12")


# ------------------------------------------------------ Figures 13 and 15
def _uncertainty_product(cfg: Config, d: dict, marker_size: float, name: str,
                         legend: bool) -> Path:
    """(a) mean final interval width, (b) its 5th-95th percentile range,
    (c) mean absolute width change, (d) worst-case widening (90th percentile
    of the signed width change, diverging scale)."""
    panels = (
        (d["final_width_mean"], d["final_width_support"],
         "Mean final interval width (m)", ps.CMAP_INTERVAL_WIDTH, False),
        (d["final_width_range"], d["final_width_support"],
         "Range of interval width (m)", ps.CMAP_WIDTH_RANGE, False),
        (d["abs_width_change"], d["support"],
         "Mean absolute width change (m)", ps.CMAP_ABSOLUTE_CHANGE, False),
        (d["worst_case_widening"], d["worst_case_support"],
         "Worst-case widening (m)", ps.CMAP_SIGNED_CHANGE, True),
    )
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.2), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=.04, h_pad=.04, wspace=.06, hspace=.04)
    for ax, letter, (values, support, label, cmap, diverging) in zip(axes.flat, "abcd", panels):
        _pixel_map(fig, ax, d["xy"], values, support, label, marker_size, cmap=cmap,
                   diverging=diverging, panel_letter=letter,
                   colorbar_kw=dict(shrink=.92, pad=.02, fraction=.05))
    if legend:
        _unavailable_legend(fig)
    return _save(fig, cfg, name)


def figure13(cfg: Config) -> Path:
    """SLCQR interval width with geolocation error propagated (Experiment 3)."""
    d = _exp3_maps(cfg)
    return _uncertainty_product(cfg, d, cfg.figure13_marker_size, "figure13",
                                legend=bool((~d["support"]).any()))


def figure15(cfg: Config) -> Path:
    """Interval-width response to geolocation error, real GEDI footprints
    (Experiment 4)."""
    return _uncertainty_product(cfg, _exp4_maps(cfg), cfg.figure15_marker_size, "figure15",
                                legend=True)


# ------------------------------------------------------------------- Figure 14
def figure14(cfg: Config) -> Path:
    """Coverage frequency without and with geolocation error, real GEDI
    footprints (Experiment 4)."""
    d = _exp4_maps(cfg)
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.05), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=.02, h_pad=.03, wspace=.03)
    for ax, values in zip(axes, (d["coverage_0m"], d["coverage_10m"])):
        artist = _pixel_map(fig, ax, d["xy"], values, np.isfinite(values), "",
                            cfg.figure14_marker_size, cmap=ps.CMAP_COVERAGE_FREQUENCY,
                            vmax=1.0, add_colorbar=False)
    # one horizontal colour bar for both maps (same 0-100% scale)
    cbar = fig.colorbar(artist, ax=axes, location="bottom", shrink=.45, anchor=(.62, 1.0),
                        aspect=35, pad=.03)
    cbar.ax.xaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ps.style_colorbar(cbar, "Coverage frequency", horizontal=True)
    # legend on the colour bar's row, aligned with the left map's frame
    fig.canvas.draw()
    left_frame = axes[0].get_position().x0
    bar = cbar.ax.get_position()
    legend = fig.legend(
        handles=[Patch(facecolor=UNAVAILABLE_COLOR, label=UNAVAILABLE_LABEL)],
        loc="center left", bbox_to_anchor=(left_frame, (bar.y0 + bar.y1) / 2),
        bbox_transform=fig.transFigure, frameon=False,
        fontsize=ps.LEGEND_FONTSIZE, borderaxespad=0, borderpad=0)
    legend.set_in_layout(False)
    return _save(fig, cfg, "figure14")


# ------------------------------------------------------------------ drawing
# Figures drawn after each step of reproduce_paper.ipynb, by the results they need.
FIGURES_BY_STEP = {
    "data": (figure01,),
    "variogram": (figure06,),
    "exp1": (figure07, figure08, figureA16, figureA17),
    "exp2": (figure03, figure09, figureB18, figureB19),
    "exp3": (figure04, figure05, figure10, figure11, figure12, figure13),
    "exp4": (figure02, figure14, figure15),
}

ALL_FIGURES = (figure01, figure02, figure03, figure04, figure05, figure06, figure07,
               figure08, figure09, figure10, figure11, figure12, figure13, figure14,
               figure15, figureA16, figureA17, figureB18, figureB19)


def draw(cfg: Config | None = None, figures=ALL_FIGURES) -> list[Path]:
    """Draw the given figures (default: all) and return the PNG paths."""
    cfg = cfg or Config()
    ps.apply_publication_rc()
    saved = []
    for make in figures:
        path = make(cfg)
        print(f"saved figures/{path.stem}.pdf and .png")
        saved.append(path)
    return saved


def draw_step(cfg: Config, step: str) -> list[Path]:
    """Draw the figures that need the results of one notebook step."""
    return draw(cfg, FIGURES_BY_STEP[step])


if __name__ == "__main__":
    draw()
