"""Fonts, frames and colour maps shared by all paper figures."""

import matplotlib.pyplot as plt


TITLE_FONTSIZE = 8.5
LABEL_FONTSIZE = 9
TICK_FONTSIZE = 7.5
LEGEND_FONTSIZE = 9
FRAME_LINEWIDTH = 0.8

# One colour map per kind of map quantity, so the same quantity has the same
# colours in every figure.
CMAP_INTERVAL_WIDTH = "viridis"     # interval width (Figures 7, 13a, 15a)
CMAP_WIDTH_RANGE = "BuPu"           # range of interval width (Figures 13b, 15b)
CMAP_ABSOLUTE_CHANGE = "magma"      # mean absolute change of width or score (Figures 12, 13c, 15c)
CMAP_COVERAGE_CHANGE = "magma"      # coverage change frequency (Figure 11)
CMAP_SIGNED_CHANGE = "RdBu_r"       # signed change, centred on 0 (Figures 13d, 15d)
CMAP_COVERAGE_FREQUENCY = "viridis" # coverage frequency 0-100% (Figure 14)


def apply_publication_rc():
    """Apply the common Matplotlib defaults used by the publication figures."""
    plt.rcParams.update({
        "font.size": TICK_FONTSIZE,
        "axes.titlesize": TITLE_FONTSIZE,
        "axes.labelsize": LABEL_FONTSIZE,
        "xtick.labelsize": TICK_FONTSIZE,
        "ytick.labelsize": TICK_FONTSIZE,
        "legend.fontsize": LEGEND_FONTSIZE,
        "axes.grid": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def style_map_axis(ax, *, keep_ticks=False, keep_labels=False):
    """Apply the common map frame, grid, and tick treatment to an axis."""
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(FRAME_LINEWIDTH)
        spine.set_color("black")
    ax.tick_params(
        axis="both", which="both",
        labelsize=TICK_FONTSIZE,
        bottom=keep_ticks, left=keep_ticks,
        labelbottom=keep_labels, labelleft=keep_labels,
    )


# Names shown in the figures for the sampling designs. The result files keep
# the design keys used in the code (e.g. "Artificial gap").
DESIGN_LABELS = {
    "Artificial gap": "Unsampled region",
}


def design_label(name):
    """Name to show in a figure for a sampling design key."""
    return DESIGN_LABELS.get(str(name), str(name))


def style_title(ax, title, *, pad=3):
    ax.set_title(
        design_label(title), fontsize=TITLE_FONTSIZE, fontweight="bold",
        pad=pad, linespacing=.95,
    )


def style_colorbar(cb, label, *, horizontal=False):
    """Apply common colorbar typography."""
    cb.ax.tick_params(labelsize=TICK_FONTSIZE)
    if horizontal:
        cb.ax.xaxis.set_label_position("bottom")
    cb.set_label(label, fontsize=LABEL_FONTSIZE, labelpad=1)


apply_publication_rc()
