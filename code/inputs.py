"""Data, model and variogram inputs shared by Experiments 1-4.

Nothing is retrained: the trained quantile network is loaded from
data/model.pt and only its predictions are recomputed.

    load_split_data       the data set and its train / validation /
                          calibration / test splits
    build_mlp, load_model quantile network and its trained weights
    predict_quantiles     lower, median and upper quantile predictions
    conformity_scores     CQR nonconformity scores (Eq. 2)
    load_chm_grid         10 m P95 canopy-height raster and its transform
    fit_score_variogram   variogram of the calibration scores, its
                          generalized exponential fit and practical range
    load_real_gedi        real GEDI footprints matched to the calibration pool
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A"]
RESPONSE = "FCH_p95"
QUANTILES = (0.05, 0.5, 0.95)          # 90% nominal intervals
ALPHA = 0.10
SEED = 1234


# ------------------------------------------------------------------ data
def load_split_data(parquet_path):
    """data_model and the train / validation / calibration / test splits."""
    data_model = pd.read_parquet(parquet_path)
    splits = {
        name: data_model[data_model["split"] == name].reset_index(drop=True)
        for name in ("train", "validation", "calibration", "test")
    }
    return data_model, splits


# ----------------------------------------------------------------- model
def _torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    return torch, nn, F


def build_mlp(input_dim):
    """Quantile network: three monotone outputs lower <= median <= upper
    obtained with softplus gaps."""
    torch, nn, F = _torch()

    class MLP(nn.Module):
        def __init__(self, input_dim):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, 64), nn.ReLU(),
                nn.Linear(64, 32), nn.ReLU(),
                nn.Linear(32, 16), nn.ReLU(),
                nn.Linear(16, 3),
            )

        def forward(self, x):
            raw = self.net(x)
            median = F.softplus(raw[:, 0:1])
            lower_gap = F.softplus(raw[:, 1:2])
            upper_gap = F.softplus(raw[:, 2:3])
            return torch.cat([median - lower_gap, median, median + upper_gap], dim=1)

    return MLP(input_dim)


def load_model(weights_path, input_dim=len(FEATURES)):
    """Trained weights (data/model.pt) on the CPU, in evaluation mode."""
    torch, _, _ = _torch()
    model = build_mlp(input_dim)
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    model.eval()
    return model


def predict_quantiles(model, frame):
    """(lower, median, upper) predictions for one split."""
    torch, _, _ = _torch()
    x = torch.tensor(frame[FEATURES].values, dtype=torch.float32)
    with torch.no_grad():
        pred = model(x).numpy()
    return pred[:, 0], pred[:, 1], pred[:, 2]


def conformity_scores(y, lower, upper):
    """CQR nonconformity score s_i = max(lower - y, y - upper) (Eq. 2)."""
    return np.maximum(lower - y, y - upper)


# ------------------------------------------------------------- CHM grid
def load_chm_grid(tif_path):
    """p95 canopy-height raster (band 'FCH_p95') and its 10 m grid transform."""
    import rasterio
    with rasterio.open(tif_path) as src:
        band = list(src.descriptions).index("FCH_p95") + 1
        return src.read(band).astype("float32"), src.transform


# ------------------------------------------------------------- variogram
def grid_variogram(data, value_column, row_column="row", column_column="column",
                   cell_size=10.0, max_lag=None, n_lags=30, n_directions=12):
    """Isotropic empirical variogram for observations on a regular grid.
    Evaluates selected grid offsets rather than every pairwise distance."""
    working = data[[row_column, column_column, value_column]].dropna().copy()
    if working.duplicated([row_column, column_column]).any():
        raise ValueError("More than one score was found in the same grid cell.")
    rows = working[row_column].astype(int)
    columns = working[column_column].astype(int)
    rows, columns = rows - rows.min(), columns - columns.min()
    n_rows, n_columns = rows.max() + 1, columns.max() + 1
    grid = np.full((n_rows, n_columns), np.nan, dtype="float32")
    grid[rows.to_numpy(), columns.to_numpy()] = working[value_column].to_numpy(dtype="float32")

    if max_lag is None:
        max_lag = 0.5 * min((n_columns - 1) * cell_size, (n_rows - 1) * cell_size)
    maximum_steps = max(1, int(max_lag / cell_size))
    lag_steps = np.unique(np.rint(np.geomspace(1, maximum_steps, n_lags)).astype(int))
    angles = np.linspace(0, np.pi, n_directions, endpoint=False)

    def paired_slices(size, shift):
        if shift >= 0:
            return slice(0, size - shift), slice(shift, size)
        return slice(-shift, size), slice(0, size + shift)

    results = []
    for target_steps in lag_steps:
        offsets = set()
        for angle in angles:
            column_shift = int(np.rint(target_steps * np.cos(angle)))
            row_shift = int(np.rint(target_steps * np.sin(angle)))
            if row_shift or column_shift:
                offsets.add((row_shift, column_shift))
        ssd = distance_pair_sum = 0.0
        total_pairs = 0
        for row_shift, column_shift in offsets:
            if abs(row_shift) >= n_rows or abs(column_shift) >= n_columns:
                continue
            r1, r2 = paired_slices(n_rows, row_shift)
            c1, c2 = paired_slices(n_columns, column_shift)
            a, b = grid[r1, c1], grid[r2, c2]
            valid = np.isfinite(a) & np.isfinite(b)
            pairs = int(valid.sum())
            if pairs == 0:
                continue
            diff = (a[valid] - b[valid]).astype("float64")
            distance = np.sqrt(row_shift ** 2 + column_shift ** 2) * cell_size
            ssd += np.sum(diff ** 2)
            distance_pair_sum += distance * pairs
            total_pairs += pairs
        if total_pairs > 0:
            results.append({"lag_m": distance_pair_sum / total_pairs,
                            "semivariance": 0.5 * ssd / total_pairs,
                            "n_pairs": total_pairs, "n_offsets": len(offsets)})
    return pd.DataFrame(results)


def generalized_exponential_variogram(distance, nugget, partial_sill, scale, shape):
    return nugget + partial_sill * (1 - np.exp(-(distance / scale) ** shape))


def fit_score_variogram(calibration_frame, scores, output_folder=None):
    """Variogram of the calibration scores and its generalized exponential fit.
    Returns the fit and the 99% practical range, which the experiments use as
    `effective_range`. Writes score_variogram.csv and
    generalized_exponential_fit.json (read by Figure 6) when a folder is given."""
    from scipy.optimize import curve_fit

    frame = calibration_frame.assign(conformity_score=np.asarray(scores, float))
    vg = grid_variogram(frame, "conformity_score", cell_size=10, max_lag=2_500,
                        n_lags=35, n_directions=12)
    lag, gamma, n_pairs = (vg[c].to_numpy() for c in ("lag_m", "semivariance", "n_pairs"))
    sigma = np.maximum(gamma / np.sqrt(n_pairs), 1e-12)   # approximate Cressie WLS
    params, _ = curve_fit(generalized_exponential_variogram, lag, gamma,
                          p0=[0.1, 9.7, 10.0, 0.35],
                          bounds=([0, 0, 0.1, 0.05], [20, 20, 10_000, 2.0]),
                          sigma=sigma, absolute_sigma=False, maxfev=100_000)
    nugget, partial_sill, scale, shape = (float(p) for p in params)
    range_99 = scale * (-np.log(1 - 0.99)) ** (1 / shape)
    fit = {"nugget": nugget, "partial_sill": partial_sill, "scale_m": scale,
           "shape": shape, "practical_range_99_m": float(range_99)}
    if output_folder is not None:
        folder = Path(output_folder)
        folder.mkdir(parents=True, exist_ok=True)
        vg.to_csv(folder / "score_variogram.csv", index=False)
        (folder / "generalized_exponential_fit.json").write_text(json.dumps(
            {"note": "Empirical variogram of calibration nonconformity scores "
                     "(10 m cells, 35 lags up to 2.5 km, 12 directions) and its "
                     "generalized exponential fit. gamma(h) = nugget + partial_sill "
                     "* (1 - exp(-(h/scale)^shape)).", **fit}, indent=2))
    return vg, fit


# ------------------------------------------------------------- real GEDI
def load_real_gedi(gpkg_path, cal_coords, epsg=32610):
    """Real GEDI footprints matched to the calibration pool. Keeps footprints
    within max(2.5 x pool spacing, 25 m) of a pool cell (used by Experiment 4)."""
    import geopandas as gpd
    from scipy.spatial import cKDTree

    gedi = gpd.read_file(gpkg_path).to_crs(epsg=epsg)
    coords = np.column_stack([gedi.geometry.x.values, gedi.geometry.y.values])
    tree = cKDTree(cal_coords)
    snap_distance, snap_index = tree.query(coords, k=1)
    spacing, _ = tree.query(cal_coords, k=2)
    tolerance = max(2.5 * float(np.median(spacing[:, 1])), 25.0)
    valid = snap_distance <= tolerance
    gedi_valid = gedi.loc[valid].copy()
    gedi_valid["snap_distance_m"] = snap_distance[valid]
    gedi_valid["snap_cal_idx"] = snap_index[valid]
    gedi_valid["is_valid"] = True
    gedi_valid["rh98_m"] = gedi_valid["rh98"] / 100.0
    return gedi_valid, {"loaded": len(gedi), "valid": int(valid.sum()),
                        "tolerance_m": tolerance}
