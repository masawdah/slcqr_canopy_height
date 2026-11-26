"""Experiment 4: real GEDI footprints with simulated geolocation error.

How does geolocation error affect SLCQR when the calibration footprints are
real GEDI shots (Section 3.4.4 of the paper)? The 142 real GEDI footprints
inside the study area keep their reported locations and order; no track
structure is imposed. In each of 100 realizations every footprint is shifted
by (dx, dy) ~ N(0, 10^2) m. Canopy height is sampled from the 10 m CHM raster
at the reported location (no error) and at the displaced location (with
error), while the model prediction stays at the reported location. Both
scenarios use the footprints that remain valid after displacement.

Run from reproduce_paper.ipynb (``%run -i code/exp4.py``) after the cells that
define: data_model, scores, cal_coords, test_coords, y_cal_np,
lower_quantile_cal, upper_quantile_cal, y_test_np, lower_quantile_te,
upper_quantile_te, h_geo, effective_range, alpha and gedi_gdf_valid. Set
EXP4_CHM_RASTER_PATH to the CHM GeoTIFF (data/CHM_10m_summary.tif).

Outputs (results/exp4/)
    results.csv               one row per realization, error level and bandwidth
    table4.csv                Table 4: SLCQR at b = h_geo without and with
                              geolocation error, paired change and 95% CI
    pointwise_results.npz     per test location summaries (Figures 14 and 15)
    footprint_effects.csv.gz  reported and displaced footprint locations (Figure 2)
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform as transform_xy
from rasterio.windows import Window
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "./code")
from slcqr import distance_local_cqr, make_spatial_grid_regions, pointwise_interval_score


# %% 1. Settings

N_GEOLOCATION_REALIZATIONS = int(
    os.environ.get("EXP4_N_REALIZATIONS", "100")
)

CHM_RASTER_PATH = os.environ.get("EXP4_CHM_RASTER_PATH", "../data/CHM_10m_summary.tif").strip()
CHM_RESAMPLING_NAME = os.environ.get("EXP4_CHM_RESAMPLING", "bilinear").strip().lower()
CHM_MIN_VALID_VALUE_M = float(os.environ.get("EXP4_CHM_MIN_VALID_M", "0"))
CHM_MAX_VALID_VALUE_M = float(os.environ.get("EXP4_CHM_MAX_VALID_M", "100"))
RANDOM_SEED = 20260921
GEOLOCATION_SIGMA_LEVELS_M = (0.0, 10.0)

BANDWIDTH_MULTIPLIERS = (0.5, 1.0, 2.0)

MINIMUM_POINTWISE_PAIR_FRACTION = 0.50
ADVERSE_TAIL_QUANTILE = 0.90
FINAL_OUTPUT_QUANTILES = (0.05, 0.95)
INTERVAL_SCORE_INCREASE_THRESHOLD = 1.0
MINIMUM_ADVERSE_SHIFT_FRACTION = 0.50

BOOTSTRAP_N_RESAMPLES = int(
    os.environ.get("EXP4_BOOTSTRAP_N_RESAMPLES", "10000")
)
BOOTSTRAP_CONFIDENCE_LEVEL = 0.95
SCORE_CHANGE_TOLERANCE = 1e-8

REGION_CELL_SIZE_M = 1000.0
MINIMUM_REGION_TEST_COUNT = 50
MINIMUM_REGION_AVAILABLE_COUNT = 30

OUTPUT_DIRECTORY = Path(os.environ.get("EXP4_OUTPUT_DIRECTORY", "../results/exp4"))
OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)


# %% 2. Validate and standardize notebook inputs

REQUIRED_OBJECTS = (
    "data_model",
    "scores",
    "cal_coords",
    "test_coords",
    "y_cal_np",
    "lower_quantile_cal",
    "upper_quantile_cal",
    "y_test_np",
    "lower_quantile_te",
    "upper_quantile_te",
    "h_geo",
    "effective_range",
    "alpha",
    "gedi_gdf_valid",
)

missing_objects = [name for name in REQUIRED_OBJECTS if name not in globals()]
if missing_objects:
    raise NameError(
        "Run the preceding notebook cells first. Missing: "
        f"{missing_objects}"
    )

scores_array = np.asarray(scores, dtype=float).reshape(-1)
calibration_coordinates = np.asarray(cal_coords, dtype=float)
test_coordinates = np.asarray(test_coords, dtype=float)
calibration_response = np.asarray(y_cal_np, dtype=float).reshape(-1)
calibration_lower = np.asarray(lower_quantile_cal, dtype=float).reshape(-1)
calibration_upper = np.asarray(upper_quantile_cal, dtype=float).reshape(-1)
test_response = np.asarray(y_test_np, dtype=float).reshape(-1)
test_lower = np.asarray(lower_quantile_te, dtype=float).reshape(-1)
test_upper = np.asarray(upper_quantile_te, dtype=float).reshape(-1)

alpha_value = float(alpha)
target_coverage = 1.0 - alpha_value
calibration_bandwidth_m = float(h_geo)
maximum_calibration_distance_m = float(effective_range)
geolocation_levels = tuple(float(v) for v in GEOLOCATION_SIGMA_LEVELS_M)
bandwidth_multipliers = tuple(float(v) for v in BANDWIDTH_MULTIPLIERS)
bandwidth_configurations = tuple(
    {
        "multiplier": mult,
        "bandwidth_m": calibration_bandwidth_m * mult,
        "maximum_distance_m": maximum_calibration_distance_m * mult,
    }
    for mult in bandwidth_multipliers
)

n_dense = len(scores_array)
n_test = len(test_response)

# --- Underlying spatial CHM response field ---
if not CHM_RASTER_PATH:
    raise RuntimeError(
        "EXP4_CHM_RASTER_PATH is not set. Provide a georeferenced CHM "
        "GeoTIFF/COG with canopy height in metres."
    )

if not Path(CHM_RASTER_PATH).exists():
    raise FileNotFoundError(f"CHM raster not found: {CHM_RASTER_PATH}")

if CHM_RESAMPLING_NAME not in {"nearest", "bilinear"}:
    raise ValueError(
        f"Unsupported EXP4_CHM_RESAMPLING={CHM_RESAMPLING_NAME!r}; "
        "choose nearest or bilinear."
    )
chm_src = rasterio.open(CHM_RASTER_PATH)

if CHM_RESAMPLING_NAME == "bilinear" and (
    abs(chm_src.transform.b) > 1e-12 or abs(chm_src.transform.d) > 1e-12
):
    chm_src.close()
    raise ValueError(
        "Bilinear CHM sampling currently requires a north-up raster "
        "(zero rotation terms). Use EXP4_CHM_RESAMPLING=nearest for a rotated raster."
    )

if chm_src.crs is None:
    chm_src.close()
    raise ValueError("The CHM raster has no CRS; geolocation sampling requires a defined CRS.")

chm_crs = chm_src.crs
gedi_crs = gedi_gdf_valid.crs
if gedi_crs is None:
    chm_src.close()
    raise ValueError("gedi_gdf_valid has no CRS; cannot transform GEDI coordinates to the CHM CRS.")


def sample_chm_at_coordinates(coordinates_xy):
    """Sample the CHM at arbitrary coordinates in the GEDI CRS.

    `nearest` uses rasterio's native cell lookup. `bilinear` performs a
    four-cell interpolation for north-up rasters, which avoids an artificial
    step response when a sub-pixel displacement is simulated.
    """
    coords = np.asarray(coordinates_xy, dtype=float).reshape(-1, 2)
    if np.any(~np.isfinite(coords)):
        raise ValueError("CHM sampling received non-finite coordinates.")

    if gedi_crs != chm_crs:
        xs, ys = transform_xy(
            gedi_crs, chm_crs, coords[:, 0].tolist(), coords[:, 1].tolist()
        )
        sample_coords = np.column_stack([xs, ys])
    else:
        sample_coords = coords

    samples = np.full(len(sample_coords), np.nan, dtype=float)

    if CHM_RESAMPLING_NAME == "nearest":
        values = chm_src.sample(sample_coords, indexes=1, masked=True)
        for i, value in enumerate(values):
            if np.ma.isMaskedArray(value) and bool(np.any(value.mask)):
                continue
            scalar = float(np.asarray(value).reshape(-1)[0])
            if np.isfinite(scalar) and CHM_MIN_VALID_VALUE_M <= scalar <= CHM_MAX_VALID_VALUE_M:
                samples[i] = scalar
        return samples

    # Bilinear interpolation in raster pixel coordinates.
    inv_transform = ~chm_src.transform
    for i, (x, y) in enumerate(sample_coords):
        col_f, row_f = inv_transform * (float(x), float(y))
        col0, row0 = int(np.floor(col_f)), int(np.floor(row_f))
        dx, dy = col_f - col0, row_f - row0
        if row0 < 0 or col0 < 0 or row0 + 1 >= chm_src.height or col0 + 1 >= chm_src.width:
            continue
        arr = chm_src.read(
            1,
            window=Window(col0, row0, 2, 2),
            masked=True,
            boundless=False,
        )
        if np.ma.isMaskedArray(arr) and np.any(arr.mask):
            continue
        q11, q21 = float(arr[0, 0]), float(arr[0, 1])
        q12, q22 = float(arr[1, 0]), float(arr[1, 1])
        value = (
            (1.0 - dx) * (1.0 - dy) * q11
            + dx * (1.0 - dy) * q21
            + (1.0 - dx) * dy * q12
            + dx * dy * q22
        )
        if np.isfinite(value) and CHM_MIN_VALID_VALUE_M <= value <= CHM_MAX_VALID_VALUE_M:
            samples[i] = value
    return samples


def close_chm():
    try:
        chm_src.close()
    except Exception:
        pass


# --- Real GEDI data ---
gedi_gdf = gedi_gdf_valid

# The notebook normally adds these two columns when it maps real GEDI
# footprints to the dense calibration pool. A later notebook cell can replace
# `gedi_gdf_valid` and thereby drop the temporary mapping columns, so rebuild
# them here when necessary. This uses the same nearest-neighbour rule and
# tolerance as the original GEDI-preparation cell.
if "snap_cal_idx" not in gedi_gdf.columns:
    gedi_gdf = gedi_gdf.copy()
    candidate_coordinates = np.column_stack(
        [gedi_gdf.geometry.x.to_numpy(), gedi_gdf.geometry.y.to_numpy()]
    ).astype(float)
    calibration_tree_for_snap = cKDTree(calibration_coordinates)
    snap_distance_m, snap_cal_idx = calibration_tree_for_snap.query(
        candidate_coordinates, k=1
    )
    if len(calibration_coordinates) < 2:
        chm_src.close()
        raise ValueError(
            "At least two calibration coordinates are required to rebuild "
            "the real-GEDI calibration mapping."
        )
    calibration_neighbours, _ = calibration_tree_for_snap.query(
        calibration_coordinates, k=2
    )
    native_calibration_spacing_m = float(
        np.median(calibration_neighbours[:, 1])
    )
    snap_tolerance_m = max(2.5 * native_calibration_spacing_m, 25.0)
    valid_snap = np.isfinite(snap_distance_m) & (
        snap_distance_m <= snap_tolerance_m
    )
    if not np.any(valid_snap):
        chm_src.close()
        raise ValueError(
            "No real GEDI footprints could be matched to the calibration "
            f"pool within {snap_tolerance_m:.1f} m. Confirm that "
            "gedi_gdf_valid and cal_coords use the same projected CRS."
        )
    omitted_snap_count = int((~valid_snap).sum())
    gedi_gdf = gedi_gdf.loc[valid_snap].copy()
    gedi_gdf["snap_distance_m"] = snap_distance_m[valid_snap]
    gedi_gdf["snap_cal_idx"] = snap_cal_idx[valid_snap].astype(int)
    print(
        "Rebuilt missing real-GEDI calibration mapping: "
        f"{len(gedi_gdf):,} matched, {omitted_snap_count:,} omitted "
        f"(tolerance {snap_tolerance_m:.1f} m)."
    )

gedi_reported_coords = np.column_stack(
    [gedi_gdf.geometry.x.values, gedi_gdf.geometry.y.values]
).astype(float)

# Calibration pool indices for each real GEDI point
gedi_cal_indices = gedi_gdf["snap_cal_idx"].values.astype(int)
n_real_gedi = len(gedi_gdf)

# Sample the CHM at the reported real-GEDI coordinates once. These values
# define the 0 m response field for the paired experiment.
gedi_chm_response_m = sample_chm_at_coordinates(gedi_reported_coords)
chm_valid_mask = np.isfinite(gedi_chm_response_m)

print(f"Real GEDI land points: {n_real_gedi}")
print(f"Dense calibration pool: {n_dense:,}")
print(f"Fixed test set: {n_test:,}")
print(f"CHM response at reported GEDI locations (m): "
      f"[{np.nanmin(gedi_chm_response_m):.1f}, {np.nanmax(gedi_chm_response_m):.1f}], "
      f"median {np.nanmedian(gedi_chm_response_m):.1f}; "
      f"valid={chm_valid_mask.mean():.1%}")
if "rh98_m" in gedi_gdf.columns:
    gedi_response_m_diagnostic = gedi_gdf["rh98_m"].to_numpy(dtype=float)
    diagnostic_valid = np.isfinite(gedi_response_m_diagnostic) & chm_valid_mask
    if diagnostic_valid.any():
        print(
            "Diagnostic only: mean CHM - GEDI rh98 difference at reported "
            f"locations = {np.mean(gedi_chm_response_m[diagnostic_valid] - gedi_response_m_diagnostic[diagnostic_valid]):.2f} m"
        )

# --- Preserve the original GEDI observation order ---
# No track inference, K-means clustering, sorting, or reordering is performed.
# Each row in gedi_gdf_valid remains the same GEDI observation throughout the
# simulation. Because no inferred track structure is used, geolocation error is
# generated independently for each original GEDI observation.
print("GEDI observation order preserved; no track clustering or reordering is used.")

# --- Domain and water checks ---
if not isinstance(data_model, pd.DataFrame):
    raise TypeError("data_model must be a pandas DataFrame.")

domain_coordinates = data_model[["x", "y"]].to_numpy(dtype=float)
domain_tree = cKDTree(domain_coordinates)
calibration_tree = cKDTree(calibration_coordinates)

# Water mask
domain_water_mask = np.zeros(len(data_model), dtype=bool)
if "open_water" in data_model.columns:
    numeric = pd.to_numeric(data_model["open_water"], errors="coerce")
    if numeric.notna().all():
        domain_water_mask |= (numeric != 0).to_numpy()
    else:
        domain_water_mask |= data_model["open_water"].astype("string") \
            .str.strip().str.lower().isin({"true", "t", "yes", "y", "1", "water"}).to_numpy()
if "DW_dominant_class" in data_model.columns:
    dw_numeric = pd.to_numeric(data_model["DW_dominant_class"], errors="coerce")
    if dw_numeric.notna().all():
        domain_water_mask |= (dw_numeric == 0).to_numpy()

# Raster spacing
domain_nearest_distances, _ = domain_tree.query(domain_coordinates, k=2)
domain_spacing_m = float(np.median(domain_nearest_distances[:, 1]))
domain_cell_match_tolerance_m = (
    np.sqrt(2.0) * domain_spacing_m / 2.0 + max(1e-6, domain_spacing_m * 1e-6)
)
domain_bounds = np.array([
    [domain_coordinates[:, 0].min() - domain_spacing_m / 2,
     domain_coordinates[:, 0].max() + domain_spacing_m / 2],
    [domain_coordinates[:, 1].min() - domain_spacing_m / 2,
     domain_coordinates[:, 1].max() + domain_spacing_m / 2],
])

# Calibration matching tolerance
nearest_distances, _ = calibration_tree.query(calibration_coordinates, k=2)
native_spacing_m = float(np.median(nearest_distances[:, 1]))
location_match_tolerance_m = max(2.5 * native_spacing_m, 25.0)

# --- Test regions ---
region_origin = tuple(test_coordinates.min(axis=0))
region_labels = make_spatial_grid_regions(
    test_coordinates,
    cell_size=REGION_CELL_SIZE_M,
    origin=region_origin,
)


# %% 3. Displacement and classification helpers

def generate_observation_displacements(n_observations, sigma_m, rng):
    """Generate one independent 2-D geolocation displacement per observation.

    The observation order is unchanged. The displacement is a 2D Gaussian
    (GEDI specification: 0 m mean, 10 m SD): dx, dy ~ N(0, sigma^2),
    drawn independently for each observation.
    """
    if sigma_m == 0.0:
        return np.zeros((n_observations, 2), dtype=float), np.zeros(n_observations)
    shifts = rng.normal(0.0, sigma_m, size=(n_observations, 2))
    magnitudes = np.hypot(shifts[:, 0], shifts[:, 1])
    return shifts, magnitudes


def classify_displaced_locations(actual_continuous):
    """Classify displaced points as land, water, outside, or no-match."""
    actual = np.asarray(actual_continuous, dtype=float)

    inside = (
        (actual[:, 0] >= domain_bounds[0, 0])
        & (actual[:, 0] <= domain_bounds[0, 1])
        & (actual[:, 1] >= domain_bounds[1, 0])
        & (actual[:, 1] <= domain_bounds[1, 1])
    )
    raster_dist, raster_idx = domain_tree.query(actual, k=1)
    raster_idx = raster_idx.astype(int)
    matches_raster = inside & (raster_dist <= domain_cell_match_tolerance_m)
    outside_domain = ~matches_raster
    over_water = matches_raster & domain_water_mask[raster_idx]
    valid_land = matches_raster & ~domain_water_mask[raster_idx]

    cal_dist, cal_idx = calibration_tree.query(actual, k=1)
    cal_idx = cal_idx.astype(int)
    no_cal_match = valid_land & (cal_dist > location_match_tolerance_m)
    valid_for_analysis = valid_land & ~no_cal_match

    return {
        "raster_indices": raster_idx,
        "raster_match_distance": raster_dist,
        "calibration_indices": cal_idx,
        "calibration_match_distance": cal_dist,
        "outside_domain": outside_domain,
        "over_water": over_water,
        "no_calibration_match": no_cal_match,
        "valid_for_analysis": valid_for_analysis,
    }


# %% 4. Paired geolocation realization

def prepare_real_gedi_realization(error_rng):
    """Create one paired 0 m vs 10 m realization for the fixed real GEDI layout.

    The reported GEDI points are fixed. If a 10 m displacement moves a point
    outside the raster, over water, or beyond the calibration matching
    tolerance, that point is removed from both sides of the pair.
    """
    reported_coords = gedi_reported_coords
    reported_indices = gedi_cal_indices  # calibration pool index for each GEDI point
    n_reported = n_real_gedi

    # Simulate 10 m displacement independently for each original GEDI row.
    # No observation is sorted, clustered, or reassigned.
    point_shifts, magnitudes = generate_observation_displacements(
        n_reported, 10.0, error_rng
    )
    actual_continuous = reported_coords + point_shifts
    classification = classify_displaced_locations(actual_continuous)
    displaced_chm_response = sample_chm_at_coordinates(actual_continuous)
    classification["chm_invalid"] = ~np.isfinite(displaced_chm_response)
    classification["valid_for_analysis"] &= ~classification["chm_invalid"]

    # The reported coordinate must also have a valid CHM response. This is
    # fixed across realizations so the paired experiment has a common target
    # population.
    classification["reported_chm_invalid"] = ~chm_valid_mask
    classification["valid_for_analysis"] &= ~classification["reported_chm_invalid"]

    paired_valid = classification["valid_for_analysis"]
    valid_positions = np.flatnonzero(paired_valid)
    minimum_required = max(20, int(np.ceil(1.0 / alpha_value)))
    if len(valid_positions) < minimum_required:
        raise ValueError(
            f"Only {len(valid_positions)} of {n_reported} reported GEDI shots "
            f"remain valid (minimum required: {minimum_required})."
        )

    paired_indices = reported_indices[valid_positions]
    paired_coords = reported_coords[valid_positions]
    # Shifted (10 m) scenario
    shifted = {
        "actual_coordinates": actual_continuous[valid_positions],
        "raster_indices": classification["raster_indices"][valid_positions],
        "raster_match_distance": classification["raster_match_distance"][valid_positions],
        "calibration_indices": classification["calibration_indices"][valid_positions],
        "calibration_match_distance": classification["calibration_match_distance"][valid_positions],
        "outside_domain": classification["outside_domain"][valid_positions],
        "over_water": classification["over_water"][valid_positions],
        "no_calibration_match": classification["no_calibration_match"][valid_positions],
        "chm_invalid": classification["chm_invalid"][valid_positions],
        "reported_chm_invalid": classification["reported_chm_invalid"][valid_positions],
        "valid_for_analysis": classification["valid_for_analysis"][valid_positions],
    }
    shifted["observation_shifts"] = point_shifts[valid_positions]
    shifted["observation_magnitudes"] = magnitudes[valid_positions]

    # Baseline (0 m) scenario
    baseline = {
        "actual_coordinates": paired_coords.copy(),
        "raster_indices": np.full(len(valid_positions), -1, dtype=int),
        "raster_match_distance": np.zeros(len(valid_positions)),
        "calibration_indices": paired_indices.copy(),
        "calibration_match_distance": np.zeros(len(valid_positions)),
        "outside_domain": np.zeros(len(valid_positions), dtype=bool),
        "over_water": np.zeros(len(valid_positions), dtype=bool),
        "no_calibration_match": np.zeros(len(valid_positions), dtype=bool),
        "valid_for_analysis": np.ones(len(valid_positions), dtype=bool),
        "observation_shifts": np.zeros((len(valid_positions), 2)),
        "observation_magnitudes": np.zeros(len(valid_positions)),
    }

    design = {
        "indices": paired_indices.astype(int),
        "n_reported_calibration": int(n_reported),
        "n_paired": int(len(valid_positions)),
        "n_displaced_outside_domain": int(classification["outside_domain"].sum()),
        "n_displaced_over_water": int(classification["over_water"].sum()),
        "n_displaced_no_cal_match": int(classification["no_calibration_match"].sum()),
        "n_displaced_chm_invalid": int(classification["chm_invalid"].sum()),
        "n_reported_chm_invalid": int(classification["reported_chm_invalid"].sum()),
    }

    diagnostics = {
        "n_candidates_before_displacement": int(n_reported),
        "n_displaced_outside_domain": int(classification["outside_domain"].sum()),
        "n_displaced_over_water": int(classification["over_water"].sum()),
        "n_displaced_without_calibration_match": int(
            classification["no_calibration_match"].sum()
        ),
        "n_displaced_chm_invalid": int(classification["chm_invalid"].sum()),
        "n_reported_chm_invalid": int(classification["reported_chm_invalid"].sum()),
        "n_valid_after_displacement": int(paired_valid.sum()),
        "fraction_invalid_after_displacement": float(1.0 - paired_valid.mean()),
        "n_valid_in_all_paired_scenarios": int(len(valid_positions)),
        "n_selected_paired_footprints": int(len(valid_positions)),
    }

    # Original GEDI row indices for the paired subset. These retain the
    # original ordering and provide the identity used by all pointwise maps.
    paired_gedi_indices = valid_positions.astype(int)

    return design, {0.0: baseline, 10.0: shifted}, diagnostics, paired_coords, paired_gedi_indices


# %% 5. Score construction and CQR evaluation

def construct_misregistered_scores(reported_indices, prepared_simulation, gedi_point_indices):
    """Construct paired conformity scores using the underlying CHM raster.

    The prediction interval remains tied to the *reported* coordinate. The
    response is sampled from the CHM at that coordinate in the 0 m scenario
    and at the displaced coordinate in the geolocation-error scenario. This
    directly represents a spatial response field under coordinate error.
    """
    reported_coordinates = gedi_reported_coords[gedi_point_indices]
    nominal_response = sample_chm_at_coordinates(reported_coordinates)

    reported_lower = calibration_lower[reported_indices]
    reported_upper = calibration_upper[reported_indices]

    actual_coordinates = prepared_simulation["actual_coordinates"]
    misregistered_response = sample_chm_at_coordinates(actual_coordinates)

    nominal_scores = np.maximum(
        reported_lower - nominal_response,
        nominal_response - reported_upper,
    )
    misregistered_scores = np.maximum(
        reported_lower - misregistered_response,
        misregistered_response - reported_upper,
    )

    return {
        "scores_nominal": nominal_scores,
        "scores_misregistered": misregistered_scores,
        "nominal_response": nominal_response,
        "misregistered_response": misregistered_response,
        "actual_coordinates": actual_coordinates,
        "match_distance": prepared_simulation["calibration_match_distance"],
        "raster_match_distance": np.zeros(len(actual_coordinates), dtype=float),
        "observation_shifts": prepared_simulation["observation_shifts"],
        "observation_magnitudes": prepared_simulation["observation_magnitudes"],
    }

def build_distance_cqr_result(cal_scores, cal_coords, bandwidth_m, max_dist_m):
    return distance_local_cqr(
        scores=cal_scores,
        cal_coords=cal_coords,
        test_coords=test_coordinates,
        lower_test=test_lower,
        upper_test=test_upper,
        alpha=alpha_value,
        bandwidth=float(bandwidth_m),
        maximum_distance=float(max_dist_m),
        test_weight=1.0,
    )


def regional_diagnostics(lower, upper):
    available = np.isfinite(lower) & np.isfinite(upper) & (lower <= upper)
    covered = available & (test_response >= lower) & (test_response <= upper)
    absolute_errors, coverages = [], []
    for region_name in np.unique(region_labels):
        region_mask = region_labels == region_name
        region_available = region_mask & available
        if region_mask.sum() < MINIMUM_REGION_TEST_COUNT:
            continue
        if region_available.sum() < MINIMUM_REGION_AVAILABLE_COUNT:
            continue
        coverage = float(covered[region_available].mean())
        coverages.append(coverage)
        absolute_errors.append(abs(coverage - target_coverage))
    if not coverages:
        return np.nan, np.nan, 0
    return float(np.mean(absolute_errors)), float(np.min(coverages)), int(len(coverages))


def pointwise_result_metrics(result):
    lower = np.asarray(result["lo"], dtype=float).reshape(-1)
    upper = np.asarray(result["hi"], dtype=float).reshape(-1)
    available = np.isfinite(lower) & np.isfinite(upper) & (lower <= upper)
    covered = available & (test_response >= lower) & (test_response <= upper)
    width = np.full(n_test, np.nan, dtype=float)
    interval_score = np.full(n_test, np.nan, dtype=float)
    width[available] = upper[available] - lower[available]
    interval_score[available] = pointwise_interval_score(
        test_response[available], lower[available], upper[available], alpha_value
    )
    return {"available": available, "covered": covered,
            "width": width, "interval_score": interval_score}


# %% 6. Main experiment loop

result_rows = []
footprint_effect_frames = []
experiment_start = time.perf_counter()

# Pointwise accumulators
pointwise_available_sum = np.zeros((len(geolocation_levels), 1, n_test), dtype=np.uint32)
pointwise_covered_sum = np.zeros_like(pointwise_available_sum)
pointwise_width_sum = np.zeros(pointwise_available_sum.shape, dtype=np.float64)
pointwise_interval_score_sum = np.zeros_like(pointwise_width_sum)
pointwise_pair_available_count = np.zeros((1, n_test), dtype=np.uint32)
pointwise_change_metric_names = (
    "coverage_probability", "interval_width_m", "interval_score"
)
pointwise_paired_change_sum = np.zeros(
    (1, len(pointwise_change_metric_names), n_test), dtype=np.float64
)
pointwise_paired_change_sumsq = np.zeros_like(pointwise_paired_change_sum)
pointwise_paired_absolute_change_sum = np.zeros_like(pointwise_paired_change_sum)
pointwise_coverage_loss_count = np.zeros((1, n_test), dtype=np.uint32)
pointwise_coverage_flip_count = np.zeros((1, n_test), dtype=np.uint32)

# Per-realization final-output samples at each test location. These are used
# for the requested local 5th-95th range and SD maps.
final_width_samples_10m = np.full((N_GEOLOCATION_REALIZATIONS, n_test), np.nan, dtype=np.float32)

# Layout-balanced final outputs
final_output_metric_names = ("interval_width_m", "interval_score")
final_output_quantile_levels = np.asarray(FINAL_OUTPUT_QUANTILES, dtype=float)
final_output_layout_sum = np.zeros(
    (1, len(final_output_metric_names), len(FINAL_OUTPUT_QUANTILES), n_test),
    dtype=np.float64,
)
final_output_layout_count = np.zeros(
    (1, len(final_output_metric_names), n_test), dtype=np.uint16
)

# Retain the paired changes across realizations so that the pointwise upper
# tail is computed from the actual distribution at each test location. The
# previous adverse-tail arrays were initialized but never populated.
paired_width_change_samples = np.full(
    (N_GEOLOCATION_REALIZATIONS, n_test), np.nan, dtype=np.float32
)
paired_interval_score_change_samples = np.full_like(
    paired_width_change_samples, np.nan
)
minimum_adverse_shifts = int(
    np.ceil(MINIMUM_ADVERSE_SHIFT_FRACTION * N_GEOLOCATION_REALIZATIONS)
)
n_paired_evaluations = N_GEOLOCATION_REALIZATIONS

print("\nExperiment 4: real GEDI footprints with geolocation error")
print("=" * 50)
print(f"Real GEDI points:       {n_real_gedi}")
print(f"Geolocation realizations: {N_GEOLOCATION_REALIZATIONS}")
print(f"Geolocation levels:     {geolocation_levels} m")
print(f"Target coverage:        {target_coverage:.3f}")
print("SLCQR bandwidths:       "
      + ", ".join(f"{c['bandwidth_m']:.1f} m ({c['multiplier']:g}x)"
                  for c in bandwidth_configurations))
print(f"Raster cell size:       {domain_spacing_m:.1f} m")
print(f"Calibration tolerance:  {location_match_tolerance_m:.1f} m")
print()

for geo_realization in range(N_GEOLOCATION_REALIZATIONS):
    realization_started = time.perf_counter()
    error_rng = np.random.default_rng(
        RANDOM_SEED + 10_000_000 + geo_realization
    )

    design, prepared_sims, diagnostics, paired_coords, paired_gedi_indices = prepare_real_gedi_realization(error_rng)
    reported_indices = design["indices"]

    paired_pointwise_baseline = {}

    for level_index, sigma_m in enumerate(geolocation_levels):
        simulation = construct_misregistered_scores(
            reported_indices, prepared_sims[sigma_m], paired_gedi_indices
        )

        # Select the appropriate scores based on geolocation level
        if sigma_m == 0.0:
            scores_to_use = simulation["scores_nominal"]
            response_to_use = simulation["nominal_response"]
        else:
            scores_to_use = simulation["scores_misregistered"]
            response_to_use = simulation["misregistered_response"]

        # Footprint-level effect frame (10 m only)
        if sigma_m == 10.0:
            score_change = (
                simulation["scores_misregistered"]
                - simulation["scores_nominal"]
            )
            response_change = (
                simulation["misregistered_response"]
                - simulation["nominal_response"]
            )
            footprint_effect_frames.append(
                pd.DataFrame({
                    "geolocation_realization": int(geo_realization),
                    "reported_calibration_index": reported_indices,
                    "reported_x": paired_coords[:, 0],
                    "reported_y": paired_coords[:, 1],
                    "actual_x": simulation["actual_coordinates"][:, 0],
                    "actual_y": simulation["actual_coordinates"][:, 1],
                    "nominal_response_m": simulation["nominal_response"],
                    "misregistered_response_m": simulation["misregistered_response"],
                    "signed_response_change_m": response_change,
                    "nominal_score": simulation["scores_nominal"],
                    "misregistered_score": simulation["scores_misregistered"],
                    "signed_score_change": score_change,
                })
            )

        # Evaluate at each bandwidth
        for bandwidth_configuration in bandwidth_configurations:
            mult = bandwidth_configuration["multiplier"]
            bw_m = bandwidth_configuration["bandwidth_m"]
            max_d_m = bandwidth_configuration["maximum_distance_m"]

            distance_result = build_distance_cqr_result(
                scores_to_use,
                simulation["actual_coordinates"] if sigma_m > 0 else paired_coords,
                bw_m,
                max_d_m,
            )

            lower = np.asarray(distance_result["lo"], dtype=float).reshape(-1)
            upper = np.asarray(distance_result["hi"], dtype=float).reshape(-1)
            ess = np.asarray(distance_result["ess"], dtype=float).reshape(-1)
            neighbours = np.asarray(
                distance_result["n_within_range"], dtype=float
            ).reshape(-1)

            available = (
                np.isfinite(lower) & np.isfinite(upper) & (lower <= upper)
            )
            covered = available & (test_response >= lower) & (test_response <= upper)
            n_available = int(available.sum())

            if n_available:
                coverage = float(covered[available].mean())
                mean_width = float(np.mean(upper[available] - lower[available]))
                interval_score = float(np.mean(
                    pointwise_interval_score(
                        test_response[available],
                        lower[available], upper[available], alpha_value,
                    )
                ))
                mean_qhat = float(np.mean(
                    np.asarray(distance_result["qhat"])[available]
                ))
            else:
                coverage = np.nan
                mean_width = np.nan
                interval_score = np.nan
                mean_qhat = np.nan

            reg_err, worst_cov, n_regions = regional_diagnostics(lower, upper)
            finite_ess = ess[np.isfinite(ess)]
            finite_neighbours = neighbours[np.isfinite(neighbours)]
            score_change = (
                simulation["scores_misregistered"]
                - simulation["scores_nominal"]
            ) if sigma_m > 0 else np.zeros(len(scores_to_use))
            response_change = (
                simulation["misregistered_response"]
                - simulation["nominal_response"]
            ) if sigma_m > 0 else np.zeros(len(scores_to_use))

            result_rows.append({
                "geolocation_realization": int(geo_realization),
                "n_calibration": int(len(scores_to_use)),
                "geolocation_sigma_m": float(sigma_m),
                "method": "SLCQR",
                "bandwidth_multiplier": float(mult),
                "bandwidth_m": float(bw_m),
                "maximum_distance_m": float(max_d_m),
                "n_paired": int(design["n_paired"]),
                "availability": n_available / n_test,
                "coverage": coverage,
                "operational_success": float(covered.mean()),
                "mean_width": mean_width,
                "interval_score": interval_score,
                "mean_conformal_correction": mean_qhat,
                "mean_absolute_regional_error": reg_err,
                "worst_region_coverage": worst_cov,
                "n_evaluated_regions": int(n_regions),
                "median_local_ess": (
                    float(np.median(finite_ess)) if len(finite_ess) else np.nan
                ),
                "mean_realized_geolocation_error_m": float(
                    np.mean(simulation["observation_magnitudes"])
                ),
                "maximum_realized_geolocation_error_m": float(
                    np.max(simulation["observation_magnitudes"])
                ),
                "mean_absolute_response_change_m": float(
                    np.mean(np.abs(response_change))
                ),
                "mean_score_change": float(np.mean(score_change)),
                "fraction_scores_increased": float(
                    np.mean(score_change > SCORE_CHANGE_TOLERANCE)
                ),
            })

            # Pointwise accumulation at reference bandwidth
            if np.isclose(mult, 1.0):
                distance_pointwise = pointwise_result_metrics(distance_result)
                distance_available = distance_pointwise["available"]
                distance_covered = distance_pointwise["covered"]

                pointwise_available_sum[level_index, 0] += (
                    distance_available.astype(np.uint32)
                )
                pointwise_covered_sum[level_index, 0] += (
                    distance_covered.astype(np.uint32)
                )
                pointwise_width_sum[level_index, 0] += np.nan_to_num(
                    distance_pointwise["width"], nan=0.0
                )
                pointwise_interval_score_sum[level_index, 0] += np.nan_to_num(
                    distance_pointwise["interval_score"], nan=0.0
                )

                if np.isclose(sigma_m, 0.0):
                    paired_pointwise_baseline = distance_pointwise
                elif np.isclose(sigma_m, 10.0):
                    # Paired change: 10 m minus 0 m
                    paired_available = (
                        paired_pointwise_baseline["available"]
                        & distance_pointwise["available"]
                    )
                    if np.any(paired_available):
                        pointwise_pair_available_count[0, paired_available] += 1
                        diffs = (
                            distance_pointwise["covered"].astype(float)
                            - paired_pointwise_baseline["covered"].astype(float),
                            distance_pointwise["width"]
                            - paired_pointwise_baseline["width"],
                            distance_pointwise["interval_score"]
                            - paired_pointwise_baseline["interval_score"],
                        )
                        for metric_idx, diff in enumerate(diffs):
                            values = diff[paired_available]
                            pointwise_paired_change_sum[0, metric_idx, paired_available] += values
                            pointwise_paired_change_sumsq[0, metric_idx, paired_available] += values**2
                            pointwise_paired_absolute_change_sum[0, metric_idx, paired_available] += np.abs(values)

                        paired_width_change_samples[
                            geo_realization, paired_available
                        ] = diffs[1][paired_available]
                        paired_interval_score_change_samples[
                            geo_realization, paired_available
                        ] = diffs[2][paired_available]

                        coverage_loss = (
                            paired_pointwise_baseline["covered"]
                            & ~distance_pointwise["covered"]
                            & paired_available
                        )
                        coverage_flip = (
                            paired_pointwise_baseline["covered"]
                            != distance_pointwise["covered"]
                        ) & paired_available
                        pointwise_coverage_loss_count[0, coverage_loss] += 1
                        pointwise_coverage_flip_count[0, coverage_flip] += 1

                    # Store the reference-bandwidth 10 m interval width at every
                    # test location for local SD and 5th-95th range maps.
                    if np.isclose(mult, 1.0):
                        final_width_samples_10m[geo_realization, :] = distance_pointwise["width"]

                    # Final output (layout-balanced, but here each realization
                    # is its own "layout" since the GEDI layout is fixed)
                    for metric_idx, metric_val in enumerate(
                        (distance_pointwise["width"],
                         distance_pointwise["interval_score"])
                    ):
                        finite = np.isfinite(metric_val)
                        if np.any(finite):
                            quantile_vals = np.nanquantile(
                                metric_val[finite], final_output_quantile_levels
                            )
                            for q_idx, q_val in enumerate(quantile_vals):
                                final_output_layout_sum[0, metric_idx, q_idx, finite] += q_val
                            final_output_layout_count[0, metric_idx, finite] += 1

    elapsed = time.perf_counter() - realization_started
    if (geo_realization + 1) % 10 == 0 or geo_realization == 0:
        print(
            f"  realization={geo_realization + 1:>3}/{N_GEOLOCATION_REALIZATIONS} | "
            f"paired_n={design['n_paired']:>3} | {elapsed:5.1f} s"
        )

# %% 7. Table 4 and pointwise summaries

results = pd.DataFrame(result_rows)
results_path = OUTPUT_DIRECTORY / "results.csv"
results.to_csv(results_path, index=False)


PAIRED_METRICS = (
    "n_calibration", "availability", "coverage", "operational_success",
    "mean_width", "interval_score",
)

# Paired effect: 10 m minus 0 m at the reference bandwidth (b = h_geo)
ref_bw = results[
    (results["bandwidth_multiplier"] == 1.0)
    & (results["geolocation_sigma_m"].isin(geolocation_levels))
]

paired_effect_rows = []
for metric in PAIRED_METRICS:
    if metric in ref_bw.columns:
        values_0 = ref_bw.loc[ref_bw["geolocation_sigma_m"] == 0.0, metric].values
        values_10 = ref_bw.loc[ref_bw["geolocation_sigma_m"] == 10.0, metric].values
        n_pairs = min(len(values_0), len(values_10))
        if n_pairs > 0:
            paired_diff = values_10[:n_pairs] - values_0[:n_pairs]
            # Percentile bootstrap of the mean paired change across realizations.
            boot_rng = np.random.default_rng(RANDOM_SEED)
            boot_means = np.array([
                np.mean(boot_rng.choice(paired_diff, size=n_pairs, replace=True))
                for _ in range(BOOTSTRAP_N_RESAMPLES)
            ])
            tail = (1.0 - BOOTSTRAP_CONFIDENCE_LEVEL) / 2.0
            ci_lower = float(np.quantile(boot_means, tail))
            ci_upper = float(np.quantile(boot_means, 1.0 - tail))
            paired_effect_rows.append({
                "metric": metric,
                "value_0m_mean": float(np.mean(values_0)),
                "value_0m_std": float(np.std(values_0, ddof=1)),
                "value_10m_mean": float(np.mean(values_10)),
                "value_10m_std": float(np.std(values_10, ddof=1)),
                "paired_difference_mean": float(np.mean(paired_diff)),
                "paired_difference_std": float(np.std(paired_diff, ddof=1)),
                "paired_difference_ci_lower": ci_lower,
                "paired_difference_ci_upper": ci_upper,
                "n_pairs": int(n_pairs),
            })


table4 = pd.DataFrame(paired_effect_rows)
table4.to_csv(OUTPUT_DIRECTORY / "table4.csv", index=False)

# Pointwise summaries
pointwise_paired_change_mean = np.divide(
    pointwise_paired_change_sum,
    pointwise_pair_available_count[:, None, :],
    out=np.full_like(pointwise_paired_change_sum, np.nan),
    where=pointwise_pair_available_count[:, None, :] > 0,
)
pointwise_paired_change_sd = np.sqrt(np.maximum(
    np.divide(
        pointwise_paired_change_sumsq
        - np.divide(
            pointwise_paired_change_sum**2,
            pointwise_pair_available_count[:, None, :],
            out=np.zeros_like(pointwise_paired_change_sum),
            where=pointwise_pair_available_count[:, None, :] > 0,
        ),
        pointwise_pair_available_count[:, None, :] - 1,
        out=np.full_like(pointwise_paired_change_sum, np.nan),
        where=pointwise_pair_available_count[:, None, :] > 1,
    ),
    0.0,
))
pointwise_paired_abs_change_mean = np.divide(
    pointwise_paired_absolute_change_sum,
    pointwise_pair_available_count[:, None, :],
    out=np.full_like(pointwise_paired_absolute_change_sum, np.nan),
    where=pointwise_pair_available_count[:, None, :] > 0,
)
pointwise_coverage_loss_freq = np.divide(
    pointwise_coverage_loss_count,
    pointwise_pair_available_count,
    out=np.full((1, n_test), np.nan, dtype=float),
    where=pointwise_pair_available_count > 0,
)
pointwise_coverage_freq = np.divide(
    pointwise_covered_sum,
    pointwise_available_sum,
    out=np.full(pointwise_available_sum.shape, np.nan),
    where=pointwise_available_sum > 0,
)
pointwise_mean_width = np.divide(
    pointwise_width_sum,
    pointwise_available_sum,
    out=np.full(pointwise_available_sum.shape, np.nan),
    where=pointwise_available_sum > 0,
)
pointwise_mean_interval_score = np.divide(
    pointwise_interval_score_sum,
    pointwise_available_sum,
    out=np.full(pointwise_available_sum.shape, np.nan),
    where=pointwise_available_sum > 0,
)

# Pointwise adverse-tail changes for the fixed real-GEDI layout. A location
# contributes only when it has paired intervals in at least the requested
# fraction of realizations.
adverse_pair_count = pointwise_pair_available_count[0].copy()
adverse_pair_support = adverse_pair_count >= minimum_adverse_shifts
pointwise_width_change_p90 = np.full(n_test, np.nan, dtype=float)
pointwise_interval_score_change_p90 = np.full(n_test, np.nan, dtype=float)
if np.any(adverse_pair_support):
    pointwise_width_change_p90[adverse_pair_support] = np.nanquantile(
        paired_width_change_samples[:, adverse_pair_support],
        ADVERSE_TAIL_QUANTILE,
        axis=0,
    )
    pointwise_interval_score_change_p90[adverse_pair_support] = np.nanquantile(
        paired_interval_score_change_samples[:, adverse_pair_support],
        ADVERSE_TAIL_QUANTILE,
        axis=0,
    )

# Save pointwise results
pointwise_path = OUTPUT_DIRECTORY / "pointwise_results.npz"
np.savez_compressed(
    pointwise_path,
    test_coordinates=test_coordinates,
    geolocation_sigma_levels_m=np.asarray(geolocation_levels),
    n_geolocation_realizations=np.asarray(N_GEOLOCATION_REALIZATIONS),
    n_paired_evaluations=np.asarray(n_paired_evaluations),
    reference_bandwidth_m=np.asarray(calibration_bandwidth_m),
    target_coverage=np.asarray(target_coverage),
    available_sum=pointwise_available_sum,
    covered_sum=pointwise_covered_sum,
    coverage_frequency=pointwise_coverage_freq,
    mean_interval_width_m=pointwise_mean_width,
    mean_interval_score=pointwise_mean_interval_score,
    paired_change_metric_names=np.asarray(pointwise_change_metric_names, dtype="U"),
    paired_available_count=pointwise_pair_available_count,
    paired_change_mean=pointwise_paired_change_mean,
    paired_change_sd=pointwise_paired_change_sd,
    paired_absolute_change_mean=pointwise_paired_abs_change_mean,
    coverage_loss_frequency=pointwise_coverage_loss_freq,
    coverage_flip_frequency=np.divide(
        pointwise_coverage_flip_count,
        pointwise_pair_available_count,
        out=np.full((1, n_test), np.nan, dtype=float),
        where=pointwise_pair_available_count > 0,
    ),
    adverse_pair_count=adverse_pair_count,
    paired_width_change_p90_m=pointwise_width_change_p90,
    paired_interval_score_change_p90=pointwise_interval_score_change_p90,
    final_width_samples_10m=final_width_samples_10m,
    final_output_metric_names=np.asarray(final_output_metric_names, dtype="U"),
    final_output_quantile_levels=final_output_quantile_levels,
    final_output_layout_count=final_output_layout_count,
    final_output_layout_balanced_quantiles=np.divide(
        final_output_layout_sum,
        final_output_layout_count[:, :, None, :],
        out=np.full_like(final_output_layout_sum, np.nan),
        where=final_output_layout_count[:, :, None, :] > 0,
    ),
)

# Footprint-level effects
if footprint_effect_frames:
    footprint_effects = pd.concat(footprint_effect_frames, ignore_index=True)
    footprint_effects_path = OUTPUT_DIRECTORY / "footprint_effects.csv.gz"
    footprint_effects.to_csv(footprint_effects_path, index=False, compression="gzip")


# %% 8. Console summary

print("\nTable 4 (SLCQR, b = h_geo): no error, with error, paired change [95% CI]")
for _, row in table4.iterrows():
    scale = 100.0 if row.metric in ("availability", "coverage", "operational_success") else 1.0
    print(f"{row.metric:<20} {scale * row.value_0m_mean:8.2f} {scale * row.value_10m_mean:8.2f} "
          f"{scale * row.paired_difference_mean:+7.2f} "
          f"[{scale * row.paired_difference_ci_lower:.2f}, {scale * row.paired_difference_ci_upper:.2f}]")
print(f"Completed in {(time.perf_counter() - experiment_start) / 60.0:.1f} min.")

close_chm()

