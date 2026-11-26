"""Experiment 3: geolocation error along GEDI-like tracks.

How does GEDI-like geolocation error affect SLCQR when a calibration point
takes its canopy height from its displaced location but is still paired with
the model prediction at its reported location (Section 3.4.3 of the paper)?

Ten one-pass GEDI-like layouts of n = 400 reported footprints are drawn with
the same seeds as the GEDI-like design of Experiment 2. Each layout is
evaluated under 100 track-level geolocation-error realizations (dx, dy ~
N(0, 10^2) m, one shift per track). For every realization, the 0 m and 10 m
scenarios use the same footprints that stay valid after displacement, so each
pair compares the same footprints. SLCQR is evaluated at 0.5, 1 and 2 times
the reference bandwidth b = h_geo; the paper reports b = h_geo.

Run from reproduce_paper.ipynb (``%run -i code/exp3.py``) after the cells that
define: data_model, scores, cal_coords, test_coords, y_cal_np,
lower_quantile_cal, upper_quantile_cal, y_test_np, lower_quantile_te,
upper_quantile_te, h_geo, effective_range, alpha.

Outputs (results/exp3/)
    results.csv            one row per layout, realization, error level and
                           bandwidth (used to pick the example realization of
                           Figures 4 and 10)
    footprint_effects.csv.gz  reported and displaced location, response and
                           score of every footprint (Figures 4 and 10)
    pointwise_results.npz  per test location summaries (Figures 11, 12, 13)
    table3.csv             Table 3: means without and with geolocation error,
                           paired change and hierarchical-bootstrap 95% CI
    mechanism_summary.csv  footprint-level effect, e.g. the share of displaced
                           footprints that received a new canopy height
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "./code")
from gedi_tracks import build_gedi_like_pass, select_layout
from slcqr import distance_local_cqr, make_spatial_grid_regions, pointwise_interval_score


# %% 1. Settings

CALIBRATION_SAMPLE_SIZE = int(os.environ.get("EXP3_SAMPLE_SIZE", "400"))
# Same seeds as the GEDI-like design in Experiment 2 (design index 4).
EXP2_GEDI_SEED_BASE = 20260908 + 10_000 * 4
N_LAYOUTS = int(os.environ.get("EXP3_N_LAYOUTS", "10"))
N_GEOLOCATION_REALIZATIONS = int(
    os.environ.get("EXP3_N_REALIZATIONS", "100")
)
RANDOM_SEED = 20260910
GEOLOCATION_SIGMA_LEVELS_M = (0.0, 10.0)

# Sensitivity levels relative to the externally specified reference bandwidth.
# The maximum calibration distance is scaled by the same multiplier, preserving
# the original bandwidth-to-truncation relationship at every level.
BANDWIDTH_MULTIPLIERS = (0.5, 1.0, 2.0)

MINIMUM_POINTWISE_PAIR_FRACTION = 0.50
ADVERSE_TAIL_QUANTILE = 0.90
FINAL_OUTPUT_QUANTILES = (0.05, 0.95)
INTERVAL_SCORE_INCREASE_THRESHOLD = 1.0
MINIMUM_ADVERSE_SHIFT_FRACTION = 0.50
MINIMUM_ADVERSE_LAYOUT_FRACTION = 0.50

# Monte Carlo summaries. Mean +/- SD describes the spread across all paired
# layout-by-shift evaluations. The hierarchical bootstrap resamples layouts
# and then shifts within layouts, avoiding pseudoreplication.
BOOTSTRAP_N_RESAMPLES = int(
    os.environ.get("EXP3_BOOTSTRAP_N_RESAMPLES", "10000")
)
BOOTSTRAP_CONFIDENCE_LEVEL = 0.95
SCORE_CHANGE_TOLERANCE = 1e-8

GEDI_CROSS_TRACK_SPACING_M = 600.0
GEDI_ALONG_TRACK_SPACING_M = 60.0

REGION_CELL_SIZE_M = 1000.0
MINIMUM_REGION_TEST_COUNT = 50
MINIMUM_REGION_AVAILABLE_COUNT = 30

OUTPUT_DIRECTORY = Path(os.environ.get("EXP3_OUTPUT_DIRECTORY", "../results/exp3"))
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
geolocation_levels = tuple(float(value) for value in GEOLOCATION_SIGMA_LEVELS_M)
bandwidth_multipliers = tuple(float(value) for value in BANDWIDTH_MULTIPLIERS)
bandwidth_configurations = tuple(
    {
        "multiplier": multiplier,
        "bandwidth_m": calibration_bandwidth_m * multiplier,
        "maximum_distance_m": maximum_calibration_distance_m * multiplier,
    }
    for multiplier in bandwidth_multipliers
)

n_dense = len(scores_array)
n_test = len(test_response)

calibration_lengths = {
    len(calibration_coordinates),
    len(calibration_response),
    len(calibration_lower),
    len(calibration_upper),
    len(scores_array),
}
if calibration_lengths != {n_dense}:
    raise ValueError(
        "scores, cal_coords, y_cal_np, lower_quantile_cal, and "
        "upper_quantile_cal must have identical row order and length."
    )
if calibration_coordinates.shape != (n_dense, 2):
    raise ValueError("cal_coords must have shape (len(scores), 2).")
if test_coordinates.shape != (n_test, 2):
    raise ValueError("test_coords must have shape (len(y_test_np), 2).")
if not (len(test_lower) == len(test_upper) == n_test):
    raise ValueError("The test responses, bounds, and coordinates are misaligned.")
if CALIBRATION_SAMPLE_SIZE <= 0 or CALIBRATION_SAMPLE_SIZE > n_dense:
    raise ValueError("CALIBRATION_SAMPLE_SIZE must lie in [1, len(scores)].")
if N_LAYOUTS < 2:
    raise ValueError("Use at least two layouts for the nested experiment.")
if N_GEOLOCATION_REALIZATIONS < 2:
    raise ValueError(
        "Use at least two geolocation realizations per layout."
    )
if BOOTSTRAP_N_RESAMPLES < 1000:
    raise ValueError("Use at least 1,000 bootstrap resamples for stable intervals.")
if not 0.0 < BOOTSTRAP_CONFIDENCE_LEVEL < 1.0:
    raise ValueError("BOOTSTRAP_CONFIDENCE_LEVEL must lie between zero and one.")
if not 0.0 < alpha_value < 1.0:
    raise ValueError("alpha must lie strictly between zero and one.")
if calibration_bandwidth_m <= 0 or maximum_calibration_distance_m <= 0:
    raise ValueError("h_geo and effective_range must be strictly positive.")
if not bandwidth_multipliers or 1.0 not in bandwidth_multipliers:
    raise ValueError("BANDWIDTH_MULTIPLIERS must include the reference level 1.0.")
if any(value <= 0 or not np.isfinite(value) for value in bandwidth_multipliers):
    raise ValueError("Every bandwidth multiplier must be finite and positive.")
if len(set(bandwidth_multipliers)) != len(bandwidth_multipliers):
    raise ValueError("BANDWIDTH_MULTIPLIERS contains duplicate values.")
if not 0.0 < MINIMUM_POINTWISE_PAIR_FRACTION <= 1.0:
    raise ValueError(
        "MINIMUM_POINTWISE_PAIR_FRACTION must lie in (0, 1]."
    )
if not geolocation_levels or 0.0 not in geolocation_levels:
    raise ValueError("GEOLOCATION_SIGMA_LEVELS_M must include 0 m.")
if 10.0 not in geolocation_levels:
    raise ValueError("The primary experiment requires the 10 m scenario.")
if any(value < 0 or not np.isfinite(value) for value in geolocation_levels):
    raise ValueError("Every geolocation sigma must be finite and nonnegative.")
if len(set(geolocation_levels)) != len(geolocation_levels):
    raise ValueError("GEOLOCATION_SIGMA_LEVELS_M contains duplicate values.")
if np.any(calibration_lower > calibration_upper):
    raise ValueError("The calibration quantile predictions contain crossing.")
if np.any(test_lower > test_upper):
    raise ValueError("The test quantile predictions contain crossing.")

for name, array in (
    ("scores", scores_array),
    ("cal_coords", calibration_coordinates),
    ("test_coords", test_coordinates),
    ("y_cal_np", calibration_response),
    ("lower_quantile_cal", calibration_lower),
    ("upper_quantile_cal", calibration_upper),
    ("y_test_np", test_response),
    ("lower_quantile_te", test_lower),
    ("upper_quantile_te", test_upper),
):
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or infinite values.")

recomputed_original_scores = np.maximum(
    calibration_lower - calibration_response,
    calibration_response - calibration_upper,
)
if not np.allclose(
    scores_array,
    recomputed_original_scores,
    rtol=1e-5,
    atol=1e-6,
):
    maximum_difference = float(
        np.max(np.abs(scores_array - recomputed_original_scores))
    )
    raise ValueError(
        "The supplied scores are not aligned with y_cal_np and the calibration "
        f"quantile predictions. Maximum difference={maximum_difference:.6g}."
    )


# %% 3. Coordinate system, test regions and spatial lookup

if not isinstance(data_model, pd.DataFrame):
    raise TypeError("data_model must be a pandas DataFrame.")
required_domain_columns = {"x", "y"}
missing_domain_columns = required_domain_columns.difference(data_model.columns)
if missing_domain_columns:
    raise ValueError(
        "data_model is missing raster-coordinate columns: "
        f"{sorted(missing_domain_columns)}"
    )
if "open_water" not in data_model.columns and "DW_dominant_class" not in data_model.columns:
    raise ValueError(
        "data_model must contain either 'open_water' or 'DW_dominant_class' "
        "so displaced shots can be checked against water."
    )

domain_coordinates = data_model[["x", "y"]].to_numpy(dtype=float)
if domain_coordinates.ndim != 2 or domain_coordinates.shape[1] != 2:
    raise ValueError("data_model[['x', 'y']] must form an n-by-2 coordinate array.")
if not np.isfinite(domain_coordinates).all():
    raise ValueError("data_model x/y coordinates contain NaN or infinite values.")
if len(np.unique(domain_coordinates, axis=0)) != len(domain_coordinates):
    raise ValueError("data_model contains duplicate raster-cell coordinates.")


def _as_boolean_mask(series):
    """Convert a water indicator to a strict boolean mask."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).to_numpy(dtype=bool)
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all():
        return numeric.fillna(0).to_numpy(dtype=float) != 0.0
    normalized = series.astype("string").str.strip().str.lower()
    true_values = {"true", "t", "yes", "y", "1", "water", "open_water"}
    false_values = {"false", "f", "no", "n", "0", "land", "<na>"}
    unknown = ~normalized.isin(true_values | false_values)
    if unknown.any():
        examples = normalized.loc[unknown].dropna().unique()[:5]
        raise ValueError(
            "Could not interpret all values in data_model['open_water']; "
            f"examples={examples.tolist()}."
        )
    return normalized.isin(true_values).to_numpy(dtype=bool)


domain_water_mask = np.zeros(len(data_model), dtype=bool)
if "open_water" in data_model.columns:
    domain_water_mask |= _as_boolean_mask(data_model["open_water"])
if "DW_dominant_class" in data_model.columns:
    dominant_class = pd.to_numeric(
        data_model["DW_dominant_class"], errors="coerce"
    ).to_numpy(dtype=float)
    if not np.isfinite(dominant_class).all():
        raise ValueError("DW_dominant_class contains missing or nonnumeric values.")
    domain_water_mask |= dominant_class == 0.0

coordinate_center = calibration_coordinates.mean(axis=0)
centered_coordinates = calibration_coordinates - coordinate_center
_, _, principal_vectors = np.linalg.svd(centered_coordinates, full_matrices=False)
along_axis = principal_vectors[0]
cross_axis = principal_vectors[1]

if along_axis[0] < 0:
    along_axis = -along_axis
if np.linalg.det(np.column_stack([along_axis, cross_axis])) < 0:
    cross_axis = -cross_axis

calibration_along = centered_coordinates @ along_axis
calibration_cross = centered_coordinates @ cross_axis
calibration_tree = cKDTree(calibration_coordinates)
domain_tree = cKDTree(domain_coordinates)

# The full raster grid is used to determine whether a displaced continuous
# center is inside the domain and whether its nearest 10 m cell is water.
domain_nearest_distances, _ = domain_tree.query(domain_coordinates, k=2)
domain_spacing_m = float(np.median(domain_nearest_distances[:, 1]))
if not np.isfinite(domain_spacing_m) or domain_spacing_m <= 0.0:
    raise ValueError("Could not infer a positive raster-cell spacing from data_model.")

# The farthest point inside a square raster cell is half the cell diagonal.
# A tiny numerical allowance prevents coordinates on a cell edge from being
# rejected due to floating-point rounding.
domain_cell_match_tolerance_m = (
    np.sqrt(2.0) * domain_spacing_m / 2.0
    + max(1e-6, domain_spacing_m * 1e-6)
)
domain_bounds = np.array(
    [
        [
            domain_coordinates[:, 0].min() - domain_spacing_m / 2.0,
            domain_coordinates[:, 0].max() + domain_spacing_m / 2.0,
        ],
        [
            domain_coordinates[:, 1].min() - domain_spacing_m / 2.0,
            domain_coordinates[:, 1].max() + domain_spacing_m / 2.0,
        ],
    ],
    dtype=float,
)

# This second tolerance is used only after a displaced center has been
# confirmed to fall on a valid land cell. It maps that center to the nearest
# response in the dense calibration pool while preserving the original split.
nearest_distances, _ = calibration_tree.query(calibration_coordinates, k=2)
native_spacing_m = float(np.median(nearest_distances[:, 1]))
location_match_tolerance_m = max(2.5 * native_spacing_m, 25.0)

region_origin = tuple(test_coordinates.min(axis=0))
region_labels = make_spatial_grid_regions(
    test_coordinates,
    cell_size=REGION_CELL_SIZE_M,
    origin=region_origin,
)



# %% 4. One-pass GEDI-like candidates, domain checks and paired selection

def generate_one_pass_gedi_candidates(rng):
    """Generate every unique calibration-pool candidate in one track pass."""
    along_min, along_max = calibration_along.min(), calibration_along.max()
    cross_min, cross_max = calibration_cross.min(), calibration_cross.max()

    along_phase = rng.uniform(0.0, GEDI_ALONG_TRACK_SPACING_M)
    cross_phase = rng.uniform(0.0, GEDI_CROSS_TRACK_SPACING_M)
    along_positions = np.arange(
        along_min + along_phase,
        along_max + 1e-9,
        GEDI_ALONG_TRACK_SPACING_M,
    )
    cross_positions = np.arange(
        cross_min + cross_phase,
        cross_max + 1e-9,
        GEDI_CROSS_TRACK_SPACING_M,
    )
    if len(along_positions) == 0 or len(cross_positions) == 0:
        raise ValueError("The generated one-pass layout contains no tracks.")

    ideal_along, ideal_cross = np.meshgrid(
        along_positions,
        cross_positions,
        indexing="xy",
    )
    ideal_coordinates = (
        coordinate_center
        + ideal_along.reshape(-1, 1) * along_axis
        + ideal_cross.reshape(-1, 1) * cross_axis
    )
    ideal_track_ids = np.repeat(
        np.arange(len(cross_positions), dtype=int),
        len(along_positions),
    )
    ideal_along_values = ideal_along.reshape(-1)

    snap_distance, snapped_indices = calibration_tree.query(
        ideal_coordinates,
        k=1,
    )
    valid = snap_distance <= location_match_tolerance_m
    if not np.any(valid):
        raise ValueError("No ideal GEDI shots could be matched to land cells.")

    valid_distance = snap_distance[valid]
    valid_indices = snapped_indices[valid].astype(int)
    valid_tracks = ideal_track_ids[valid]
    valid_along = ideal_along_values[valid]

    # Keep the closest ideal center when more than one snaps to the same cell.
    closest_first = np.argsort(valid_distance, kind="stable")
    sorted_indices = valid_indices[closest_first]
    _, first_occurrence = np.unique(sorted_indices, return_index=True)
    retained_positions = closest_first[first_occurrence]

    candidate_indices = valid_indices[retained_positions]
    candidate_tracks = valid_tracks[retained_positions]
    candidate_along = valid_along[retained_positions]

    order = np.lexsort((candidate_along, candidate_tracks))
    candidate_indices = candidate_indices[order]
    candidate_tracks = candidate_tracks[order]
    _, candidate_tracks = np.unique(candidate_tracks, return_inverse=True)

    return {
        "indices": candidate_indices.astype(int),
        "track_ids": candidate_tracks.astype(int),
        "candidates_available": int(len(candidate_indices)),
        "tracks_available": int(len(np.unique(candidate_tracks))),
    }


def generate_actual_footprint_locations(reported_coordinates, track_ids, sigma_m, rng):
    """Displace actual footprint locations systematically by track."""
    reported = np.asarray(reported_coordinates, dtype=float)
    tracks = np.asarray(track_ids, dtype=int).reshape(-1)
    unique_tracks, track_inverse = np.unique(tracks, return_inverse=True)

    # 2D Gaussian geolocation error (GEDI specification: 0 m mean, 10 m SD):
    # dx, dy ~ N(0, sigma_m^2), drawn independently for each track.
    if sigma_m == 0.0:
        track_shifts = np.zeros((len(unique_tracks), 2), dtype=float)
    else:
        track_shifts = rng.normal(
            loc=0.0, scale=sigma_m, size=(len(unique_tracks), 2)
        )
    magnitudes = np.hypot(track_shifts[:, 0], track_shifts[:, 1])
    actual_continuous = reported + track_shifts[track_inverse]
    return actual_continuous, track_shifts, magnitudes


def classify_displaced_locations(actual_continuous):
    """Classify continuous centers as land, water, or outside the raster."""
    actual = np.asarray(actual_continuous, dtype=float)
    if actual.ndim != 2 or actual.shape[1] != 2:
        raise ValueError("actual_continuous must be an n-by-2 coordinate array.")

    inside_rectangular_bounds = (
        (actual[:, 0] >= domain_bounds[0, 0])
        & (actual[:, 0] <= domain_bounds[0, 1])
        & (actual[:, 1] >= domain_bounds[1, 0])
        & (actual[:, 1] <= domain_bounds[1, 1])
    )
    raster_distance, raster_indices = domain_tree.query(actual, k=1)
    raster_indices = raster_indices.astype(int)
    matches_raster_cell = (
        inside_rectangular_bounds
        & (raster_distance <= domain_cell_match_tolerance_m)
    )
    outside_domain = ~matches_raster_cell
    over_water = matches_raster_cell & domain_water_mask[raster_indices]
    valid_land = matches_raster_cell & ~domain_water_mask[raster_indices]

    calibration_distance, calibration_indices = calibration_tree.query(
        actual,
        k=1,
    )
    calibration_indices = calibration_indices.astype(int)
    no_calibration_match = (
        valid_land & (calibration_distance > location_match_tolerance_m)
    )
    valid_for_analysis = valid_land & ~no_calibration_match

    return {
        "raster_indices": raster_indices,
        "raster_match_distance": raster_distance,
        "calibration_indices": calibration_indices,
        "calibration_match_distance": calibration_distance,
        "outside_domain": outside_domain,
        "over_water": over_water,
        "no_calibration_match": no_calibration_match,
        "valid_for_analysis": valid_for_analysis,
    }


def simulate_candidate_displacement(reported_coordinates, track_ids, sigma_m, rng):
    """Shift every pass candidate and attach raster-validity diagnostics."""
    actual_continuous, track_shifts, track_magnitudes = (
        generate_actual_footprint_locations(
            reported_coordinates,
            track_ids,
            sigma_m,
            rng,
        )
    )
    classification = classify_displaced_locations(actual_continuous)
    return {
        "actual_coordinates": actual_continuous,
        "track_shifts": track_shifts,
        "track_magnitudes": track_magnitudes,
        **classification,
    }


def prepare_reported_gedi_layout(n, design_rng):
    """One GEDI-like layout of exactly n shots (shared design, gedi_like_design.py).

    Uses the same seeds as the GEDI-like design of Experiment 2, so layout l
    here is repetition l of Experiment 2 at the same n.
    """
    gedi_pass = build_gedi_like_pass(
        design_rng, calibration_coordinates, calibration_tree,
        location_match_tolerance_m,
        along_spacing_m=GEDI_ALONG_TRACK_SPACING_M,
        cross_spacing_m=GEDI_CROSS_TRACK_SPACING_M,
    )
    selected_indices, selected_tracks = select_layout(gedi_pass, n)
    return {
        "indices": selected_indices.astype(int),
        "track_ids": selected_tracks.astype(int),
        "candidates_available": int(gedi_pass["candidates_available"]),
        "tracks_selected": int(len(np.unique(selected_tracks))),
    }


def prepare_paired_geolocation_realization(layout, error_rng):
    """Create one exactly paired 0 m versus 10 m comparison for a layout.

    The reported 300 shots are fixed before displacement. If a 10 m error
    realization moves a shot outside the raster, over water, or beyond the
    calibration matching tolerance, that same shot is removed from both sides
    of this particular pair. Thus, every pair uses identical reported shots
    and calibration size, while geolocation-driven attrition remains visible.
    """
    full_indices = np.asarray(layout["indices"], dtype=int)
    full_tracks = np.asarray(layout["track_ids"], dtype=int)
    full_coordinates = calibration_coordinates[full_indices]
    n_reported = len(full_indices)

    shifted_full = simulate_candidate_displacement(
        full_coordinates,
        full_tracks,
        10.0,
        error_rng,
    )
    paired_valid = np.asarray(
        shifted_full["valid_for_analysis"],
        dtype=bool,
    )
    valid_positions = np.flatnonzero(paired_valid)
    minimum_required = max(20, int(np.ceil(1.0 / alpha_value)))
    if len(valid_positions) < minimum_required:
        raise ValueError(
            f"Only {len(valid_positions):,} of {n_reported:,} reported shots "
            "remain valid in this geolocation realization, fewer than the "
            f"minimum required {minimum_required:,}."
        )

    paired_indices = full_indices[valid_positions]
    paired_original_tracks = full_tracks[valid_positions]
    unique_tracks, paired_tracks = np.unique(
        paired_original_tracks,
        return_inverse=True,
    )
    paired_coordinates = full_coordinates[valid_positions]
    n_paired = len(valid_positions)

    point_keys = (
        "actual_coordinates",
        "raster_indices",
        "raster_match_distance",
        "calibration_indices",
        "calibration_match_distance",
        "outside_domain",
        "over_water",
        "no_calibration_match",
        "valid_for_analysis",
    )
    shifted = {
        key: shifted_full[key][valid_positions]
        for key in point_keys
    }
    shifted["track_shifts"] = shifted_full["track_shifts"][unique_tracks]
    shifted["track_magnitudes"] = shifted_full["track_magnitudes"][
        unique_tracks
    ]
    shifted["candidate_diagnostics"] = {
        "n_candidates_before_displacement": int(n_reported),
        "n_displaced_outside_domain": int(
            shifted_full["outside_domain"].sum()
        ),
        "n_displaced_over_water": int(shifted_full["over_water"].sum()),
        "n_displaced_without_calibration_match": int(
            shifted_full["no_calibration_match"].sum()
        ),
        "n_valid_after_displacement": int(paired_valid.sum()),
        "fraction_invalid_after_displacement": float(
            1.0 - paired_valid.mean()
        ),
        "n_valid_in_all_paired_scenarios": int(n_paired),
        "n_selected_paired_footprints": int(n_paired),
    }

    baseline = {
        "actual_coordinates": paired_coordinates.copy(),
        "raster_indices": np.full(n_paired, -1, dtype=int),
        "raster_match_distance": np.zeros(n_paired, dtype=float),
        "calibration_indices": paired_indices.copy(),
        "calibration_match_distance": np.zeros(n_paired, dtype=float),
        "outside_domain": np.zeros(n_paired, dtype=bool),
        "over_water": np.zeros(n_paired, dtype=bool),
        "no_calibration_match": np.zeros(n_paired, dtype=bool),
        "valid_for_analysis": np.ones(n_paired, dtype=bool),
        "track_shifts": np.zeros((len(unique_tracks), 2), dtype=float),
        "track_magnitudes": np.zeros(len(unique_tracks), dtype=float),
        "candidate_diagnostics": {
            "n_candidates_before_displacement": int(n_reported),
            "n_displaced_outside_domain": 0,
            "n_displaced_over_water": 0,
            "n_displaced_without_calibration_match": 0,
            "n_valid_after_displacement": int(n_reported),
            "fraction_invalid_after_displacement": 0.0,
            "n_valid_in_all_paired_scenarios": int(n_paired),
            "n_selected_paired_footprints": int(n_paired),
        },
    }

    paired_design = {
        "indices": paired_indices.astype(int),
        "track_ids": paired_tracks.astype(int),
        "candidates_available": int(layout["candidates_available"]),
        "paired_candidates_available": int(n_paired),
        "tracks_selected": int(len(unique_tracks)),
        "reported_tracks_selected": int(layout["tracks_selected"]),
        "reported_calibration_size": int(n_reported),
    }
    return paired_design, {0.0: baseline, 10.0: shifted}


def construct_misregistered_scores(reported_indices, prepared_simulation):
    """Pair actual-location responses with reported-location predictions."""
    if not np.all(prepared_simulation["valid_for_analysis"]):
        raise RuntimeError("An invalid displaced footprint reached score construction.")

    actual_source_indices = prepared_simulation["calibration_indices"]
    actual_response = calibration_response[actual_source_indices]
    reported_lower = calibration_lower[reported_indices]
    reported_upper = calibration_upper[reported_indices]
    misregistered_scores = np.maximum(
        reported_lower - actual_response,
        actual_response - reported_upper,
    )

    nominal_response = calibration_response[reported_indices]
    nominal_scores = scores_array[reported_indices]
    return {
        "scores": misregistered_scores,
        "actual_response": actual_response,
        "nominal_response": nominal_response,
        "nominal_scores": nominal_scores,
        "actual_coordinates": prepared_simulation["actual_coordinates"],
        "actual_source_indices": actual_source_indices,
        "match_distance": prepared_simulation["calibration_match_distance"],
        "raster_match_distance": prepared_simulation["raster_match_distance"],
        "track_shifts": prepared_simulation["track_shifts"],
        "track_magnitudes": prepared_simulation["track_magnitudes"],
        "candidate_diagnostics": prepared_simulation["candidate_diagnostics"],
    }


# %% 5. SLCQR and evaluation helpers

def build_distance_cqr_result(
    calibration_scores,
    reported_coordinates,
    bandwidth_m,
    maximum_distance_m,
):
    return distance_local_cqr(
        scores=calibration_scores,
        cal_coords=reported_coordinates,
        test_coords=test_coordinates,
        lower_test=test_lower,
        upper_test=test_upper,
        alpha=alpha_value,
        bandwidth=float(bandwidth_m),
        maximum_distance=float(maximum_distance_m),
        test_weight=1.0,
    )


def regional_diagnostics(lower, upper):
    available = np.isfinite(lower) & np.isfinite(upper) & (lower <= upper)
    covered = available & (test_response >= lower) & (test_response <= upper)
    absolute_errors = []
    coverages = []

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
    return (
        float(np.mean(absolute_errors)),
        float(np.min(coverages)),
        int(len(coverages)),
    )


def evaluate_result(
    method_name,
    result,
    pair_id,
    layout_index,
    geolocation_realization,
    sigma_m,
    bandwidth_multiplier,
    bandwidth_m,
    maximum_distance_m,
    design,
    simulation,
):
    lower = np.asarray(result["lo"], dtype=float).reshape(-1)
    upper = np.asarray(result["hi"], dtype=float).reshape(-1)
    ess = np.asarray(result["ess"], dtype=float).reshape(-1)
    neighbours = np.asarray(result["n_within_range"], dtype=float).reshape(-1)

    available = np.isfinite(lower) & np.isfinite(upper) & (lower <= upper)
    covered = available & (test_response >= lower) & (test_response <= upper)
    n_available = int(available.sum())

    if n_available:
        coverage = float(covered[available].mean())
        mean_width = float(np.mean(upper[available] - lower[available]))
        interval_score = float(
            np.mean(
                pointwise_interval_score(
                    test_response[available],
                    lower[available],
                    upper[available],
                    alpha_value,
                )
            )
        )
        mean_qhat = float(np.mean(np.asarray(result["qhat"])[available]))
    else:
        coverage = np.nan
        mean_width = np.nan
        interval_score = np.nan
        mean_qhat = np.nan

    regional_error, worst_coverage, n_regions = regional_diagnostics(lower, upper)
    finite_ess = ess[np.isfinite(ess)]
    finite_neighbours = neighbours[np.isfinite(neighbours)]
    score_change = simulation["scores"] - simulation["nominal_scores"]
    response_change = (
        simulation["actual_response"] - simulation["nominal_response"]
    )
    validity = simulation["candidate_diagnostics"]

    return {
        "repetition": int(pair_id),
        "layout": int(layout_index),
        "geolocation_realization": int(geolocation_realization),
        "n_reported_calibration": int(design["reported_calibration_size"]),
        "n_calibration": int(len(simulation["scores"])),
        "geolocation_sigma_m": float(sigma_m),
        "method": method_name,
        "bandwidth_multiplier": float(bandwidth_multiplier),
        "bandwidth_m": float(bandwidth_m),
        "maximum_distance_m": float(maximum_distance_m),
        "n_tracks": int(design["tracks_selected"]),
        "gedi_candidates_available": int(design["candidates_available"]),
        "gedi_paired_candidates_available": int(
            design["paired_candidates_available"]
        ),
        "n_displaced_outside_domain": int(
            validity["n_displaced_outside_domain"]
        ),
        "n_displaced_over_water": int(validity["n_displaced_over_water"]),
        "n_displaced_without_calibration_match": int(
            validity["n_displaced_without_calibration_match"]
        ),
        "n_valid_after_displacement": int(
            validity["n_valid_after_displacement"]
        ),
        "fraction_invalid_after_displacement": float(
            validity["fraction_invalid_after_displacement"]
        ),
        "availability": n_available / n_test,
        "coverage": coverage,
        "operational_success": float(covered.mean()),
        "mean_width": mean_width,
        "interval_score": interval_score,
        "mean_conformal_correction": mean_qhat,
        "mean_absolute_regional_error": regional_error,
        "worst_region_coverage": worst_coverage,
        "n_evaluated_regions": int(n_regions),
        "median_local_ess": (
            float(np.median(finite_ess)) if len(finite_ess) else np.nan
        ),
        "p10_local_ess": (
            float(np.quantile(finite_ess, 0.10)) if len(finite_ess) else np.nan
        ),
        "median_neighbours_within_range": (
            float(np.median(finite_neighbours))
            if len(finite_neighbours)
            else np.nan
        ),
        "mean_realized_track_error_m": float(
            np.mean(simulation["track_magnitudes"])
        ),
        "maximum_realized_track_error_m": float(
            np.max(simulation["track_magnitudes"])
        ),
        "mean_absolute_response_change_m": float(
            np.mean(np.abs(response_change))
        ),
        "median_absolute_response_change_m": float(
            np.median(np.abs(response_change))
        ),
        "fraction_response_cell_changed": float(
            np.mean(simulation["actual_source_indices"] != design["indices"])
        ),
        "mean_score_change": float(np.mean(score_change)),
        "median_score_change": float(np.median(score_change)),
        "fraction_scores_increased": float(
            np.mean(score_change > SCORE_CHANGE_TOLERANCE)
        ),
        "mean_actual_cell_match_distance_m": float(
            np.mean(simulation["match_distance"])
        ),
        "maximum_actual_cell_match_distance_m": float(
            np.max(simulation["match_distance"])
        ),
    }


def pointwise_result_metrics(result):
    """Return pointwise quantities needed for paired spatial effect maps."""
    lower = np.asarray(result["lo"], dtype=float).reshape(-1)
    upper = np.asarray(result["hi"], dtype=float).reshape(-1)
    available = np.isfinite(lower) & np.isfinite(upper) & (lower <= upper)
    covered = (
        available
        & (test_response >= lower)
        & (test_response <= upper)
    )
    width = np.full(n_test, np.nan, dtype=float)
    interval_score = np.full(n_test, np.nan, dtype=float)
    width[available] = upper[available] - lower[available]
    interval_score[available] = pointwise_interval_score(
        test_response[available],
        lower[available],
        upper[available],
        alpha_value,
    )
    return {
        "available": available,
        "covered": covered,
        "width": width,
        "interval_score": interval_score,
    }


def accumulate_pointwise_paired_change(baseline, shifted):
    """Accumulate 10 m minus 0 m effects where both intervals exist."""
    paired_available = baseline["available"] & shifted["available"]
    if not np.any(paired_available):
        return

    pointwise_pair_available_count[0, paired_available] += 1
    differences = (
        shifted["covered"].astype(float)
        - baseline["covered"].astype(float),
        shifted["width"] - baseline["width"],
        shifted["interval_score"] - baseline["interval_score"],
    )
    for metric_index, difference in enumerate(differences):
        values = difference[paired_available]
        pointwise_paired_change_sum[0, metric_index, paired_available] += values
        pointwise_paired_change_sumsq[0, metric_index, paired_available] += (
            values**2
        )
        pointwise_paired_absolute_change_sum[
            0, metric_index, paired_available
        ] += np.abs(values)

    coverage_loss = (
        baseline["covered"] & ~shifted["covered"] & paired_available
    )
    pointwise_coverage_loss_count[0, coverage_loss] += 1
    score_increase = (
        differences[2] > INTERVAL_SCORE_INCREASE_THRESHOLD
    ) & paired_available
    pointwise_interval_score_increase_count[0, score_increase] += 1


def retain_layout_adverse_effect(
    shift_index,
    baseline,
    shifted,
    pair_count,
    coverage_loss_count,
    width_changes,
    interval_score_changes,
):
    """Retain one paired pointwise effect for an adverse-tail summary."""
    paired_available = baseline["available"] & shifted["available"]
    if not np.any(paired_available):
        return

    pair_count[paired_available] += 1
    coverage_loss = (
        baseline["covered"]
        & ~shifted["covered"]
        & paired_available
    )
    coverage_loss_count[coverage_loss] += 1
    width_changes[shift_index, paired_available] = (
        shifted["width"][paired_available]
        - baseline["width"][paired_available]
    )
    interval_score_changes[shift_index, paired_available] = (
        shifted["interval_score"][paired_available]
        - baseline["interval_score"][paired_available]
    )


# %% 6. Run nested layout-by-geolocation repetitions

result_rows = []
experiment_start = time.perf_counter()
footprint_effect_frames = []

# Pointwise counts allow local maps to be constructed later without rerunning
# CQR. Coverage is always interpreted conditional on availability.
pointwise_available_sum = np.zeros(
    (len(geolocation_levels), 1, n_test), dtype=np.uint32
)
pointwise_covered_sum = np.zeros_like(pointwise_available_sum)
pointwise_width_sum = np.zeros(
    pointwise_available_sum.shape, dtype=np.float64
)
pointwise_interval_score_sum = np.zeros_like(pointwise_width_sum)
pointwise_final_output_sumsq = np.zeros(
    (
        len(geolocation_levels),
        1,
        len(("interval_width_m", "interval_score")),
        n_test,
    ),
    dtype=np.float64,
)
method_names = ("SLCQR",)
pointwise_change_metric_names = (
    "coverage_probability",
    "interval_width_m",
    "interval_score",
)
pointwise_pair_available_count = np.zeros((1, n_test), dtype=np.uint32)
pointwise_paired_change_sum = np.zeros(
    (1, len(pointwise_change_metric_names), n_test),
    dtype=np.float64,
)
pointwise_paired_change_sumsq = np.zeros_like(
    pointwise_paired_change_sum
)
pointwise_paired_absolute_change_sum = np.zeros_like(
    pointwise_paired_change_sum
)
pointwise_coverage_loss_count = np.zeros((1, n_test), dtype=np.uint32)
pointwise_interval_score_increase_count = np.zeros(
    (1, n_test), dtype=np.uint32
)

# These retain the distribution of final 10 m SLCQR outputs, rather than
# paired changes. For each layout we calculate within-layout output quantiles
# across shifts, then give every layout equal weight in the final summary.
final_output_metric_names = ("interval_width_m", "interval_score")
final_output_quantile_levels = np.asarray(FINAL_OUTPUT_QUANTILES, dtype=float)
final_output_layout_sum = np.zeros(
    (1, len(final_output_metric_names), len(FINAL_OUTPUT_QUANTILES), n_test),
    dtype=np.float64,
)
final_output_layout_count = np.zeros(
    (1, len(final_output_metric_names), n_test), dtype=np.uint16,
)

# Adverse-tail effects are first summarized across shifts within a layout and
# then averaged across layouts. This preserves equal layout weighting.
adverse_tail_metric_names = (
    "coverage_loss_frequency",
    "interval_width_change_p90_m",
    "interval_score_change_p90",
)
adverse_tail_layout_sum = np.zeros(
    (1, len(adverse_tail_metric_names), n_test),
    dtype=np.float64,
)
adverse_tail_layout_count = np.zeros(
    (1, len(adverse_tail_metric_names), n_test),
    dtype=np.uint16,
)
minimum_adverse_shifts = int(
    np.ceil(MINIMUM_ADVERSE_SHIFT_FRACTION * N_GEOLOCATION_REALIZATIONS)
)
n_paired_evaluations = N_LAYOUTS * N_GEOLOCATION_REALIZATIONS

print("\nStep 3c: GEDI-like geolocation-by-bandwidth sensitivity")
print("--------------------------------------------------------")
print(f"Dense calibration pool: {n_dense:,}")
print(f"Fixed test set:         {n_test:,}")
print(f"Reported size/layout:   {CALIBRATION_SAMPLE_SIZE:,}")
print(f"Independent layouts:   {N_LAYOUTS}")
print(f"Shifts per layout:      {N_GEOLOCATION_REALIZATIONS}")
print(f"Paired evaluations:     {n_paired_evaluations}")
print(f"Geolocation levels:     {geolocation_levels} m")
print(f"Target coverage:        {target_coverage:.3f}")
print(
    "Distance bandwidths:    "
    + ", ".join(
        f"{item['bandwidth_m']:.1f} m ({item['multiplier']:g}x)"
        for item in bandwidth_configurations
    )
)
print(
    "Maximum distances:      "
    + ", ".join(
        f"{item['maximum_distance_m']:.1f} m"
        for item in bandwidth_configurations
    )
)
print(f"Raster cell size:       {domain_spacing_m:.1f} m")
print(f"Raster-cell tolerance:  {domain_cell_match_tolerance_m:.2f} m")
print(f"Calibration tolerance:  {location_match_tolerance_m:.1f} m")

for layout_index in range(N_LAYOUTS):
    layout_started = time.perf_counter()
    design_rng = np.random.default_rng(EXP2_GEDI_SEED_BASE + layout_index)
    reported_layout = prepare_reported_gedi_layout(
        CALIBRATION_SAMPLE_SIZE,
        design_rng,
    )
    full_layout_indices = np.asarray(reported_layout["indices"], dtype=int)
    paired_sizes = []

    # Retain reference-bandwidth SLCQR changes for the current layout.
    # They are summarized and discarded before the next layout, keeping
    # memory use independent of the number of layouts.
    layout_pair_count = np.zeros(n_test, dtype=np.uint16)
    layout_coverage_loss_count = np.zeros_like(layout_pair_count)
    layout_width_changes = np.full(
        (N_GEOLOCATION_REALIZATIONS, n_test),
        np.nan,
        dtype=np.float32,
    )
    layout_interval_score_changes = np.full_like(
        layout_width_changes, np.nan
    )
    layout_final_width = np.full_like(layout_width_changes, np.nan)
    layout_final_interval_score = np.full_like(
        layout_width_changes, np.nan
    )

    for geolocation_realization in range(N_GEOLOCATION_REALIZATIONS):
        pair_id = (
            layout_index * N_GEOLOCATION_REALIZATIONS
            + geolocation_realization
        )
        error_rng = np.random.default_rng(
            RANDOM_SEED
            + 10_000_000
            + layout_index * 100_000
            + geolocation_realization
        )
        design, prepared_simulations = prepare_paired_geolocation_realization(
            reported_layout,
            error_rng,
        )
        reported_indices = design["indices"]
        track_ids = design["track_ids"]
        reported_coordinates = calibration_coordinates[reported_indices]
        paired_sizes.append(len(reported_indices))
        paired_pointwise_baseline = {}

        for level_index, sigma_m in enumerate(geolocation_levels):
            simulation = construct_misregistered_scores(
                reported_indices,
                prepared_simulations[sigma_m],
            )

            if sigma_m == 0.0 and not np.allclose(
                simulation["scores"],
                simulation["nominal_scores"],
                rtol=1e-5,
                atol=1e-6,
            ):
                raise RuntimeError(
                    "The 0 m scenario did not reproduce baseline scores."
                )

            if sigma_m == 10.0:
                signed_response_change = (
                    simulation["actual_response"]
                    - simulation["nominal_response"]
                )
                signed_score_change = (
                    simulation["scores"] - simulation["nominal_scores"]
                )
                point_track_magnitudes = simulation["track_magnitudes"][
                    track_ids
                ]
                footprint_effect_frames.append(
                    pd.DataFrame(
                        {
                            "repetition": int(pair_id),
                            "layout": int(layout_index),
                            "geolocation_realization": int(
                                geolocation_realization
                            ),
                            "reported_calibration_index": reported_indices,
                            "track_id": track_ids,
                            "reported_x": reported_coordinates[:, 0],
                            "reported_y": reported_coordinates[:, 1],
                            "actual_x": simulation["actual_coordinates"][:, 0],
                            "actual_y": simulation["actual_coordinates"][:, 1],
                            "realized_track_error_m": point_track_magnitudes,
                            "nominal_response_m": simulation[
                                "nominal_response"
                            ],
                            "misregistered_response_m": simulation[
                                "actual_response"
                            ],
                            "signed_response_change_m": signed_response_change,
                            "absolute_response_change_m": np.abs(
                                signed_response_change
                            ),
                            "nominal_score": simulation["nominal_scores"],
                            "misregistered_score": simulation["scores"],
                            "signed_score_change": signed_score_change,
                            "absolute_score_change": np.abs(
                                signed_score_change
                            ),
                        }
                    )
                )

            # All bandwidths use the same layout, reported coordinates,
            # calibration scores, and error realization.
            for bandwidth_configuration in bandwidth_configurations:
                multiplier = bandwidth_configuration["multiplier"]
                bandwidth_m = bandwidth_configuration["bandwidth_m"]
                maximum_distance_m = bandwidth_configuration[
                    "maximum_distance_m"
                ]
                distance_result = build_distance_cqr_result(
                    simulation["scores"],
                    reported_coordinates,
                    bandwidth_m,
                    maximum_distance_m,
                )
                result_rows.append(
                    evaluate_result(
                        "SLCQR",
                        distance_result,
                        pair_id,
                        layout_index,
                        geolocation_realization,
                        sigma_m,
                        multiplier,
                        bandwidth_m,
                        maximum_distance_m,
                        design,
                        simulation,
                    )
                )

                # Retain pointwise arrays only at the reference bandwidth.
                if np.isclose(multiplier, 1.0):
                    distance_pointwise = pointwise_result_metrics(
                        distance_result
                    )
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
                    pointwise_interval_score_sum[level_index, 0] += (
                        np.nan_to_num(
                            distance_pointwise["interval_score"], nan=0.0
                        )
                    )
                    pointwise_final_output_sumsq[
                        level_index, 0, 0
                    ] += np.nan_to_num(
                        distance_pointwise["width"], nan=0.0
                    ) ** 2
                    pointwise_final_output_sumsq[
                        level_index, 0, 1
                    ] += np.nan_to_num(
                        distance_pointwise["interval_score"], nan=0.0
                    ) ** 2
                    if np.isclose(sigma_m, 0.0):
                        paired_pointwise_baseline["distance"] = distance_pointwise
                    elif np.isclose(sigma_m, 10.0):
                        # Store the final 10 m outputs for a layout-balanced
                        # Monte Carlo uncertainty summary. These are not
                        # paired effects: they describe the distribution of
                        # the final SLCQR output under the error model.
                        layout_final_width[geolocation_realization] = (
                            distance_pointwise["width"]
                        )
                        layout_final_interval_score[
                            geolocation_realization
                        ] = distance_pointwise["interval_score"]
                        accumulate_pointwise_paired_change(
                            paired_pointwise_baseline["distance"],
                            distance_pointwise,
                        )
                        retain_layout_adverse_effect(
                            geolocation_realization,
                            paired_pointwise_baseline["distance"],
                            distance_pointwise,
                            layout_pair_count,
                            layout_coverage_loss_count,
                            layout_width_changes,
                            layout_interval_score_changes,
                        )


    sufficient_shift_support = layout_pair_count >= minimum_adverse_shifts
    if np.any(sufficient_shift_support):
        supported_pair_count = layout_pair_count[
            sufficient_shift_support
        ].astype(float)
        layout_coverage_loss_frequency = (
            layout_coverage_loss_count[sufficient_shift_support]
            / supported_pair_count
        )
        layout_width_p90 = np.nanquantile(
            layout_width_changes[:, sufficient_shift_support],
            ADVERSE_TAIL_QUANTILE,
            axis=0,
        )
        layout_interval_score_p90 = np.nanquantile(
            layout_interval_score_changes[:, sufficient_shift_support],
            ADVERSE_TAIL_QUANTILE,
            axis=0,
        )
        layout_tail_values = (
            layout_coverage_loss_frequency,
            layout_width_p90,
            layout_interval_score_p90,
        )
        supported_indices = np.flatnonzero(sufficient_shift_support)
        for metric_index, layout_values in enumerate(layout_tail_values):
            finite_values = np.isfinite(layout_values)
            finite_indices = supported_indices[finite_values]
            adverse_tail_layout_sum[0, metric_index, finite_indices] += (
                layout_values[finite_values]
            )
            adverse_tail_layout_count[0, metric_index, finite_indices] += 1

    # For each layout, summarize the final 10 m width and score distributions
    # across shifts. A location needs enough available shifts within a layout
    # before it contributes; then each eligible layout has equal weight.
    layout_final_values = (
        layout_final_width,
        layout_final_interval_score,
    )
    for metric_index, layout_values in enumerate(layout_final_values):
        shift_count = np.sum(np.isfinite(layout_values), axis=0)
        sufficient_output_support = shift_count >= minimum_adverse_shifts
        if not np.any(sufficient_output_support):
            continue
        supported_indices = np.flatnonzero(sufficient_output_support)
        layout_quantiles = np.nanquantile(
            layout_values[:, sufficient_output_support],
            final_output_quantile_levels,
            axis=0,
        )
        for quantile_index, quantile_values in enumerate(layout_quantiles):
            finite = np.isfinite(quantile_values)
            indices = supported_indices[finite]
            final_output_layout_sum[
                0, metric_index, quantile_index, indices
            ] += quantile_values[finite]
        final_output_layout_count[
            0, metric_index, supported_indices
        ] += 1

    elapsed = time.perf_counter() - layout_started
    print(
        f"layout={layout_index + 1:>2}/{N_LAYOUTS} | "
        f"tracks={reported_layout['tracks_selected']:>2} | "
        f"pass-candidates={reported_layout['candidates_available']:>4} | "
        f"paired n min/median={min(paired_sizes):>3}/"
        f"{np.median(paired_sizes):>5.1f} | {elapsed:6.1f} s"
    )

results = pd.DataFrame(result_rows)
results_path = OUTPUT_DIRECTORY / "results.csv"
results.to_csv(results_path, index=False)

footprint_effects = pd.concat(footprint_effect_frames, ignore_index=True)

footprint_effects_path = (
    OUTPUT_DIRECTORY / "footprint_effects.csv.gz"
)
footprint_effects.to_csv(
    footprint_effects_path,
    index=False,
    compression="gzip",
)


pointwise_paired_change_mean = np.divide(
    pointwise_paired_change_sum,
    pointwise_pair_available_count[:, None, :],
    out=np.full_like(pointwise_paired_change_sum, np.nan),
    where=pointwise_pair_available_count[:, None, :] > 0,
)
pointwise_paired_change_variance = np.divide(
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
)
pointwise_paired_change_sd = np.sqrt(
    np.maximum(pointwise_paired_change_variance, 0.0)
)
pointwise_paired_absolute_change_mean = np.divide(
    pointwise_paired_absolute_change_sum,
    pointwise_pair_available_count[:, None, :],
    out=np.full_like(pointwise_paired_absolute_change_sum, np.nan),
    where=pointwise_pair_available_count[:, None, :] > 0,
)
pointwise_coverage_flip_frequency = (
    pointwise_paired_absolute_change_mean[:, 0, :]
)
pointwise_coverage_loss_frequency = np.divide(
    pointwise_coverage_loss_count,
    pointwise_pair_available_count,
    out=np.full((1, n_test), np.nan, dtype=float),
    where=pointwise_pair_available_count > 0,
)
pointwise_interval_score_increase_frequency = np.divide(
    pointwise_interval_score_increase_count,
    pointwise_pair_available_count,
    out=np.full((1, n_test), np.nan, dtype=float),
    where=pointwise_pair_available_count > 0,
)
pointwise_coverage_frequency = np.divide(
    pointwise_covered_sum,
    pointwise_available_sum,
    out=np.full(pointwise_available_sum.shape, np.nan, dtype=float),
    where=pointwise_available_sum > 0,
)
pointwise_mean_width = np.divide(
    pointwise_width_sum,
    pointwise_available_sum,
    out=np.full(pointwise_available_sum.shape, np.nan, dtype=float),
    where=pointwise_available_sum > 0,
)
pointwise_mean_interval_score = np.divide(
    pointwise_interval_score_sum,
    pointwise_available_sum,
    out=np.full(pointwise_available_sum.shape, np.nan, dtype=float),
    where=pointwise_available_sum > 0,
)
pointwise_final_output_sum = np.stack(
    (pointwise_width_sum, pointwise_interval_score_sum), axis=2
)
pointwise_final_output_count = pointwise_available_sum[:, :, None, :]
pointwise_final_output_variance = np.divide(
    pointwise_final_output_sumsq
    - np.divide(
        pointwise_final_output_sum**2,
        pointwise_final_output_count,
        out=np.zeros_like(pointwise_final_output_sumsq),
        where=pointwise_final_output_count > 0,
    ),
    pointwise_final_output_count - 1,
    out=np.full_like(pointwise_final_output_sumsq, np.nan),
    where=pointwise_final_output_count > 1,
)
pointwise_final_output_total_sd = np.sqrt(
    np.maximum(pointwise_final_output_variance, 0.0)
)
adverse_tail_layout_balanced_mean = np.divide(
    adverse_tail_layout_sum,
    adverse_tail_layout_count,
    out=np.full_like(adverse_tail_layout_sum, np.nan),
    where=adverse_tail_layout_count > 0,
)
final_output_layout_balanced_quantiles = np.divide(
    final_output_layout_sum,
    final_output_layout_count[:, :, None, :],
    out=np.full_like(final_output_layout_sum, np.nan),
    where=final_output_layout_count[:, :, None, :] > 0,
)

pointwise_path = (
    OUTPUT_DIRECTORY / "pointwise_results.npz"
)
np.savez_compressed(
    pointwise_path,
    geolocation_sigma_levels_m=np.asarray(geolocation_levels),
    method=np.asarray("SLCQR"),
    n_reported_calibration=np.asarray(CALIBRATION_SAMPLE_SIZE),
    n_layouts=np.asarray(N_LAYOUTS),
    n_geolocation_realizations=np.asarray(N_GEOLOCATION_REALIZATIONS),
    n_paired_evaluations=np.asarray(n_paired_evaluations),
    target_coverage=np.asarray(target_coverage),
    reference_bandwidth_m=np.asarray(calibration_bandwidth_m),
    reference_maximum_distance_m=np.asarray(maximum_calibration_distance_m),
    test_coordinates=test_coordinates,
    available_sum=pointwise_available_sum,
    covered_sum=pointwise_covered_sum,
    coverage_frequency=pointwise_coverage_frequency,
    mean_interval_width_m=pointwise_mean_width,
    mean_interval_score=pointwise_mean_interval_score,
    final_output_total_sd=pointwise_final_output_total_sd,
    paired_change_metric_names=np.asarray(
        pointwise_change_metric_names, dtype="U"
    ),
    paired_available_count=pointwise_pair_available_count,
    paired_change_mean=pointwise_paired_change_mean,
    paired_change_sd=pointwise_paired_change_sd,
    paired_absolute_change_mean=pointwise_paired_absolute_change_mean,
    coverage_flip_frequency=pointwise_coverage_flip_frequency,
    coverage_loss_frequency=pointwise_coverage_loss_frequency,
    interval_score_increase_threshold=np.asarray(
        INTERVAL_SCORE_INCREASE_THRESHOLD
    ),
    interval_score_increase_frequency=(
        pointwise_interval_score_increase_frequency
    ),
    adverse_tail_quantile=np.asarray(ADVERSE_TAIL_QUANTILE),
    minimum_adverse_shifts=np.asarray(minimum_adverse_shifts),
    adverse_tail_metric_names=np.asarray(
        adverse_tail_metric_names, dtype="U"
    ),
    adverse_tail_layout_count=adverse_tail_layout_count,
    adverse_tail_layout_balanced_mean=adverse_tail_layout_balanced_mean,
    final_output_metric_names=np.asarray(final_output_metric_names, dtype="U"),
    final_output_quantile_levels=final_output_quantile_levels,
    final_output_layout_count=final_output_layout_count,
    final_output_layout_balanced_quantiles=(
        final_output_layout_balanced_quantiles
    ),
)


# %% 7. Summaries and paired changes



def distribution_statistics(values):
    """Return conventional and robust summaries of finite values."""
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return {
            name: np.nan
            for name in (
                "mean",
                "std",
                "median",
                "p10",
                "p25",
                "p75",
                "p90",
                "iqr",
                "minimum",
                "maximum",
            )
        }

    p10, p25, median, p75, p90 = np.quantile(
        finite,
        [0.10, 0.25, 0.50, 0.75, 0.90],
    )
    return {
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite, ddof=1)) if len(finite) > 1 else np.nan,
        "median": float(median),
        "p10": float(p10),
        "p25": float(p25),
        "p75": float(p75),
        "p90": float(p90),
        "iqr": float(p75 - p25),
        "minimum": float(np.min(finite)),
        "maximum": float(np.max(finite)),
    }


def hierarchical_bootstrap_mean_confidence_interval(
    paired_data,
    value_column,
    seed,
):
    """Resample layouts, then geolocation realizations within layouts."""
    finite_data = paired_data.loc[
        np.isfinite(paired_data[value_column]),
        ["layout", value_column],
    ].copy()
    if finite_data.empty:
        return np.nan, np.nan

    values_by_layout = {
        int(layout): group[value_column].to_numpy(dtype=float)
        for layout, group in finite_data.groupby("layout", sort=True)
    }
    layout_ids = np.asarray(sorted(values_by_layout), dtype=int)
    if len(layout_ids) == 1:
        only_values = values_by_layout[int(layout_ids[0])]
        return float(np.mean(only_values)), float(np.mean(only_values))

    bootstrap_rng = np.random.default_rng(seed)
    bootstrap_means = np.empty(BOOTSTRAP_N_RESAMPLES, dtype=float)
    for bootstrap_index in range(BOOTSTRAP_N_RESAMPLES):
        sampled_layouts = bootstrap_rng.choice(
            layout_ids,
            size=len(layout_ids),
            replace=True,
        )
        sampled_layout_means = []
        for layout in sampled_layouts:
            layout_values = values_by_layout[int(layout)]
            sampled_values = bootstrap_rng.choice(
                layout_values,
                size=len(layout_values),
                replace=True,
            )
            sampled_layout_means.append(float(np.mean(sampled_values)))
        bootstrap_means[bootstrap_index] = np.mean(sampled_layout_means)

    tail_probability = (1.0 - BOOTSTRAP_CONFIDENCE_LEVEL) / 2.0
    lower, upper = np.quantile(
        bootstrap_means,
        [tail_probability, 1.0 - tail_probability],
    )
    return float(lower), float(upper)





paired_metrics = (
    "availability",
    "coverage",
    "operational_success",
    "mean_width",
    "interval_score",
    "mean_conformal_correction",
    "mean_absolute_regional_error",
    "worst_region_coverage",
)
paired_frames = []
analysis_configurations = [
    {"method": "SLCQR", **configuration}
    for configuration in bandwidth_configurations
]

for configuration in analysis_configurations:
    method_name = configuration["method"]
    multiplier = configuration["multiplier"]
    method_data = results.loc[
        results["method"].eq(method_name)
        & np.isclose(results["bandwidth_multiplier"], multiplier)
    ]
    pair_index = (
        method_data[
            ["repetition", "layout", "geolocation_realization"]
        ]
        .drop_duplicates()
        .sort_values("repetition")
        .reset_index(drop=True)
    )
    paired = pair_index.copy()
    paired["method"] = method_name
    paired["bandwidth_multiplier"] = float(multiplier)
    paired["bandwidth_m"] = float(configuration["bandwidth_m"])
    paired["maximum_distance_m"] = float(
        configuration["maximum_distance_m"]
    )
    paired["bandwidth_used_by_method"] = bool(method_name == "SLCQR")
    for metric in paired_metrics:
        pivot = method_data.pivot(
            index="repetition",
            columns="geolocation_sigma_m",
            values=metric,
        ).reindex(pair_index["repetition"])
        paired[f"{metric}_0m"] = pivot[0.0].to_numpy()
        paired[f"{metric}_10m"] = pivot[10.0].to_numpy()
        paired[f"{metric}_difference_10m_minus_0m"] = (
            pivot[10.0] - pivot[0.0]
        ).to_numpy()
    paired_frames.append(paired)

paired_differences = pd.concat(paired_frames, ignore_index=True)

# Summarize the two conditions and, most importantly, their paired difference.
# SD of the difference describes heterogeneity of the effect across complete
# realizations; the bootstrap interval describes uncertainty in its mean.
paired_effect_rows = []
for configuration_index, configuration in enumerate(analysis_configurations):
    method_name = configuration["method"]
    multiplier = configuration["multiplier"]
    method_pairs = paired_differences.loc[
        paired_differences["method"].eq(method_name)
        & np.isclose(
            paired_differences["bandwidth_multiplier"], multiplier
        )
    ]
    for metric_index, metric in enumerate(paired_metrics):
        values_0m = method_pairs[f"{metric}_0m"].to_numpy(dtype=float)
        values_10m = method_pairs[f"{metric}_10m"].to_numpy(dtype=float)
        differences = method_pairs[
            f"{metric}_difference_10m_minus_0m"
        ].to_numpy(dtype=float)
        valid_pairs = (
            np.isfinite(values_0m)
            & np.isfinite(values_10m)
            & np.isfinite(differences)
        )
        values_0m = values_0m[valid_pairs]
        values_10m = values_10m[valid_pairs]
        differences = differences[valid_pairs]

        stats_0m = distribution_statistics(values_0m)
        stats_10m = distribution_statistics(values_10m)
        difference_stats = distribution_statistics(differences)
        difference_column = f"{metric}_difference_10m_minus_0m"
        effect_data = method_pairs.loc[
            valid_pairs,
            ["layout", "geolocation_realization", difference_column],
        ].copy()
        layout_mean_effects = effect_data.groupby("layout")[
            difference_column
        ].mean()
        within_layout_standard_deviations = effect_data.groupby("layout")[
            difference_column
        ].std(ddof=1)
        hierarchical_mean_effect = float(layout_mean_effects.mean())
        ci_lower, ci_upper = hierarchical_bootstrap_mean_confidence_interval(
            effect_data,
            difference_column,
            seed=(
                RANDOM_SEED
                + 30_000_000
                + configuration_index * 10_000
                + metric_index
            ),
        )
        paired_effect_rows.append(
            {
                "method": method_name,
                "bandwidth_multiplier": float(multiplier),
                "bandwidth_m": float(configuration["bandwidth_m"]),
                "maximum_distance_m": float(
                    configuration["maximum_distance_m"]
                ),
                "bandwidth_used_by_method": bool(
                    method_name == "SLCQR"
                ),
                "metric": metric,
                "n_layouts": int(len(layout_mean_effects)),
                "n_geolocation_realizations_per_layout": int(
                    N_GEOLOCATION_REALIZATIONS
                ),
                "n_paired_evaluations": int(len(differences)),
                "value_0m_mean": stats_0m["mean"],
                "value_0m_std": stats_0m["std"],
                "value_0m_median": stats_0m["median"],
                "value_10m_mean": stats_10m["mean"],
                "value_10m_std": stats_10m["std"],
                "value_10m_median": stats_10m["median"],
                "paired_difference_mean": hierarchical_mean_effect,
                "paired_difference_std": difference_stats["std"],
                "between_layout_std_of_mean_effect": float(
                    layout_mean_effects.std(ddof=1)
                ),
                "mean_within_layout_geolocation_std": float(
                    within_layout_standard_deviations.mean()
                ),
                "paired_difference_median": difference_stats["median"],
                "paired_difference_p10": difference_stats["p10"],
                "paired_difference_p90": difference_stats["p90"],
                "paired_mean_bootstrap_ci_lower": ci_lower,
                "paired_mean_bootstrap_ci_upper": ci_upper,
                "bootstrap_structure": "layouts_then_shifts_within_layout",
                "bootstrap_confidence_level": BOOTSTRAP_CONFIDENCE_LEVEL,
                "bootstrap_n_resamples": BOOTSTRAP_N_RESAMPLES,
            }
        )

paired_effect_summary = pd.DataFrame(paired_effect_rows)


# Mechanism summaries use one row per layout-by-shift pair and error level
# because these diagnostics describe the geolocation mechanism itself.
MECHANISM_METRICS = (
    "n_tracks",
    "gedi_candidates_available",
    "gedi_paired_candidates_available",
    "n_displaced_outside_domain",
    "n_displaced_over_water",
    "n_displaced_without_calibration_match",
    "n_valid_after_displacement",
    "fraction_invalid_after_displacement",
    "mean_realized_track_error_m",
    "maximum_realized_track_error_m",
    "mean_absolute_response_change_m",
    "median_absolute_response_change_m",
    "fraction_response_cell_changed",
    "mean_score_change",
    "median_score_change",
    "fraction_scores_increased",
    "mean_actual_cell_match_distance_m",
    "maximum_actual_cell_match_distance_m",
)
mechanism_data = results.drop_duplicates(
    subset=["repetition", "geolocation_sigma_m"]
)
mechanism_rows = []
for sigma_m, group in mechanism_data.groupby("geolocation_sigma_m", sort=True):
    row = {
        "geolocation_sigma_m": float(sigma_m),
        "n_layouts": int(group["layout"].nunique()),
        "n_geolocation_realizations_per_layout": int(
            N_GEOLOCATION_REALIZATIONS
        ),
        "n_paired_evaluations": int(group["repetition"].nunique()),
    }
    for metric in MECHANISM_METRICS:
        values = pd.to_numeric(group[metric], errors="coerce").to_numpy()
        for statistic, value in distribution_statistics(values).items():
            row[f"{metric}_{statistic}"] = value
    mechanism_rows.append(row)

mechanism_summary = pd.DataFrame(mechanism_rows)
mechanism_path = OUTPUT_DIRECTORY / "mechanism_summary.csv"
mechanism_summary.to_csv(mechanism_path, index=False)


# %% 8. Table 3 and console summary

# Table 3 reports SLCQR at the reference bandwidth (b = h_geo).
TABLE3_METRICS = ("availability", "coverage", "mean_width", "interval_score")
table3 = paired_effect_summary.loc[
    np.isclose(paired_effect_summary["bandwidth_multiplier"], 1.0)
    & paired_effect_summary["metric"].isin(TABLE3_METRICS),
    [
        "metric",
        "bandwidth_m",
        "n_layouts",
        "n_geolocation_realizations_per_layout",
        "value_0m_mean",
        "value_10m_mean",
        "paired_difference_mean",
        "paired_mean_bootstrap_ci_lower",
        "paired_mean_bootstrap_ci_upper",
    ],
].reset_index(drop=True)
table3.to_csv(OUTPUT_DIRECTORY / "table3.csv", index=False)

print("\nTable 3 (SLCQR, b = h_geo): no error, with error, paired change [95% CI]")
for _, row in table3.iterrows():
    scale = 100.0 if row.metric in ("availability", "coverage") else 1.0
    print(f"{row.metric:<15} {scale * row.value_0m_mean:8.2f} {scale * row.value_10m_mean:8.2f} "
          f"{scale * row.paired_difference_mean:+7.2f} "
          f"[{scale * row.paired_mean_bootstrap_ci_lower:.2f}, {scale * row.paired_mean_bootstrap_ci_upper:.2f}]")
changed = mechanism_summary.loc[
    mechanism_summary["geolocation_sigma_m"].eq(10.0), "fraction_response_cell_changed_mean"
].item()
print(f"\nDisplaced footprints that received a new canopy height: {100 * changed:.0f}%")
print(f"Completed in {(time.perf_counter() - experiment_start) / 60.0:.1f} min.")

