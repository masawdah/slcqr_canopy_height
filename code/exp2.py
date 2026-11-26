"""Experiment 2: spatial sampling design of the calibration data.

For a fixed calibration size n, does the spatial layout of the calibration
points change the performance of SLCQR (Section 3.4.2 of the paper)?

Five designs (uniform random, spatially balanced, clustered, unsampled region,
GEDI-like tracks) are drawn 30 times each at n = 100, 200 and 300. Layouts are
nested: the n = 100 layout is a subset of the n = 200 layout, which is a subset
of the n = 300 layout. SLCQR (b = h_geo) is evaluated on the fixed test set.

Run from reproduce_paper.ipynb (``%run -i code/exp2.py``) after the cells that
define: scores, cal_coords, test_coords, lower_quantile_te, upper_quantile_te,
y_test_np, h_geo, effective_range, alpha, data_model, test_df, p95_raster,
grid_transform.

Outputs (results/exp2/)
    table2.csv                              Table 2: availability, operational
                                            coverage and coverage, mean and SD
                                            over 30 layouts (%)
    nested_calibration_membership.csv.gz    calibration points of every layout
    representative_realizations.csv         layout shown for each design
    representative_pointwise_results.csv.gz availability and coverage of that
                                            layout at every test location
                                            (Figures 9, B.18, B.19)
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
from slcqr import distance_local_cqr, make_spatial_grid_regions


# %% 1. Settings

# Final one-pass comparison. The largest requested size must remain below the
# number of valid land footprints supplied by every simulated one-pass layout.
CALIBRATION_SAMPLE_SIZES = tuple(
    int(v) for v in os.environ.get("EXP2_SAMPLE_SIZES", "100,200,300").split(",")
)
N_REPETITIONS = 30
RANDOM_SEED = 20260908

DESIGN_NAMES = (
    "Uniform random",
    "Spatially balanced",
    "Clustered",
    "Artificial gap",
    "GEDI-like tracks",
)

METHOD_NAMES = ("SLCQR",)

# Spatial-design settings
N_CLUSTERS = 8
REGION_CELL_SIZE_M = 1000.0
# Fixed spatial-balance strata.  This is a physical 1 km x 1 km grid,
# distinct from the coarser regional diagnostic grid above.
SPATIAL_BALANCE_CELL_SIZE_M = 1000.0
MINIMUM_REGION_TEST_COUNT = 50
MINIMUM_REGION_AVAILABLE_COUNT = 30

# The central gap is wider than the kernel's maximum search distance. Its
# central core therefore has no direct local calibration support when empty.
GAP_CORE_MARGIN_M = 250.0

# GEDI-like geometry. These describe the sampling layout, not geolocation
# uncertainty; coordinate error will be introduced in a later experiment.
# This final configuration deliberately permits one offset pass only. If a
# realization supplies fewer land footprints than a requested fixed size, the
# script stops instead of silently adding another pass or non-track points.
GEDI_CROSS_TRACK_SPACING_M = 600.0
GEDI_ALONG_TRACK_SPACING_M = 60.0
GEDI_MAXIMUM_PASSES = 1

TARGET_COLUMN = "FCH_p95"
LANDCOVER_COLUMN = "DW_dominant_class"
OUTPUT_DIRECTORY = Path(os.environ.get("EXP2_OUTPUT_DIRECTORY", "../results/exp2"))
OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)


# %% 2. Validate the notebook variables

REQUIRED_OBJECTS = (
    "scores",
    "cal_coords",
    "test_coords",
    "lower_quantile_te",
    "upper_quantile_te",
    "y_test_np",
    "h_geo",
    "effective_range",
    "alpha",
    "data_model",
    "test_df",
    "p95_raster",
    "grid_transform",
)

missing_objects = [name for name in REQUIRED_OBJECTS if name not in globals()]
if missing_objects:
    raise NameError(
        "Run the preceding notebook cells first. Missing objects: "
        f"{missing_objects}"
    )

scores_array = np.asarray(scores, dtype=float).reshape(-1)
calibration_coordinates = np.asarray(cal_coords, dtype=float)
test_coordinates = np.asarray(test_coords, dtype=float)
original_lower = np.asarray(lower_quantile_te, dtype=float).reshape(-1)
original_upper = np.asarray(upper_quantile_te, dtype=float).reshape(-1)
y_test_array = np.asarray(y_test_np, dtype=float).reshape(-1)

alpha_value = float(alpha)
target_coverage = 1.0 - alpha_value
calibration_bandwidth_m = float(h_geo)
maximum_calibration_distance_m = float(effective_range)

n_dense = len(scores_array)
n_test = len(y_test_array)
sample_sizes = tuple(sorted({int(n) for n in CALIBRATION_SAMPLE_SIZES}))

if calibration_coordinates.shape != (n_dense, 2):
    raise ValueError("cal_coords must have shape (len(scores), 2).")
if test_coordinates.shape != (n_test, 2):
    raise ValueError("test_coords must have shape (len(y_test_np), 2).")
if not (len(original_lower) == len(original_upper) == n_test):
    raise ValueError("The test response, bounds, and coordinates are misaligned.")
if any(n <= 0 or n > n_dense for n in sample_sizes):
    raise ValueError("Every calibration size must lie between 1 and len(scores).")
if N_REPETITIONS < 2:
    raise ValueError("Use at least two repetitions for a design experiment.")
if N_CLUSTERS < 2 or N_CLUSTERS > min(sample_sizes):
    raise ValueError("N_CLUSTERS must be between 2 and the smallest sample size.")
if not 0.0 < alpha_value < 1.0:
    raise ValueError("alpha must lie strictly between zero and one.")
if calibration_bandwidth_m <= 0 or maximum_calibration_distance_m <= 0:
    raise ValueError("h_geo and effective_range must be strictly positive.")
if np.any(original_lower > original_upper):
    raise ValueError("The original QR intervals contain quantile crossing.")
if not np.isfinite(scores_array).all():
    raise ValueError("scores contains NaN or infinite values.")
if not np.isfinite(calibration_coordinates).all():
    raise ValueError("cal_coords contains NaN or infinite values.")
if not np.isfinite(test_coordinates).all():
    raise ValueError("test_coords contains NaN or infinite values.")
if not np.isfinite(y_test_array).all() or not np.isfinite(original_lower).all() or not np.isfinite(original_upper).all():
    raise ValueError("Test responses and QR bounds must be finite.")



# %% 3. Align the test observations with the non-water raster domain

if not isinstance(data_model, pd.DataFrame):
    raise TypeError("data_model must be a pandas DataFrame.")
if not isinstance(test_df, pd.DataFrame):
    raise TypeError("test_df must be a pandas DataFrame.")

required_map_columns = {
    "row",
    "column",
    TARGET_COLUMN,
    LANDCOVER_COLUMN,
}
missing_data_columns = required_map_columns.difference(data_model.columns)
missing_test_columns = required_map_columns.difference(test_df.columns)
if missing_data_columns:
    raise KeyError(
        f"data_model is missing columns: {sorted(missing_data_columns)}"
    )
if missing_test_columns:
    raise KeyError(
        f"test_df is missing columns: {sorted(missing_test_columns)}"
    )
if len(test_df) != n_test:
    raise ValueError("test_df and y_test_np must have equal lengths.")
if test_df[["row", "column"]].duplicated().any():
    raise ValueError("test_df contains duplicated raster cells.")
if not np.allclose(
    y_test_array,
    test_df[TARGET_COLUMN].to_numpy(dtype=float),
    equal_nan=True,
):
    raise ValueError(
        "y_test_np is not aligned with test_df. Recreate both from the "
        "same ordered test split before generating maps."
    )

raster_shape = np.asarray(p95_raster).shape
if len(raster_shape) != 2:
    raise ValueError("p95_raster must be two-dimensional.")

analysis_land_data = (
    data_model.loc[
        data_model[LANDCOVER_COLUMN].notna()
        & data_model[LANDCOVER_COLUMN].ne(0)
    ]
    .copy()
    .reset_index(drop=True)
)
if analysis_land_data.empty:
    raise ValueError("No non-water cells remain in data_model.")
if analysis_land_data[["row", "column"]].duplicated().any():
    raise ValueError("The retained land domain contains duplicated cells.")

land_rows = analysis_land_data["row"].to_numpy(dtype=int)
land_columns = analysis_land_data["column"].to_numpy(dtype=int)
test_rows = test_df["row"].to_numpy(dtype=int)
test_columns = test_df["column"].to_numpy(dtype=int)

for name, rows, columns in (
    ("land", land_rows, land_columns),
    ("test", test_rows, test_columns),
):
    if (
        rows.min() < 0
        or columns.min() < 0
        or rows.max() >= raster_shape[0]
        or columns.max() >= raster_shape[1]
    ):
        raise IndexError(f"The {name} row/column indices leave p95_raster.")

valid_land_mask = np.zeros(raster_shape, dtype=bool)
valid_land_mask[land_rows, land_columns] = True
if not np.all(valid_land_mask[test_rows, test_columns]):
    raise ValueError("Some test observations fall outside the land mask.")
if test_df[LANDCOVER_COLUMN].eq(0).any():
    raise ValueError("test_df contains water cells.")


# %% 4. Coordinate system, regions and unsampled region

# Principal axes make the definitions independent of map rotation.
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
test_centered = test_coordinates - coordinate_center
test_along = test_centered @ along_axis

gap_center_along = float(np.median(calibration_along))
gap_half_width_m = maximum_calibration_distance_m + GAP_CORE_MARGIN_M

calibration_in_gap = (
    np.abs(calibration_along - gap_center_along) <= gap_half_width_m
)
outside_gap_indices = np.flatnonzero(~calibration_in_gap)

test_in_gap = np.abs(test_along - gap_center_along) <= gap_half_width_m
test_in_gap_core = (
    np.abs(test_along - gap_center_along) <= GAP_CORE_MARGIN_M
)

if len(outside_gap_indices) < max(sample_sizes):
    raise ValueError(
        "Too few calibration points remain outside the artificial gap. "
        "Reduce GAP_CORE_MARGIN_M or the requested sample sizes."
    )
if test_in_gap_core.sum() == 0:
    raise ValueError("The artificial-gap core contains no test observations.")

region_origin = tuple(test_coordinates.min(axis=0))
region_labels = make_spatial_grid_regions(
    test_coordinates,
    cell_size=REGION_CELL_SIZE_M,
    origin=region_origin,
)

calibration_tree = cKDTree(calibration_coordinates)

# Estimate the native spacing only to prevent ideal GEDI shots over water or
# outside the land domain from snapping to a distant calibration location.
nearest_distances, _ = calibration_tree.query(calibration_coordinates, k=2)
native_spacing_m = float(np.median(nearest_distances[:, 1]))
gedi_snap_tolerance_m = max(2.5 * native_spacing_m, 25.0)


# %% 5. Calibration-design generators

def uniform_random_indices(n, rng):
    return np.sort(rng.choice(n_dense, size=n, replace=False))


def spatially_balanced_indices(n, rng):
    """Sample from fixed 1-km cells while maintaining spatial balance.

    The study extent is partitioned into physical 1,000 m x 1,000 m cells.
    When the requested sample size exceeds the number of occupied cells, one
    point is first selected from every occupied cell and the remaining points
    are allocated across cells in proportion to the available calibration
    points (largest-remainder allocation). Thus, the design does not silently
    revert to an unconstrained random sample when the study area has fewer
    than ``n`` occupied 1-km cells.
    """
    if SPATIAL_BALANCE_CELL_SIZE_M <= 0:
        raise ValueError("SPATIAL_BALANCE_CELL_SIZE_M must be positive.")

    x = calibration_coordinates[:, 0]
    y = calibration_coordinates[:, 1]
    x_bin = np.floor(
        (x - float(x.min())) / SPATIAL_BALANCE_CELL_SIZE_M
    ).astype(np.int64)
    y_bin = np.floor(
        (y - float(y.min())) / SPATIAL_BALANCE_CELL_SIZE_M
    ).astype(np.int64)
    cell_keys = np.column_stack((x_bin, y_bin))

    cells = {}
    for index, key in enumerate(map(tuple, cell_keys)):
        cells.setdefault(key, []).append(int(index))
    occupied_keys = list(cells)

    # If fewer points than occupied cells are requested, choose well-spread
    # cells using farthest-point traversal of their cell centroids.
    if n < len(occupied_keys):
        centroids = np.asarray(
            [calibration_coordinates[cells[key]].mean(axis=0)
             for key in occupied_keys]
        )
        first = int(rng.integers(len(occupied_keys)))
        chosen_positions = [first]
        min_dist2 = np.sum((centroids - centroids[first]) ** 2, axis=1)
        min_dist2[first] = -np.inf
        while len(chosen_positions) < n:
            # Tiny random jitter only resolves exact ties reproducibly.
            score = min_dist2 + rng.uniform(0.0, 1e-6, len(min_dist2))
            next_position = int(np.argmax(score))
            chosen_positions.append(next_position)
            new_dist2 = np.sum(
                (centroids - centroids[next_position]) ** 2, axis=1
            )
            min_dist2 = np.minimum(min_dist2, new_dist2)
            min_dist2[chosen_positions] = -np.inf
        chosen_keys = [occupied_keys[position] for position in chosen_positions]
        spatially_balanced_indices.occupied_cells = len(occupied_keys)
        spatially_balanced_indices.cell_size_m = SPATIAL_BALANCE_CELL_SIZE_M
        spatially_balanced_indices.fallback_points = 0
        return np.sort(np.asarray(
            [int(rng.choice(cells[key])) for key in chosen_keys], dtype=int
        ))

    # At least one point per occupied cell.  This is followed by a
    # proportional allocation of the remaining slots, rather than sampling
    # all remaining points without regard to the grid.
    selected = [int(rng.choice(cells[key])) for key in occupied_keys]
    remaining_slots = n - len(selected)
    if remaining_slots > 0:
        capacities = np.asarray(
            [len(cells[key]) - 1 for key in occupied_keys], dtype=int
        )
        total_capacity = int(capacities.sum())
        if remaining_slots > total_capacity:
            raise ValueError("The calibration pool cannot supply the requested sample.")
        raw = remaining_slots * capacities / max(total_capacity, 1)
        allocation = np.floor(raw).astype(int)
        allocation = np.minimum(allocation, capacities)
        remainder = remaining_slots - int(allocation.sum())
        fractional_order = np.argsort(-(raw - allocation))
        for position in fractional_order:
            if remainder == 0:
                break
            if allocation[position] < capacities[position]:
                allocation[position] += 1
                remainder -= 1

        for key, extra_count in zip(occupied_keys, allocation):
            if extra_count <= 0:
                continue
            chosen = set(selected)
            available = np.asarray(
                [index for index in cells[key] if index not in chosen],
                dtype=int,
            )
            selected.extend(
                int(index) for index in rng.choice(
                    available, size=int(extra_count), replace=False
                )
            )

    spatially_balanced_indices.occupied_cells = len(occupied_keys)
    spatially_balanced_indices.cell_size_m = SPATIAL_BALANCE_CELL_SIZE_M
    spatially_balanced_indices.fallback_points = 0
    return np.sort(np.asarray(selected, dtype=int))


def clustered_indices(n, rng):
    """Select the n points nearest to several randomly located centres."""
    centre_indices = rng.choice(n_dense, size=N_CLUSTERS, replace=False)
    centre_tree = cKDTree(calibration_coordinates[centre_indices])
    distance_to_cluster, _ = centre_tree.query(calibration_coordinates, k=1)

    # Small random jitter makes ties reproducible but avoids directional bias.
    tie_breaker = rng.uniform(0.0, 1e-8, size=n_dense)
    selected = np.argpartition(distance_to_cluster + tie_breaker, n - 1)[:n]
    return np.sort(selected.astype(int))


def artificial_gap_indices(n, rng):
    """Select n observations outside the fixed central gap."""
    return np.sort(rng.choice(outside_gap_indices, size=n, replace=False))


def gedi_like_indices(n, rng):
    """GEDI-like tracks (shared design in gedi_like_design.py).

    One pass at the GEDI ground-track heading, 600 m x 60 m spacing; the target
    size is reached by removing contiguous 10-shot segments in random order.
    The removal order is kept so that smaller sizes are nested subsets.
    """
    gedi_pass = build_gedi_like_pass(
        rng, calibration_coordinates, calibration_tree, gedi_snap_tolerance_m,
        along_spacing_m=GEDI_ALONG_TRACK_SPACING_M,
        cross_spacing_m=GEDI_CROSS_TRACK_SPACING_M,
    )
    selected, _ = select_layout(gedi_pass, n)
    gedi_like_indices.passes_used = 1
    gedi_like_indices.candidates_available = gedi_pass["candidates_available"]
    gedi_like_indices.keep_order = np.asarray(gedi_pass["keep_order"][:n], dtype=int)
    return np.sort(selected)


DESIGN_FUNCTIONS = {
    "Uniform random": uniform_random_indices,
    "Spatially balanced": spatially_balanced_indices,
    "Clustered": clustered_indices,
    "Artificial gap": artificial_gap_indices,
    "GEDI-like tracks": gedi_like_indices,
}


def spatially_spread_nested_order(indices):
    """Order a parent layout so every prefix remains spatially dispersed."""
    indices = np.asarray(indices, dtype=int)
    coordinates = calibration_coordinates[indices]
    n_points = len(indices)
    order = np.empty(n_points, dtype=int)
    selected = np.zeros(n_points, dtype=bool)

    # A deterministic central starting point followed by farthest-point
    # traversal yields nested, spatially dispersed prefixes.
    centre = coordinates.mean(axis=0)
    first = int(np.argmin(np.sum((coordinates - centre) ** 2, axis=1)))
    order[0] = first
    selected[first] = True
    minimum_squared_distance = np.sum(
        (coordinates - coordinates[first]) ** 2, axis=1
    )
    minimum_squared_distance[first] = -np.inf

    for position in range(1, n_points):
        next_position = int(np.argmax(minimum_squared_distance))
        order[position] = next_position
        selected[next_position] = True
        new_squared_distance = np.sum(
            (coordinates - coordinates[next_position]) ** 2, axis=1
        )
        minimum_squared_distance = np.minimum(
            minimum_squared_distance, new_squared_distance
        )
        minimum_squared_distance[selected] = -np.inf

    return indices[order]


# %% 6. SLCQR construction and evaluation

def build_cqr_results(calibration_indices):
    """Apply SLCQR to the selected fixed-size calibration subset."""
    indices = np.asarray(calibration_indices, dtype=int)
    subset_scores = scores_array[indices]
    subset_coordinates = calibration_coordinates[indices]

    distance_result = distance_local_cqr(
        scores=subset_scores,
        cal_coords=subset_coordinates,
        test_coords=test_coordinates,
        lower_test=original_lower,
        upper_test=original_upper,
        alpha=alpha_value,
        bandwidth=calibration_bandwidth_m,
        maximum_distance=maximum_calibration_distance_m,
        test_weight=1.0,
    )

    return {
        "SLCQR": distance_result,
    }


def regional_diagnostics(lower, upper):
    available = np.isfinite(lower) & np.isfinite(upper) & (lower <= upper)
    covered = (y_test_array >= lower) & (y_test_array <= upper)

    absolute_errors = []
    region_coverages = []

    for region_name in np.unique(region_labels):
        region_mask = region_labels == region_name
        region_available = region_mask & available

        if region_mask.sum() < MINIMUM_REGION_TEST_COUNT:
            continue
        if region_available.sum() < MINIMUM_REGION_AVAILABLE_COUNT:
            continue

        region_coverage = float(covered[region_available].mean())
        region_coverages.append(region_coverage)
        absolute_errors.append(abs(region_coverage - target_coverage))

    if not region_coverages:
        return np.nan, np.nan

    return float(np.mean(absolute_errors)), float(np.min(region_coverages))


def evaluate_result(
    method_name,
    result,
    design_name,
    n_calibration,
    repetition,
):
    lower = np.asarray(result["lo"], dtype=float).reshape(-1)
    upper = np.asarray(result["hi"], dtype=float).reshape(-1)
    ess = np.asarray(result["ess"], dtype=float).reshape(-1)

    available = np.isfinite(lower) & np.isfinite(upper) & (lower <= upper)
    n_available = int(available.sum())

    if n_available:
        covered_available = (
            (y_test_array[available] >= lower[available])
            & (y_test_array[available] <= upper[available])
        )
        coverage_available = float(covered_available.mean())
    else:
        coverage_available = np.nan

    gap_available = available & test_in_gap_core
    n_gap_available = int(gap_available.sum())
    gap_coverage = (
        float(
            np.mean(
                (y_test_array[gap_available] >= lower[gap_available])
                & (y_test_array[gap_available] <= upper[gap_available])
            )
        )
        if n_gap_available
        else np.nan
    )

    mean_absolute_local_error, worst_region_coverage = regional_diagnostics(
        lower,
        upper,
    )

    finite_ess = ess[np.isfinite(ess)]

    return {
        "n_calibration": int(n_calibration),
        "design": design_name,
        "method": method_name,
        "repetition": int(repetition),
        "availability": n_available / n_test,
        "coverage": coverage_available,
        "mean_absolute_regional_error": mean_absolute_local_error,
        "worst_region_coverage": worst_region_coverage,
        "gap_core_availability": n_gap_available / int(test_in_gap_core.sum()),
        "gap_core_coverage": gap_coverage,
        "median_local_ess": (
            float(np.median(finite_ess)) if len(finite_ess) else np.nan
        ),
    }


# %% 7. Run the repeated fixed-size comparisons

# Generate one parent layout at the largest calibration size for every
# design-by-repetition pair. Smaller samples are nested subsets of that parent:
# n=100 is contained in n=200, which is contained in n=300.
largest_sample_size = max(sample_sizes)
nested_samples = {}
nested_metadata = {}

for design_index, design_name in enumerate(DESIGN_NAMES):
    design_function = DESIGN_FUNCTIONS[design_name]
    for repetition in range(N_REPETITIONS):
        seed = RANDOM_SEED + 10_000 * design_index + repetition
        rng = np.random.default_rng(seed)
        parent_indices = design_function(largest_sample_size, rng)
        if len(parent_indices) != largest_sample_size:
            raise RuntimeError(
                f"{design_name} returned {len(parent_indices)} parent points "
                f"instead of {largest_sample_size}."
            )

        if design_name == "Spatially balanced":
            ordered_parent = spatially_spread_nested_order(parent_indices)
        elif design_name == "GEDI-like tracks":
            # Nested by segment removal: the first n shots are the layout at n.
            ordered_parent = gedi_like_indices.keep_order
        else:
            ordered_parent = rng.permutation(parent_indices)

        gedi_passes_used = (
            int(gedi_like_indices.passes_used)
            if design_name == "GEDI-like tracks"
            else np.nan
        )
        gedi_candidates_available = (
            int(gedi_like_indices.candidates_available)
            if design_name == "GEDI-like tracks"
            else np.nan
        )
        for n_calibration in sample_sizes:
            key = (n_calibration, design_name, repetition)
            nested_samples[key] = np.sort(
                ordered_parent[:n_calibration].astype(int)
            )
            nested_metadata[key] = {
                "parent_seed": int(seed),
                "parent_sample_size": int(largest_sample_size),
                "gedi_passes_used": gedi_passes_used,
                "gedi_candidates_available": gedi_candidates_available,
            }

nested_membership_rows = []
for (n_calibration, design_name, repetition), indices in nested_samples.items():
    metadata = nested_metadata[(n_calibration, design_name, repetition)]
    nested_membership_rows.append(
        pd.DataFrame(
            {
                "n_calibration": n_calibration,
                "design": design_name,
                "repetition": repetition,
                "parent_seed": metadata["parent_seed"],
                "calibration_pool_index": indices,
            }
        )
    )
pd.concat(nested_membership_rows, ignore_index=True).to_csv(
    OUTPUT_DIRECTORY / "nested_calibration_membership.csv.gz",
    index=False,
    compression="gzip",
)

result_rows = []
geometry_rows = []
representative_candidates = {}
experiment_start = time.perf_counter()

print("\nSLCQR fixed-size spatial-design experiment")
print("------------------------------------")
print(f"Dense calibration pool: {n_dense:,}")
print(f"Fixed test set:         {n_test:,}")
print(f"Calibration sizes:      {sample_sizes}")
print("Nested samples:         100 subset 200 subset 300")
print(f"Repetitions:            {N_REPETITIONS}")
print(f"Target coverage:        {target_coverage:.3f}")
print(f"Distance bandwidth:     {calibration_bandwidth_m:.1f} m")
print(f"Maximum distance:       {maximum_calibration_distance_m:.1f} m")
print(f"GEDI maximum passes:    {GEDI_MAXIMUM_PASSES}")
print(f"Points in fixed gap:    {int(calibration_in_gap.sum()):,}")
print(f"Test points in core:    {int(test_in_gap_core.sum()):,}")

for n_calibration in sample_sizes:
    for design_index, design_name in enumerate(DESIGN_NAMES):
        for repetition in range(N_REPETITIONS):
            nested_key = (n_calibration, design_name, repetition)
            calibration_indices = nested_samples[nested_key]
            metadata = nested_metadata[nested_key]
            gedi_passes_used = metadata["gedi_passes_used"]
            gedi_candidates_available = metadata[
                "gedi_candidates_available"
            ]

            if len(calibration_indices) != n_calibration:
                raise RuntimeError(
                    f"{design_name} returned {len(calibration_indices)} points "
                    f"instead of {n_calibration}."
                )

            # Geometry-only diagnostics for representative-map selection.
            # No response or predictive-performance value is used here.
            nearest_distance = cKDTree(
                calibration_coordinates[calibration_indices]
            ).query(test_coordinates, k=1)[0]
            candidate_key = (n_calibration, design_name, repetition)
            representative_candidates[candidate_key] = {
                "calibration_indices": calibration_indices.copy(),
                "gedi_passes_used": gedi_passes_used,
            }
            geometry_rows.append(
                {
                    "n_calibration": int(n_calibration),
                    "design": design_name,
                    "repetition": int(repetition),
                    "nearest_distance_median_m": float(
                        np.median(nearest_distance)
                    ),
                    "nearest_distance_p90_m": float(
                        np.quantile(nearest_distance, 0.90)
                    ),
                    "fraction_within_maximum_distance": float(
                        np.mean(
                            nearest_distance
                            <= maximum_calibration_distance_m
                        )
                    ),
                }
            )

            started = time.perf_counter()
            cqr_results = build_cqr_results(calibration_indices)

            for method_name in METHOD_NAMES:
                method_result = cqr_results[method_name]
                result_row = evaluate_result(
                    method_name,
                    method_result,
                    design_name,
                    n_calibration,
                    repetition,
                )
                result_row["gedi_passes_used"] = gedi_passes_used
                result_row["gedi_candidates_available"] = (
                    gedi_candidates_available
                )
                result_row["parent_seed"] = metadata["parent_seed"]
                result_row["parent_sample_size"] = metadata[
                    "parent_sample_size"
                ]
                result_rows.append(result_row)

            elapsed = time.perf_counter() - started
            gedi_note = (
                f" | passes={gedi_passes_used}"
                if design_name == "GEDI-like tracks"
                else ""
            )
            print(
                f"n={n_calibration:>5,} | {design_name:<20} | "
                f"rep={repetition + 1:>2}/{N_REPETITIONS} | "
                f"{elapsed:5.1f} s{gedi_note}"
            )

design_results = pd.DataFrame(result_rows)


# %% 8. Select one geometry-representative layout per design

GEOMETRY_FEATURES = (
    "nearest_distance_median_m",
    "nearest_distance_p90_m",
    "fraction_within_maximum_distance",
)

geometry_diagnostics = pd.DataFrame(geometry_rows)
representative_rows = []
representative_keys = {}

for design_name in DESIGN_NAMES:
    parent_group = geometry_diagnostics.loc[
        (geometry_diagnostics["design"] == design_name)
        & (geometry_diagnostics["n_calibration"] == largest_sample_size)
    ].copy()
    feature_matrix = parent_group[list(GEOMETRY_FEATURES)].to_numpy(dtype=float)
    feature_median = np.median(feature_matrix, axis=0)
    feature_scale = np.subtract(
        *np.quantile(feature_matrix, [0.75, 0.25], axis=0)
    )
    informative = feature_scale > np.finfo(float).eps
    standardized_distance = np.zeros(len(parent_group), dtype=float)
    if informative.any():
        standardized_distance = np.sqrt(
            np.sum(
                (
                    (feature_matrix[:, informative]
                     - feature_median[informative])
                    / feature_scale[informative]
                ) ** 2,
                axis=1,
            )
        )

    ranked = parent_group.assign(
        geometry_distance_to_median=standardized_distance
    ).sort_values(
        ["geometry_distance_to_median", "repetition"], kind="stable"
    )
    selected = ranked.iloc[0]
    selected_repetition = int(selected["repetition"])
    for n_calibration in sample_sizes:
        selected_key = (
            int(n_calibration), design_name, selected_repetition
        )
        representative_keys[(int(n_calibration), design_name)] = selected_key
        selected_row = geometry_diagnostics.loc[
            (geometry_diagnostics["n_calibration"] == n_calibration)
            & (geometry_diagnostics["design"] == design_name)
            & (geometry_diagnostics["repetition"] == selected_repetition)
        ].iloc[0].to_dict()
        selected_row["parent_geometry_distance_to_median"] = float(
            selected["geometry_distance_to_median"]
        )
        selected_row["selection_rule"] = (
            "Choose the n=max parent closest to its design-specific median "
            "geometry, then use the same nested parent at every sample size"
        )
        selected_row["geometry_features"] = "; ".join(GEOMETRY_FEATURES)
        representative_rows.append(selected_row)

representative_realizations = pd.DataFrame(representative_rows)
representative_realizations.to_csv(
    OUTPUT_DIRECTORY / "representative_realizations.csv", index=False
)


# %% 9. Pointwise results of the representative layouts

# Representative realizations retain the actual pointwise outcome from
# one calibration layout. Selection used geometry alone in Section 7b.
representative_results = {}
representative_point_rows = []
for mapped_n in sample_sizes:
    representative_results[mapped_n] = {}
    for design_name in DESIGN_NAMES:
        selected_key = representative_keys[(mapped_n, design_name)]
        candidate = representative_candidates[selected_key]
        calibration_indices = candidate["calibration_indices"]
        result = build_cqr_results(calibration_indices)["SLCQR"]
        lower = np.asarray(result["lo"], dtype=float).reshape(-1)
        upper = np.asarray(result["hi"], dtype=float).reshape(-1)
        available = (
            np.isfinite(lower)
            & np.isfinite(upper)
            & (lower <= upper)
        )
        covered = (
            available
            & (y_test_array >= lower)
            & (y_test_array <= upper)
        )
        representative_results[mapped_n][design_name] = {
            "calibration_indices": calibration_indices,
            "repetition": selected_key[2],
            "available": available,
            "covered": covered,
        }
        representative_point_rows.append(
            pd.DataFrame(
                {
                    "n_calibration": mapped_n,
                    "design": design_name,
                    "representative_repetition": selected_key[2],
                    "test_id": np.arange(n_test),
                    "easting": test_coordinates[:, 0],
                    "northing": test_coordinates[:, 1],
                    "available": available,
                    "covered": np.where(available, covered, np.nan),
                }
            )
        )

pd.concat(representative_point_rows, ignore_index=True).to_csv(
    OUTPUT_DIRECTORY / "representative_pointwise_results.csv.gz",
    index=False,
    compression="gzip",
)


# %% 10. Table 2: availability, operational coverage and coverage

# Operational coverage = availability x conditional coverage (0 when no
# interval is available). Conditional coverage is defined only for layouts
# with at least one available interval.
table_input = design_results.assign(
    operational_coverage=np.where(
        design_results["availability"].gt(0),
        design_results["availability"] * design_results["coverage"],
        0.0,
    )
)
table_rows = []
for (n_calibration, design_name, method_name), group in table_input.groupby(
    ["n_calibration", "design", "method"], sort=False
):
    conditional = group["coverage"].dropna()
    table_rows.append({
        "n_calibration": n_calibration,
        "design": design_name,
        "method": method_name,
        "n_layouts": len(group),
        "availability_mean_pct": 100 * group["availability"].mean(),
        "availability_sd_pct": 100 * group["availability"].std(ddof=1),
        "operational_coverage_mean_pct": 100 * group["operational_coverage"].mean(),
        "operational_coverage_sd_pct": 100 * group["operational_coverage"].std(ddof=1),
        "coverage_mean_pct": 100 * conditional.mean(),
        "coverage_sd_pct": 100 * conditional.std(ddof=1),
        "n_layouts_with_available_intervals": int(conditional.notna().sum()),
    })
table2 = pd.DataFrame(table_rows)
table2.to_csv(OUTPUT_DIRECTORY / "table2.csv", index=False)

print("\nTable 2 (mean +/- SD over layouts, %)")
for _, row in table2.iterrows():
    print(f"n={row.n_calibration:>3} | {row.design:<20} | "
          f"availability {row.availability_mean_pct:5.1f} +/- {row.availability_sd_pct:4.1f} | "
          f"operational {row.operational_coverage_mean_pct:5.1f} +/- {row.operational_coverage_sd_pct:4.1f} | "
          f"coverage {row.coverage_mean_pct:5.1f} +/- {row.coverage_sd_pct:4.1f}")
print(f"\nCompleted in {(time.perf_counter() - experiment_start) / 60:.1f} min.")
