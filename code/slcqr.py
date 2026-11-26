"""Global and spatially local conformalized quantile regression (GCQR, SLCQR).

Functions used by the experiments:
    global_conformal_correction  GCQR correction from all calibration scores
    distance_local_cqr           SLCQR: distance-weighted local correction
    pointwise_interval_score     interval score of each prediction interval
    make_spatial_grid_regions    square regions used for regional diagnostics
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial import cKDTree



def _as_numpy(values: Any, *, name: str) -> np.ndarray:
    """Convert a NumPy array or PyTorch tensor to a NumPy array."""
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        raise ValueError(f"{name} must not be empty.")
    return array


def _as_1d(values: Any, *, name: str) -> np.ndarray:
    """Return a numeric input as a one-dimensional array."""
    return _as_numpy(values, name=name).reshape(-1)


def _as_labels(values: Any, *, name: str) -> np.ndarray:
    """Return region or design labels without coercing them to numbers."""
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    labels = np.asarray(values).reshape(-1)
    if labels.size == 0:
        raise ValueError(f"{name} must not be empty.")
    return labels


def _as_coordinates(values: Any, *, name: str) -> np.ndarray:
    """Validate a coordinate matrix with shape (n_observations, n_dimensions)."""
    coordinates = _as_numpy(values, name=name)
    if coordinates.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional coordinate matrix.")
    if not np.isfinite(coordinates).all():
        raise ValueError(f"{name} contains NaN or infinite coordinates.")
    return coordinates


def _require_equal_lengths(**arrays: np.ndarray) -> None:
    """Raise a helpful error when observation arrays have different lengths."""
    lengths = {name: len(array) for name, array in arrays.items()}
    if len(set(lengths.values())) != 1:
        details = ", ".join(f"{name}={length}" for name, length in lengths.items())
        raise ValueError(f"Inputs must have equal lengths; received {details}.")


def cqr_nonconformity_scores(
    y_cal: Any,
    lower_cal: Any,
    upper_cal: Any,
) -> np.ndarray:
    """Calculate CQR scores max(lower - y, y - upper)."""
    y = _as_1d(y_cal, name="y_cal")
    lower = _as_1d(lower_cal, name="lower_cal")
    upper = _as_1d(upper_cal, name="upper_cal")
    _require_equal_lengths(y_cal=y, lower_cal=lower, upper_cal=upper)

    if not (
        np.isfinite(y).all()
        and np.isfinite(lower).all()
        and np.isfinite(upper).all()
    ):
        raise ValueError("Calibration targets and predictions must be finite.")
    if np.any(lower > upper):
        raise ValueError("Some calibration lower bounds exceed their upper bounds.")

    return np.maximum(lower - y, y - upper)


def empirical_coverage(y_true: Any, lower: Any, upper: Any) -> float:
    """Return the empirical fraction lower <= y_true <= upper."""
    y = _as_1d(y_true, name="y_true")
    lo = _as_1d(lower, name="lower")
    hi = _as_1d(upper, name="upper")
    _require_equal_lengths(y_true=y, lower=lo, upper=hi)
    return float(np.mean((y >= lo) & (y <= hi)))


def pointwise_interval_score(
    y_true: Any,
    lower: Any,
    upper: Any,
    alpha: float,
) -> np.ndarray:
    """Calculate the pointwise Winkler interval score."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between zero and one.")

    y = _as_1d(y_true, name="y_true")
    lo = _as_1d(lower, name="lower")
    hi = _as_1d(upper, name="upper")
    _require_equal_lengths(y_true=y, lower=lo, upper=hi)

    width = hi - lo
    if np.any(width < 0):
        raise ValueError("Some lower interval bounds exceed their upper bounds.")

    lower_penalty = np.where(y < lo, (2.0 / alpha) * (lo - y), 0.0)
    upper_penalty = np.where(y > hi, (2.0 / alpha) * (y - hi), 0.0)
    return width + lower_penalty + upper_penalty


def effective_sample_size(weights: Any) -> float:
    """Kish effective sample size for nonnegative, unnormalized weights."""
    weight_array = _as_1d(weights, name="weights")
    weight_array = weight_array[
        np.isfinite(weight_array) & (weight_array > 0)
    ]
    if len(weight_array) == 0:
        return 0.0

    weight_sum = weight_array.sum()
    squared_weight_sum = np.square(weight_array).sum()
    return float(weight_sum**2 / squared_weight_sum)


def weighted_quantile(values: Any, weights: Any, level: float) -> float:
    """Left-continuous weighted empirical quantile."""
    if not 0 <= level <= 1:
        raise ValueError("level must lie between zero and one.")

    value_array = _as_1d(values, name="values")
    weight_array = _as_1d(weights, name="weights")
    _require_equal_lengths(values=value_array, weights=weight_array)

    valid = (
        np.isfinite(value_array)
        & np.isfinite(weight_array)
        & (weight_array > 0)
    )
    value_array = value_array[valid]
    weight_array = weight_array[valid]

    if len(value_array) == 0:
        return np.inf

    order = np.argsort(value_array, kind="mergesort")
    sorted_values = value_array[order]
    sorted_weights = weight_array[order]
    cumulative_probability = np.cumsum(sorted_weights) / sorted_weights.sum()
    index = np.searchsorted(cumulative_probability, level, side="left")
    index = min(int(index), len(sorted_values) - 1)
    return float(sorted_values[index])


def global_conformal_correction(scores: Any, alpha: float) -> float:
    """Exact split-conformal correction using the kth order statistic."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between zero and one.")

    score_array = _as_1d(scores, name="scores")
    score_array = score_array[np.isfinite(score_array)]
    n_calibration = len(score_array)
    if n_calibration == 0:
        raise ValueError("No finite calibration scores are available.")

    order = int(np.ceil((n_calibration + 1) * (1 - alpha)))
    if order > n_calibration:
        return np.inf

    # The conformal order is one-based; NumPy array indices are zero-based.
    return float(np.partition(score_array, order - 1)[order - 1])


def weighted_conformal_correction(
    scores: Any,
    weights: Any,
    alpha: float,
    *,
    test_weight: float = 1.0,
) -> float:
    """Weighted finite-sample conformal correction.

    The test observation contributes ``test_weight`` at a score of positive
    infinity.  Returning infinity is therefore the mathematically correct
    result when the local calibration weight is insufficient.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between zero and one.")
    if not np.isfinite(test_weight) or test_weight < 0:
        raise ValueError("test_weight must be finite and nonnegative.")

    score_array = _as_1d(scores, name="scores")
    weight_array = _as_1d(weights, name="weights")
    _require_equal_lengths(scores=score_array, weights=weight_array)

    valid = (
        np.isfinite(score_array)
        & np.isfinite(weight_array)
        & (weight_array > 0)
    )
    score_array = score_array[valid]
    weight_array = weight_array[valid]

    calibration_weight = weight_array.sum()
    if calibration_weight <= 0:
        return np.inf

    calibration_quantile_level = (
        (1 - alpha)
        * (calibration_weight + test_weight)
        / calibration_weight
    )
    if calibration_quantile_level > 1:
        return np.inf

    return weighted_quantile(
        score_array,
        weight_array,
        calibration_quantile_level,
    )


def distance_local_cqr(
    scores: Any,
    cal_coords: Any,
    test_coords: Any,
    lower_test: Any,
    upper_test: Any,
    alpha: float,
    bandwidth: float,
    maximum_distance: float,
    *,
    test_weight: float = 1.0,
) -> dict[str, np.ndarray]:
    """Construct Gaussian-kernel, distance-local CQR intervals."""
    score_array = _as_1d(scores, name="scores")
    calibration_coordinates = _as_coordinates(cal_coords, name="cal_coords")
    test_coordinates = _as_coordinates(test_coords, name="test_coords")
    lower = _as_1d(lower_test, name="lower_test")
    upper = _as_1d(upper_test, name="upper_test")

    _require_equal_lengths(
        scores=score_array,
        cal_coords=calibration_coordinates,
    )
    _require_equal_lengths(
        test_coords=test_coordinates,
        lower_test=lower,
        upper_test=upper,
    )
    if calibration_coordinates.shape[1] != test_coordinates.shape[1]:
        raise ValueError("Calibration and test coordinates need equal dimensions.")
    if np.any(lower > upper):
        raise ValueError("Some test lower bounds exceed their upper bounds.")
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("bandwidth must be finite and strictly positive.")
    if not np.isfinite(maximum_distance) or maximum_distance <= 0:
        raise ValueError("maximum_distance must be finite and strictly positive.")

    # Build the tree from the coordinates supplied to this function.  Avoiding
    # a global tree prevents stale-coordinate errors after notebook cells rerun.
    calibration_tree = cKDTree(calibration_coordinates)
    n_test = len(test_coordinates)
    corrections = np.full(n_test, np.inf, dtype=float)
    kernel_ess = np.zeros(n_test, dtype=float)
    neighbour_counts = np.zeros(n_test, dtype=int)

    for test_index, test_location in enumerate(test_coordinates):
        neighbour_indices = np.asarray(
            calibration_tree.query_ball_point(
                test_location,
                r=maximum_distance,
            ),
            dtype=int,
        )
        neighbour_counts[test_index] = len(neighbour_indices)
        if len(neighbour_indices) == 0:
            continue

        coordinate_differences = (
            calibration_coordinates[neighbour_indices] - test_location
        )
        distances = np.linalg.norm(coordinate_differences, axis=1)
        weights = np.exp(-0.5 * np.square(distances / bandwidth))
        local_scores = score_array[neighbour_indices]

        valid = (
            np.isfinite(local_scores)
            & np.isfinite(weights)
            & (weights > 0)
        )
        local_scores = local_scores[valid]
        weights = weights[valid]

        kernel_ess[test_index] = effective_sample_size(weights)
        corrections[test_index] = weighted_conformal_correction(
            local_scores,
            weights,
            alpha,
            test_weight=test_weight,
        )

    return {
        "lo": lower - corrections,
        "hi": upper + corrections,
        "qhat": corrections,
        "ess": kernel_ess,
        "n_within_range": neighbour_counts,
    }


def make_spatial_grid_regions(
    coordinates: Any,
    cell_size: float,
    *,
    origin: tuple[float, float] | None = None,
) -> np.ndarray:
    """Assign two-dimensional coordinates to fixed square geographic regions.

    Supply administrative/ecological region labels directly when they exist.
    This helper is for a reproducible spatial grid when no meaningful region
    system is available.  Use the same origin and cell size across all repeated
    realizations so that regions remain comparable.
    """
    coordinate_array = _as_coordinates(coordinates, name="coordinates")
    if coordinate_array.shape[1] != 2:
        raise ValueError("Spatial grid regions require exactly two coordinates.")
    if not np.isfinite(cell_size) or cell_size <= 0:
        raise ValueError("cell_size must be finite and strictly positive.")

    if origin is None:
        origin_array = coordinate_array.min(axis=0)
    else:
        origin_array = np.asarray(origin, dtype=float)
        if origin_array.shape != (2,) or not np.isfinite(origin_array).all():
            raise ValueError("origin must contain two finite coordinate values.")

    grid_indices = np.floor(
        (coordinate_array - origin_array) / cell_size
    ).astype(int)
    return np.asarray(
        [f"grid_{x_index}_{y_index}" for x_index, y_index in grid_indices],
        dtype=object,
    )
