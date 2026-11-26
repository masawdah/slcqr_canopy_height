"""Shared GEDI-like calibration layout (Experiments 2 and 3).

One pass of parallel tracks at the GEDI ground-track heading of the study
area, 600 m between tracks and 60 m between shots. Each ideal shot is snapped
to the nearest calibration cell within a tolerance (water and off-area shots
are dropped). The target size n is reached by removing contiguous segments of
SEGMENT_SHOTS shots in random order, so remaining shots keep 60 m spacing.

Layouts are nested: the shots kept at n=100 are a subset of those kept at
n=200, which are a subset of those kept at n=300. The same seed gives the same
layout in every script that calls this module.
"""

import numpy as np

HEADING_DEG = 33.0          # ground-track heading, degrees north of east (ascending passes)
ALONG_TRACK_SPACING_M = 60.0
CROSS_TRACK_SPACING_M = 600.0
SEGMENT_SHOTS = 10          # length of each removed segment (10 shots = 600 m)


def build_gedi_like_pass(rng, calibration_coordinates, calibration_tree,
                         snap_tolerance_m, heading_deg=HEADING_DEG,
                         along_spacing_m=ALONG_TRACK_SPACING_M,
                         cross_spacing_m=CROSS_TRACK_SPACING_M,
                         segment_shots=SEGMENT_SHOTS):
    """Build one GEDI-like pass and its segment-removal order.

    Returns a dict with
      keep_order: calibration-pool indices, ordered so that the first n
                  entries are the shots left after removing segments down to n
      keep_tracks: track id of each entry in keep_order
      candidates_available, tracks_available
    """
    coords = np.asarray(calibration_coordinates, dtype=float)
    center = coords.mean(axis=0)
    theta = np.radians(heading_deg)
    along_axis = np.array([np.cos(theta), np.sin(theta)])
    cross_axis = np.array([-np.sin(theta), np.cos(theta)])
    along = (coords - center) @ along_axis
    cross = (coords - center) @ cross_axis

    along_phase = rng.uniform(0.0, along_spacing_m)
    cross_phase = rng.uniform(0.0, cross_spacing_m)
    along_positions = np.arange(along.min() + along_phase, along.max() + 1e-9, along_spacing_m)
    cross_positions = np.arange(cross.min() + cross_phase, cross.max() + 1e-9, cross_spacing_m)

    ideal_along, ideal_cross = np.meshgrid(along_positions, cross_positions, indexing="xy")
    ideal_coords = (center + ideal_along.reshape(-1, 1) * along_axis
                    + ideal_cross.reshape(-1, 1) * cross_axis)
    ideal_tracks = np.repeat(np.arange(len(cross_positions)), len(along_positions))
    ideal_along_values = ideal_along.reshape(-1)

    snap_distance, snapped = calibration_tree.query(ideal_coords, k=1)
    valid = snap_distance <= snap_tolerance_m
    if not np.any(valid):
        raise ValueError("No GEDI-like shots could be matched to calibration cells.")
    dist_v = snap_distance[valid]
    idx_v = snapped[valid].astype(int)
    trk_v = ideal_tracks[valid]
    alo_v = ideal_along_values[valid]

    # Keep the closest ideal shot when two snap to the same cell.
    closest_first = np.argsort(dist_v, kind="stable")
    _, first = np.unique(idx_v[closest_first], return_index=True)
    keep = closest_first[first]
    idx_v, trk_v, alo_v = idx_v[keep], trk_v[keep], alo_v[keep]

    order = np.lexsort((alo_v, trk_v))
    idx_v, trk_v = idx_v[order], trk_v[order]
    _, trk_v = np.unique(trk_v, return_inverse=True)

    # Split every track into consecutive segments (random start per track),
    # then remove the segments in random order.
    segments = []
    for track in np.unique(trk_v):
        positions = np.flatnonzero(trk_v == track)
        offset = int(rng.integers(0, segment_shots))
        cuts = list(range(offset, len(positions), segment_shots))
        bounds = [0] + [c for c in cuts if 0 < c < len(positions)] + [len(positions)]
        for start, stop in zip(bounds[:-1], bounds[1:]):
            segments.append(positions[start:stop])
    removal_sequence = np.concatenate([segments[i] for i in rng.permutation(len(segments))])

    # The last n entries of removal_sequence are the shots left at size n.
    # Reversing gives an order whose prefix of length n is that set; a partly
    # removed segment loses shots from one end, so every cut stays contiguous.
    keep_order = removal_sequence[::-1]
    return {
        "keep_order": idx_v[keep_order],
        "keep_tracks": trk_v[keep_order],
        "candidates_available": int(len(idx_v)),
        "tracks_available": int(len(np.unique(trk_v))),
        "heading_deg": float(heading_deg),
    }


def select_layout(gedi_pass, n):
    """Return the n shots kept from a pass, with track ids renumbered 0..k-1."""
    if n > gedi_pass["candidates_available"]:
        raise ValueError(
            f"The GEDI-like pass has {gedi_pass['candidates_available']} shots, fewer than n={n}."
        )
    indices = np.asarray(gedi_pass["keep_order"][:n], dtype=int)
    tracks = np.asarray(gedi_pass["keep_tracks"][:n], dtype=int)
    _, tracks = np.unique(tracks, return_inverse=True)
    if len(np.unique(indices)) != n:
        raise RuntimeError("GEDI-like selection produced duplicate cells.")
    return indices, tracks
