"""Point-level motion feature extraction.

Computes speed, acceleration, jerk, bearing (spherical + WGS84),
bearing rate, bearing change, and inter-point distances from raw GPS points.

Refactored from: 1_Intial_Setup_Motion_Features/extract_motion_features_gps_data.py
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from .._geo import bearing_spherical, bearing_wgs84, haversine_m, shortest_turn_deg

if TYPE_CHECKING:
    from ..config import ModeDetectConfig

logger = logging.getLogger(__name__)


def extract_point_features(
    df: pd.DataFrame,
    config: ModeDetectConfig,
) -> pd.DataFrame:
    """Compute all point-level motion features for every trip in *df*.

    Expects columns named by ``config.col_*``.  Adds internal columns:
    ``speed_ms``, ``acc_ms2``, ``jerk_ms3``, ``bearing_deg``,
    ``bearing_deg_wgs84``, ``bearing_change_deg_wgs84``,
    ``bearing_rate_deg_wgs84``, ``dist_bp_wgs84``, ``dt``.

    Returns a copy — the input DataFrame is never mutated.
    """
    out = df.copy()

    # Ensure timestamp is datetime
    out[config.col_timestamp] = pd.to_datetime(out[config.col_timestamp])

    # Sort within each trip
    out.sort_values([config.col_trip_key, config.col_timestamp], kind="mergesort", inplace=True)

    # Speed: use provided column or compute from coordinates
    if config.col_speed_kmh and config.col_speed_kmh in out.columns:
        out["speed_ms"] = out[config.col_speed_kmh].astype("float64") / 3.6
    else:
        out["speed_ms"] = _compute_speed_from_coords(out, config)

    # Radians for bearing calculations
    out["_lat_rad"] = np.radians(out[config.col_latitude].astype("float64"))
    out["_lon_rad"] = np.radians(out[config.col_longitude].astype("float64"))

    # Per-trip, per-segment feature computation
    out = _compute_per_trip(out, config)

    # Clean up temporary columns
    out.drop(columns=["_lat_rad", "_lon_rad", "_segment"], errors="ignore", inplace=True)

    return out


def _compute_speed_from_coords(df: pd.DataFrame, config: ModeDetectConfig) -> pd.Series:
    """Fallback: compute speed from consecutive lat/lon + timestamps."""
    lat = df[config.col_latitude].astype("float64")
    lon = df[config.col_longitude].astype("float64")
    ts = df[config.col_timestamp]

    dist = haversine_m(lat.shift(1).values, lon.shift(1).values, lat.values, lon.values)
    dt = ts.diff().dt.total_seconds().values

    speed = np.divide(dist, dt, out=np.full(len(dist), np.nan), where=(dt > 0) & np.isfinite(dt))
    return pd.Series(speed, index=df.index)


def _compute_per_trip(df: pd.DataFrame, config: ModeDetectConfig) -> pd.DataFrame:
    """Compute dt, acceleration, jerk, bearing, bearing rate per trip+segment.

    Fully vectorized — no per-trip Python loop.
    """
    out = df.copy()
    key_col = config.col_trip_key
    ts_col = config.col_timestamp

    # ── Time deltas (zero out at trip boundaries) ─────────────────────
    dt = out[ts_col].diff().dt.total_seconds().values.astype("float64")
    trip_boundary = out[key_col].values[1:] != out[key_col].values[:-1]
    boundary_mask = np.empty(len(dt), dtype=bool)
    boundary_mask[0] = True
    boundary_mask[1:] = trip_boundary
    dt[boundary_mask] = np.nan
    out["dt"] = dt

    # ── Gap-based segment assignment ──────────────────────────────────
    # Per-trip median dt → gap threshold
    valid_dt = np.where(np.isfinite(dt), dt, np.nan)
    trip_ids = out[key_col].values
    median_dt_per_trip = out.groupby(key_col, sort=False)["dt"].transform("median").values
    median_dt_per_trip = np.where(np.isfinite(median_dt_per_trip), median_dt_per_trip, 0)
    max_gap = median_dt_per_trip + config.gap_offset_s
    is_gap = np.where(np.isfinite(dt), dt > max_gap, False)
    # Segments: cumsum of (trip_boundary | gap), so each trip+segment gets a unique id
    out["_segment"] = np.cumsum(boundary_mask | is_gap)

    # ── Null out dt at segment boundaries too ─────────────────────────
    seg_boundary = np.empty(len(out), dtype=bool)
    seg_ids = out["_segment"].values
    seg_boundary[0] = True
    seg_boundary[1:] = seg_ids[1:] != seg_ids[:-1]
    dt[seg_boundary] = np.nan
    out["dt"] = dt

    # ── Acceleration & jerk ───────────────────────────────────────────
    speed = out["speed_ms"].values
    dv = np.empty_like(speed)
    dv[0] = np.nan
    dv[1:] = speed[1:] - speed[:-1]
    dv[seg_boundary] = np.nan

    acc = np.divide(dv, dt, out=np.full(len(dv), np.nan), where=(dt > 0) & np.isfinite(dt))
    out["acc_ms2"] = acc

    da = np.empty_like(acc)
    da[0] = np.nan
    da[1:] = acc[1:] - acc[:-1]
    da[seg_boundary] = np.nan
    out["jerk_ms3"] = np.divide(da, dt, out=np.full(len(da), np.nan), where=(dt > 0) & np.isfinite(dt))

    # ── Bearings ──────────────────────────────────────────────────────
    lat_r = out["_lat_rad"].values
    lon_r = out["_lon_rad"].values
    lat_d = out[config.col_latitude].astype("float64").values
    lon_d = out[config.col_longitude].astype("float64").values

    # Shifted arrays (previous point)
    lat_r_prev = np.empty_like(lat_r); lat_r_prev[0] = np.nan; lat_r_prev[1:] = lat_r[:-1]
    lon_r_prev = np.empty_like(lon_r); lon_r_prev[0] = np.nan; lon_r_prev[1:] = lon_r[:-1]
    lat_d_prev = np.empty_like(lat_d); lat_d_prev[0] = np.nan; lat_d_prev[1:] = lat_d[:-1]
    lon_d_prev = np.empty_like(lon_d); lon_d_prev[0] = np.nan; lon_d_prev[1:] = lon_d[:-1]

    # Bearing (spherical)
    brg = bearing_spherical(lat_r_prev, lon_r_prev, lat_r, lon_r)

    # Bearing (WGS84) + distance
    fwd_az, dist_wgs84 = bearing_wgs84(lon_d_prev, lat_d_prev, lon_d, lat_d)
    dist_bp = haversine_m(lat_d_prev, lon_d_prev, lat_d, lon_d)

    # Null out at segment boundaries and stacked coordinates
    stacked = (lon_d_prev == lon_d) & (lat_d_prev == lat_d)
    null_mask = seg_boundary | stacked

    brg[null_mask] = np.nan
    fwd_az[null_mask] = np.nan
    dist_bp[null_mask] = np.nan
    dist_wgs84[null_mask] = np.nan

    out["bearing_deg"] = brg
    out["bearing_deg_wgs84"] = fwd_az
    out["dist_bp"] = dist_bp
    out["dist_bp_wgs84"] = dist_wgs84

    # ── Bearing change & rate ─────────────────────────────────────────
    for bearing_col, bc_col, br_col in [
        ("bearing_deg", "bearing_change_deg", "bearing_rate_deg"),
        ("bearing_deg_wgs84", "bearing_change_deg_wgs84", "bearing_rate_deg_wgs84"),
    ]:
        b = out[bearing_col].values
        b_next = np.empty_like(b)
        b_next[:-1] = b[1:]
        b_next[-1] = np.nan
        # Null out where next point is in a different segment
        next_seg_boundary = np.empty(len(b), dtype=bool)
        next_seg_boundary[:-1] = seg_ids[1:] != seg_ids[:-1]
        next_seg_boundary[-1] = True
        b_next[next_seg_boundary] = np.nan

        delta = shortest_turn_deg(b_next - b)
        out[bc_col] = np.abs(delta)
        out[br_col] = np.divide(
            np.abs(delta), dt,
            out=np.full(len(dt), np.nan),
            where=np.isfinite(dt) & (dt > 0),
        )

    logger.info("Motion features: %d points, %d segments computed (vectorized)",
                len(out), int(seg_ids[-1]) + 1 if len(seg_ids) > 0 else 0)
    return out


def _compute_segment_features(seg: pd.DataFrame, config: ModeDetectConfig) -> pd.DataFrame:
    """Compute features within a contiguous GPS segment (no gaps)."""
    seg = seg.copy()
    dt = seg["dt"].values

    # ── Acceleration ──
    dv = seg["speed_ms"].diff().values
    seg["acc_ms2"] = np.divide(dv, dt, out=np.full(len(dv), np.nan), where=(dt > 0) & ~np.isnan(dt))

    # ── Jerk ──
    da = pd.Series(seg["acc_ms2"].values).diff().values
    seg["jerk_ms3"] = np.divide(da, dt, out=np.full(len(da), np.nan), where=(dt > 0) & ~np.isnan(dt))

    # ── Bearing (spherical) ──
    lat0 = seg["_lat_rad"].shift(1).values
    lon0 = seg["_lon_rad"].shift(1).values
    lat1 = seg["_lat_rad"].values
    lon1 = seg["_lon_rad"].values
    seg["bearing_deg"] = bearing_spherical(lat0, lon0, lat1, lon1)

    # ── Bearing (WGS84) + distance ──
    lat0_d = seg[config.col_latitude].shift(1).astype("float64").values
    lon0_d = seg[config.col_longitude].shift(1).astype("float64").values
    lat1_d = seg[config.col_latitude].astype("float64").values
    lon1_d = seg[config.col_longitude].astype("float64").values

    fwd_az, dist_wgs84 = bearing_wgs84(lon0_d, lat0_d, lon1_d, lat1_d)
    seg["bearing_deg_wgs84"] = fwd_az
    seg["dist_bp"] = haversine_m(lat0_d, lon0_d, lat1_d, lon1_d)
    seg["dist_bp_wgs84"] = dist_wgs84

    # ── Null out stacked coordinates and first row ──
    stacked = (lon0_d == lon1_d) & (lat0_d == lat1_d)
    first_mask = np.zeros(len(seg), dtype=bool)
    first_mask[0] = True
    null_mask = stacked | first_mask

    for col in ("bearing_deg", "bearing_deg_wgs84", "dist_bp", "dist_bp_wgs84"):
        seg.loc[seg.index[null_mask], col] = np.nan

    # ── Bearing change & rate ──
    for bearing_col, bc_col, br_col in [
        ("bearing_deg", "bearing_change_deg", "bearing_rate_deg"),
        ("bearing_deg_wgs84", "bearing_change_deg_wgs84", "bearing_rate_deg_wgs84"),
    ]:
        b = seg[bearing_col].values
        b_next = np.roll(b, -1)
        b_next[-1] = np.nan
        delta = shortest_turn_deg(b_next - b)
        seg[bc_col] = np.abs(delta)

        rate = np.divide(
            np.abs(delta), dt,
            out=np.full(len(dt), np.nan),
            where=np.isfinite(dt) & (dt > 0),
        )
        seg[br_col] = rate

    return seg
