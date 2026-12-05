"""ModeDetector — scikit-learn-inspired API for transport mode detection.

Usage::

    from modedetect import ModeDetector, ModeDetectConfig

    model = ModeDetector(ModeDetectConfig())
    model.fit(gps_df, trips_df)
    model.save("models/paris_v1.zip")

    model = ModeDetector.load("models/paris_v1.zip")
    predictions = model.predict(new_gps_df)
    probas = model.predict_proba(new_gps_df)
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

import concurrent.futures as _cf
import pickle as _pickle

from . import artifacts
from .config import ModeDetectConfig
from .features import routes as feat_routes
from .features import segmentation as feat_seg
from .features.motion import extract_point_features
from .features.percentiles import compute_percentile_map, find_optimal_percentiles
from .features.statistics import compute_trip_statistics
from .preprocessing import (
    compute_speed_thresholds,
    detect_multimodal_columns,
    drop_brief_trips,
    drop_short_trips,
    drop_trips_with_gaps,
    filter_speed_outliers_fit,
    filter_speed_outliers_predict,
    remap_and_drop_modes,
    remove_invalid_coordinates,
    split_trips_at_gaps,
)
from .validation import (
    ModeDetectError,
    validate_fit_inputs,
    validate_gtfs,
    validate_osm,
    validate_predict_inputs,
    warn_high_nan_features,
    warn_temporal_gaps,
)

logger = logging.getLogger(__name__)

# ── Module-level helpers for parallel segmentation ────────────────

_SEG_WORKER: dict = {}


def _init_seg_worker(rbt_bytes: bytes, cfg_bytes: bytes) -> None:
    """Initializer for segmentation worker processes."""
    _SEG_WORKER["rbt"] = _pickle.loads(rbt_bytes)
    _SEG_WORKER["cfg"] = _pickle.loads(cfg_bytes)


def _segment_trip_chunk(gps_chunk: pd.DataFrame) -> pd.DataFrame:
    """Segment all trips in a GPS chunk (runs in a worker process)."""
    rbt = _SEG_WORKER["rbt"]
    cfg = _SEG_WORKER["cfg"]

    results = []
    for trip_key, trip_df in gps_chunk.groupby(cfg.col_trip_key, sort=False):
        trip_df = trip_df.sort_values(cfg.col_timestamp)

        # Check for pre-computed route signal columns
        rsig_cols = [c for c in trip_df.columns if c.startswith("_rsig_")]
        if rsig_cols:
            route_signals = {}
            for c in rsig_cols:
                mode_name = c.replace("_rsig_", "")
                route_signals[mode_name] = trip_df[c].values
            breakpoints = feat_seg.segment_trip_signals(trip_df, route_signals, cfg)
        elif cfg.speed_only_segmentation:
            breakpoints = feat_seg.segment_trip_speed(trip_df, cfg)
        else:
            route_signals = {}
            if rbt:
                lat = trip_df[cfg.col_latitude].astype("float64").values
                lon = trip_df[cfg.col_longitude].astype("float64").values
                for mode_name, tree in rbt.items():
                    if mode_name in feat_routes.ALL_ROUTE_MODES:
                        route_signals[mode_name] = feat_routes.generate_route_signal(
                            tree, lat, lon, cfg.route_search_radius_m,
                        )
            if route_signals:
                breakpoints = feat_seg.segment_trip_signals(trip_df, route_signals, cfg)
            else:
                breakpoints = feat_seg.segment_trip_speed(trip_df, cfg)

        results.append(feat_seg.assign_segments(trip_df, breakpoints))

    return pd.concat(results, ignore_index=True) if results else pd.DataFrame()


class ModeDetector:
    """Transport mode classifier from GPS traces.

    Follows the scikit-learn pattern: ``fit()`` → ``predict()`` / ``predict_proba()``,
    with ``save()`` / ``load()`` for persistence.
    """

    def __init__(self, config: ModeDetectConfig | None = None):
        self.config = config or ModeDetectConfig()

        # Fitted state (populated by fit() or load())
        self._model: XGBClassifier | None = None
        self._encoder: LabelEncoder | None = None
        self._feature_list: list[str] | None = None
        self._optimal_percentiles: list[str] = []
        self._optimal_stop_percentiles: list[str] = []
        self._speed_thresholds: dict[str, float] = {}
        self._max_speed_ms: float | None = None
        self._is_multimodal: bool = False

        # Hierarchical model state (3 stages)
        self._hierarchical: bool = False
        self._model_stage1: XGBClassifier | None = None
        self._model_stage2a: XGBClassifier | None = None
        self._model_stage2b: XGBClassifier | None = None
        self._encoder_stage1: LabelEncoder | None = None
        self._encoder_stage2a: LabelEncoder | None = None
        self._encoder_stage2b: LabelEncoder | None = None
        self._feature_list_stage1: list[str] | None = None
        self._feature_list_stage2a: list[str] | None = None
        self._feature_list_stage2b: list[str] | None = None

        # Lazy-loaded external resources
        self._stop_tree = None
        self._stop_df: pd.DataFrame | None = None
        self._route_balltrees: dict[str, feat_routes.RouteBallTree] = {}

    @property
    def is_fitted(self) -> bool:
        if self._hierarchical:
            return (self._model_stage1 is not None and
                    self._model_stage2a is not None and
                    self._model_stage2b is not None)
        return self._model is not None and self._feature_list is not None

    # ── fit ───────────────────────────────────────────────────────────

    def fit(
        self,
        gps_df: pd.DataFrame,
        trips_df: pd.DataFrame,
        checkpoint_dir: str | Path | None = None,
    ) -> ModeDetector:
        """Train the mode detector from labelled GPS data.

        Parameters
        ----------
        gps_df : DataFrame
            GPS points with columns matching ``config.col_*``.
        trips_df : DataFrame
            Trip metadata with ``trip_key`` and ``main_mode``.
            Optionally ``mode_1``, ``mode_2``, ... for multi-modal.
        checkpoint_dir : optional path
            If set, intermediate results are saved/loaded as parquet files
            to avoid recomputing expensive steps on reruns.
        """
        cfg = self.config
        validate_fit_inputs(gps_df, trips_df, cfg)

        ckpt = Path(checkpoint_dir) if checkpoint_dir else None
        self._ckpt_dir = ckpt
        if ckpt:
            ckpt.mkdir(parents=True, exist_ok=True)

        # Auto-detect multi-modal
        self._is_multimodal = detect_multimodal_columns(trips_df, cfg)
        if self._is_multimodal:
            logger.info("Multi-modal labels detected — segmentation will be enabled.")

            # Filter: train only on single-modal trips (multi-modal trips
            # have mixed GPS signals that confuse the classifier).
            mode_cols = sorted(
                c for c in trips_df.columns
                if c.lower().startswith("mode_") and c.split("_")[-1].isdigit()
            )
            extra_cols = [c for c in mode_cols if int(c.split("_")[-1]) >= 2]
            if extra_cols:
                mm_mask = trips_df[extra_cols].notna().any(axis=1)
                mm_keys = set(trips_df.loc[mm_mask, cfg.col_trip_key])
                n_before = len(trips_df)
                trips_df = trips_df[~trips_df[cfg.col_trip_key].isin(mm_keys)].copy()
                gps_df = gps_df[~gps_df[cfg.col_trip_key].isin(mm_keys)].reset_index(drop=True)
                logger.info("Filtered out %d multi-modal trips for training. %d → %d trips.",
                            len(mm_keys), n_before, len(trips_df))

        # ── Step 1: Clean GPS + motion features + speed filtering ─────
        gps = self._ckpt_load(ckpt, "01_gps_motion.parquet")
        if gps is None:
            gps = remove_invalid_coordinates(gps_df, cfg)
            gaps = warn_temporal_gaps(gps, cfg)
            # Do NOT drop trips with gaps — the student never does this.
            # extract_point_features() already handles gaps by segmenting
            # within each trip and computing derivatives per segment.
            gps = drop_short_trips(gps, cfg.min_gps_points, cfg)
            gps = drop_brief_trips(gps, cfg.min_trip_duration_s, cfg)

            logger.info("Extracting point-level motion features...")
            gps = extract_point_features(gps, cfg)

            # Speed outlier filtering (per-mode, needs labels)
            mode_map = trips_df.set_index(cfg.col_trip_key)[cfg.col_main_mode].to_dict()
            gps["_mode_tmp"] = gps[cfg.col_trip_key].map(mode_map)
            gps["_mode_tmp"] = gps["_mode_tmp"].replace(cfg.mode_remap)

            self._speed_thresholds = compute_speed_thresholds(
                gps.rename(columns={"_mode_tmp": cfg.col_main_mode}), cfg
            )
            self._max_speed_ms = max(self._speed_thresholds.values()) if self._speed_thresholds else None

            gps = filter_speed_outliers_fit(
                gps.rename(columns={"_mode_tmp": cfg.col_main_mode}),
                self._speed_thresholds, cfg,
            )

            # Stationary trip filter: drop non-walking trips whose GPS
            # never goes further than max_range_threshold_m from centroid
            # (e.g. parked cars with GPS drift).
            if cfg.max_range_threshold_m > 0:
                from ._geo import haversine_m as _hav

                centroids = gps.groupby(cfg.col_trip_key)[[cfg.col_latitude, cfg.col_longitude]].mean()
                gps_c = gps.merge(
                    centroids.rename(columns={cfg.col_latitude: "_clat", cfg.col_longitude: "_clon"}),
                    left_on=cfg.col_trip_key, right_index=True,
                )
                gps_c["_dc"] = _hav(
                    gps_c[cfg.col_latitude].values, gps_c[cfg.col_longitude].values,
                    gps_c["_clat"].values, gps_c["_clon"].values,
                )
                max_range = gps_c.groupby(cfg.col_trip_key)["_dc"].max()
                del gps_c

                # mode_map already exists from speed filtering above
                mode_per_trip = gps.groupby(cfg.col_trip_key)[cfg.col_main_mode].first()
                drop_keys = set(
                    max_range[(max_range < cfg.max_range_threshold_m)
                              & (mode_per_trip != "WALKING")].index
                )
                if drop_keys:
                    n_before = gps[cfg.col_trip_key].nunique()
                    gps = gps[~gps[cfg.col_trip_key].isin(drop_keys)].reset_index(drop=True)
                    logger.info(
                        "Dropped %d stationary trips (max_range < %.0fm, non-walking). %d → %d trips.",
                        len(drop_keys), cfg.max_range_threshold_m,
                        n_before, gps[cfg.col_trip_key].nunique(),
                    )

            gps.drop(columns=[cfg.col_main_mode], errors="ignore", inplace=True)

            self._ckpt_save(ckpt, "01_gps_motion.parquet", gps)
        else:
            logger.info("Loaded GPS + motion features from checkpoint.")
            # Recompute speed thresholds from cached data
            mode_map = trips_df.set_index(cfg.col_trip_key)[cfg.col_main_mode].to_dict()
            gps_tmp = gps.copy()
            gps_tmp["_mode_tmp"] = gps_tmp[cfg.col_trip_key].map(mode_map)
            gps_tmp["_mode_tmp"] = gps_tmp["_mode_tmp"].replace(cfg.mode_remap)
            self._speed_thresholds = compute_speed_thresholds(
                gps_tmp.rename(columns={"_mode_tmp": cfg.col_main_mode}), cfg
            )
            self._max_speed_ms = max(self._speed_thresholds.values()) if self._speed_thresholds else None
            del gps_tmp

        # ── Step 2: Trip-level statistics + percentile map ────────────
        stats = self._ckpt_load(ckpt, "02_stats.parquet")
        pct_map = self._ckpt_load(ckpt, "02_pct_map.parquet")
        if stats is None or pct_map is None:
            logger.info("Computing trip-level statistics...")
            stats = compute_trip_statistics(gps, cfg, trips_df=trips_df)
            stats = remap_and_drop_modes(stats, cfg)

            logger.info("Computing percentile maps...")
            pct_map = compute_percentile_map(gps, cfg)

            logger.info("Selecting optimal percentiles via JS divergence...")
            self._optimal_percentiles = find_optimal_percentiles(pct_map, stats, cfg)

            self._ckpt_save(ckpt, "02_stats.parquet", stats)
            self._ckpt_save(ckpt, "02_pct_map.parquet", pct_map)
        else:
            logger.info("Loaded stats + percentile map from checkpoint.")
            self._optimal_percentiles = find_optimal_percentiles(pct_map, stats, cfg)

        # ── Step 3: Stop proximity features ───────────────────────────
        stop_features = self._ckpt_load(ckpt, "03_stop_features.parquet")
        # Invalidate old checkpoint if it lacks percentile columns
        if stop_features is not None:
            has_pct = any(c.startswith("STOPS_MINDIST_P") for c in stop_features.columns)
            if not has_pct and cfg.stop_quantiles:
                logger.info("Stop features checkpoint outdated (no percentiles). Recomputing...")
                stop_features = None
        if stop_features is None:
            if validate_gtfs(cfg):
                logger.info("Computing stop proximity features...")
                stop_features = self._compute_stop_features_fit(gps, stats, cfg)
                self._ckpt_save(ckpt, "03_stop_features.parquet", stop_features)
            else:
                logger.info("No GTFS configured — skipping stop features.")
        else:
            logger.info("Loaded stop features from checkpoint.")
            # Recompute JS selection from cached data
            stop_pct_cols = [c for c in stop_features.columns if "_P" in c and (
                c.startswith("STOPS_MINDIST_P") or
                c.startswith("STOPS_NUM_P") or
                c.startswith("STOPS_CLOSEST_")
            )]
            if stop_pct_cols:
                self._optimal_stop_percentiles = self._find_optimal_stop_percentiles(
                    stop_features, stats, cfg, stop_pct_cols,
                )

        # ── Step 3a: Metro endpoint features ──────────────────────────
        metro_ep_features = self._ckpt_load(ckpt, "03a_metro_ep_features.parquet")
        if metro_ep_features is None:
            if self._stop_tree is None:
                self._ensure_stop_resources(cfg)
            if self._stop_df is not None:
                from .features.stops import compute_metro_endpoint_features
                logger.info("Computing metro endpoint features...")
                metro_ep_features = compute_metro_endpoint_features(
                    gps, self._stop_df, cfg,
                )
                if metro_ep_features is not None:
                    self._ckpt_save(ckpt, "03a_metro_ep_features.parquet", metro_ep_features)
            else:
                logger.info("No GTFS configured — skipping metro endpoint features.")
        else:
            logger.info("Loaded metro endpoint features from checkpoint.")

        # ── Step 3b: Bus route sequence features ────────────────────────
        bus_seq_features = self._ckpt_load(ckpt, "03b_bus_seq_features.parquet")
        if bus_seq_features is None:
            # Ensure BallTree is loaded (may not be if stop features came from cache)
            if self._stop_tree is None:
                self._ensure_stop_resources(cfg)
            if self._stop_tree is not None and self._stop_df is not None:
                from .features.stops import compute_bus_route_sequence_features
                logger.info("Computing bus route sequence features...")
                bus_seq_features = compute_bus_route_sequence_features(
                    gps, self._stop_tree, self._stop_df, cfg,
                    radius_m=cfg.bus_seq_radius_m,
                )
                if bus_seq_features is not None:
                    self._ckpt_save(ckpt, "03b_bus_seq_features.parquet", bus_seq_features)
            else:
                logger.info("No GTFS configured — skipping bus route sequence features.")
        else:
            logger.info("Loaded bus route sequence features from checkpoint.")

        # ── Step 4: Route matching features ───────────────────────────
        route_features = self._ckpt_load(ckpt, "04_route_features.parquet")
        if route_features is None:
            if validate_osm(cfg):
                logger.info("Computing route matching features...")
                route_features = self._compute_route_features(gps, cfg)
                self._ckpt_save(ckpt, "04_route_features.parquet", route_features)
            else:
                logger.info("No OSM configured — skipping route features.")
        else:
            logger.info("Loaded route features from checkpoint.")

        # ── Step 4b: Pre-compute per-point route signals (for segmentation) ──
        rsig_col = "_rsig_bus"  # check if signals already exist in gps
        if rsig_col not in gps.columns:
            rsig_ckpt = self._ckpt_load(ckpt, "04_route_signals.parquet")
            if rsig_ckpt is not None:
                # Merge cached signal columns into gps
                sig_cols = [c for c in rsig_ckpt.columns if c.startswith("_rsig_")]
                idx_col = "__idx__"
                rsig_ckpt[idx_col] = rsig_ckpt.index
                gps = gps.reset_index(drop=True)
                for c in sig_cols:
                    gps[c] = rsig_ckpt[c].values
                logger.info("Loaded per-point route signals from checkpoint.")
            elif self._ensure_route_resources(cfg):
                logger.info("Computing per-point route signals (batch)...")
                gps = feat_routes.batch_route_signals(gps, self._route_balltrees, cfg)
                sig_cols = [c for c in gps.columns if c.startswith("_rsig_")]
                self._ckpt_save(ckpt, "04_route_signals.parquet", gps[sig_cols])
        # Store gps with signals for segmentation
        self._gps_with_signals = gps

        # ── Step 5: Merge + train ─────────────────────────────────────
        logger.info("Merging feature sets...")
        merged = self._merge_features(stats, pct_map, stop_features, route_features,
                                      bus_seq_features=bus_seq_features,
                                      metro_ep_features=metro_ep_features)

        logger.info("Training XGBoost classifier...")
        self._train_model(merged, cfg)

        # Save OOF predictions checkpoint if available
        if ckpt is not None and self._oof_predictions is not None:
            self._ckpt_save(ckpt, "05_oof_predictions.parquet", self._oof_predictions)

        logger.info(
            "Training complete: %d features, %d classes (%s)",
            len(self._feature_list),
            len(self._encoder.classes_),
            list(self._encoder.classes_),
        )
        return self

    # ── predict ───────────────────────────────────────────────────────

    def predict(
        self,
        gps_df: pd.DataFrame,
        segment: bool = False,
    ) -> pd.DataFrame:
        """Predict transport mode for unlabelled GPS data.

        Parameters
        ----------
        gps_df : DataFrame with GPS points.
        segment : if True, run PELT segmentation and return per-segment predictions.

        Returns
        -------
        DataFrame with columns ``trip_key``, ``predicted_mode``
        (and ``segment`` if segment=True).
        """
        self._check_fitted()
        cfg = self.config
        validate_predict_inputs(gps_df, cfg)

        gps = self._prepare_predict_gps(gps_df)

        if segment:
            return self._predict_segmented(gps, cfg)
        else:
            return self._predict_whole_trip(gps, cfg)

    def predict_proba(
        self,
        gps_df: pd.DataFrame,
        segment: bool = False,
    ) -> pd.DataFrame:
        """Predict class probabilities for unlabelled GPS data.

        Returns DataFrame with ``trip_key`` + one column per class.
        """
        self._check_fitted()
        cfg = self.config
        validate_predict_inputs(gps_df, cfg)

        gps = self._prepare_predict_gps(gps_df)

        if segment:
            features_df = self._extract_segmented_features(gps, cfg)
            id_cols = ["trip_key", "segment"]
        else:
            features_df = self._extract_trip_features(gps, cfg)
            id_cols = ["trip_key"]

        if self._hierarchical:
            return self._predict_hierarchical_proba(features_df, id_cols, cfg, segment)

        X = features_df.reindex(columns=self._feature_list, fill_value=0)
        proba = self._model.predict_proba(X)

        # Apply post-processing constraints to probabilities
        if cfg.postprocess_enabled and segment:
            from .postprocessing import postprocess_proba
            proba = postprocess_proba(proba, features_df,
                                      list(self._encoder.classes_))

        result = features_df[id_cols].copy()
        for i, cls in enumerate(self._encoder.classes_):
            result[cls] = proba[:, i]
        return result

    def _predict_hierarchical_proba(
        self,
        features_df: pd.DataFrame,
        id_cols: list[str],
        cfg,
        segment: bool,
    ) -> pd.DataFrame:
        """Predict using the 3-stage hierarchical model.

        Returns DataFrame with trip_key (+ segment) + one column per 7 classes,
        with probabilities computed as P(stage1) * P(stage2).
        """
        from .config import is_proximity_feature

        n = len(features_df)

        # Stage 1: NON_MOTORIZED vs MOTORIZED (movement features only)
        X1 = features_df.reindex(columns=self._feature_list_stage1, fill_value=0)
        proba1 = self._model_stage1.predict_proba(X1)
        s1_classes = list(self._encoder_stage1.classes_)
        nm_idx = s1_classes.index("NON_MOTORIZED")
        m_idx = s1_classes.index("MOTORIZED")
        p_nm = proba1[:, nm_idx]
        p_m = proba1[:, m_idx]

        # Stage 2a: WALKING vs BIKE (movement features only)
        X2a = features_df.reindex(columns=self._feature_list_stage2a, fill_value=0)
        proba2a = self._model_stage2a.predict_proba(X2a)
        s2a_classes = list(self._encoder_stage2a.classes_)

        # Stage 2b: BUS/CAR/SUBWAY/TRAIN/TRAMWAY (all features)
        X2b = features_df.reindex(columns=self._feature_list_stage2b, fill_value=0)
        proba2b = self._model_stage2b.predict_proba(X2b)
        s2b_classes = list(self._encoder_stage2b.classes_)

        # Apply post-processing constraints to stage 2b probabilities
        if cfg.postprocess_enabled and segment:
            from .postprocessing import postprocess_proba
            proba2b = postprocess_proba(proba2b, features_df, s2b_classes)

        # Combine: P(class) = P(group) * P(class | group)
        all_classes = sorted(s2a_classes + s2b_classes)
        result = features_df[id_cols].copy()
        for cls in all_classes:
            if cls in s2a_classes:
                ci = s2a_classes.index(cls)
                result[cls] = p_nm * proba2a[:, ci]
            else:
                ci = s2b_classes.index(cls)
                result[cls] = p_m * proba2b[:, ci]

        return result

    def segmented_gps(self) -> pd.DataFrame:
        """Return the GPS DataFrame with segment assignments from the last segmented prediction.

        Must be called after ``predict(..., segment=True)`` or
        ``predict_proba(..., segment=True)``.

        Returns
        -------
        DataFrame: the input GPS data with an added ``segment`` column (int).
        """
        if not hasattr(self, "_last_segmented_gps") or self._last_segmented_gps is None:
            raise ModeDetectError(
                "No segmented GPS data available. Call predict(segment=True) first."
            )
        return self._last_segmented_gps

    # ── save / load ───────────────────────────────────────────────────

    def save(self, path: str | Path) -> Path:
        """Save the trained model as a .zip artifact bundle."""
        self._check_fitted()
        hierarchical_models = None
        if self._hierarchical:
            hierarchical_models = {
                "model_stage1": self._model_stage1,
                "model_stage2a": self._model_stage2a,
                "model_stage2b": self._model_stage2b,
                "encoder_stage1": self._encoder_stage1,
                "encoder_stage2a": self._encoder_stage2a,
                "encoder_stage2b": self._encoder_stage2b,
                "feature_list_stage1": self._feature_list_stage1,
                "feature_list_stage2a": self._feature_list_stage2a,
                "feature_list_stage2b": self._feature_list_stage2b,
            }
        return artifacts.save_bundle(
            path=path,
            model=self._model,
            encoder=self._encoder,
            feature_list=self._feature_list,
            config=self.config,
            optimal_percentiles=self._optimal_percentiles,
            optimal_stop_percentiles=self._optimal_stop_percentiles,
            speed_thresholds=self._speed_thresholds,
            is_multimodal=self._is_multimodal,
            hierarchical_models=hierarchical_models,
        )

    @classmethod
    def load(cls, path: str | Path) -> ModeDetector:
        """Load a trained model from a .zip artifact bundle."""
        bundle = artifacts.load_bundle(path)

        detector = cls(config=bundle["config"])
        detector._model = bundle["model"]
        detector._encoder = bundle["encoder"]
        detector._feature_list = bundle["feature_list"]
        detector._optimal_percentiles = bundle["optimal_percentiles"]
        detector._optimal_stop_percentiles = bundle["optimal_stop_percentiles"]
        detector._speed_thresholds = bundle["speed_thresholds"]
        detector._is_multimodal = bundle["is_multimodal"]

        # Load hierarchical models if present
        hm = bundle.get("hierarchical_models")
        if hm:
            detector._hierarchical = True
            detector._model_stage1 = hm["model_stage1"]
            detector._model_stage2a = hm["model_stage2a"]
            detector._model_stage2b = hm["model_stage2b"]
            detector._encoder_stage1 = hm["encoder_stage1"]
            detector._encoder_stage2a = hm["encoder_stage2a"]
            detector._encoder_stage2b = hm["encoder_stage2b"]
            detector._feature_list_stage1 = hm["feature_list_stage1"]
            detector._feature_list_stage2a = hm["feature_list_stage2a"]
            detector._feature_list_stage2b = hm["feature_list_stage2b"]

        # Compute max speed from thresholds
        if detector._speed_thresholds:
            detector._max_speed_ms = max(detector._speed_thresholds.values())

        model_type = "hierarchical" if detector._hierarchical else "flat"
        logger.info(
            "Loaded model: %d features, %d classes, multimodal=%s, type=%s",
            len(detector._feature_list),
            len(detector._encoder.classes_),
            detector._is_multimodal,
            model_type,
        )
        return detector

    # ── OSM download helper ───────────────────────────────────────────

    def prepare_osm(
        self,
        gps_df: pd.DataFrame,
        output_dir: str | Path = "osm_routes",
        max_area_km2: float = 50_000,
    ) -> Path:
        """Download and extract OSM routes for the region covered by GPS data.

        Uses the 90th-percentile bounding box of GPS coordinates.
        Requires ``pyrosm`` (install with ``pip install modedetect[osm]``).
        """
        cfg = self.config
        lat = gps_df[cfg.col_latitude].astype("float64")
        lon = gps_df[cfg.col_longitude].astype("float64")

        # 90% bounding box (trim outliers)
        lat_lo, lat_hi = lat.quantile(0.05), lat.quantile(0.95)
        lon_lo, lon_hi = lon.quantile(0.05), lon.quantile(0.95)

        # Rough area estimate (degrees → km at mid-latitude)
        mid_lat = (lat_lo + lat_hi) / 2
        km_per_deg_lat = 111.0
        km_per_deg_lon = 111.0 * np.cos(np.radians(mid_lat))
        area_km2 = abs(lat_hi - lat_lo) * km_per_deg_lat * abs(lon_hi - lon_lo) * km_per_deg_lon

        if area_km2 > max_area_km2:
            raise ModeDetectError(
                f"GPS bounding box covers ~{area_km2:.0f} km² which exceeds the "
                f"safety limit of {max_area_km2:.0f} km². Provide a smaller dataset "
                f"or set a higher max_area_km2."
            )

        logger.info(
            "GPS 90%% bounding box: [%.3f, %.3f] to [%.3f, %.3f] (~%.0f km²)",
            lat_lo, lon_lo, lat_hi, lon_hi, area_km2,
        )

        # Download from Overpass / Geofabrik would go here.
        # For now, require user to provide PBF and we just extract.
        if cfg.osm_pbf_path is None:
            raise ModeDetectError(
                "Set config.osm_pbf_path to an OSM PBF file. "
                "Download one from https://download.geofabrik.de/ for your region."
            )

        out = Path(output_dir)
        feat_routes.extract_osm_routes(cfg.osm_pbf_path, out)
        self.config = ModeDetectConfig(
            **{**{k: v for k, v in self.config.__dict__.items()}, "osm_routes_dir": out}
        )
        return out

    # ── Internal: prediction helpers ──────────────────────────────────

    def _prepare_predict_gps(self, gps_df: pd.DataFrame) -> pd.DataFrame:
        """Clean and prepare GPS data for prediction."""
        cfg = self.config
        gps = remove_invalid_coordinates(gps_df, cfg)

        # Split at gaps (prediction mode)
        gaps = warn_temporal_gaps(gps, cfg)
        gps = split_trips_at_gaps(gps, gaps, cfg)
        gps = drop_short_trips(gps, cfg.min_gps_points, cfg)
        gps = drop_brief_trips(gps, cfg.min_trip_duration_s, cfg)

        # Motion features
        gps = extract_point_features(gps, cfg)

        # Speed outlier removal (prediction: remove individual points)
        max_speed = cfg.max_speed_ms or self._max_speed_ms
        if max_speed is not None:
            gps = filter_speed_outliers_predict(gps, max_speed, cfg)

        return gps

    def _predict_whole_trip(self, gps: pd.DataFrame, cfg: ModeDetectConfig) -> pd.DataFrame:
        """Predict one mode per trip."""
        features_df = self._extract_trip_features(gps, cfg)
        X = features_df.reindex(columns=self._feature_list, fill_value=0)

        y_pred = self._model.predict(X)
        labels = self._encoder.inverse_transform(y_pred)

        return pd.DataFrame({"trip_key": features_df["trip_key"].values, "predicted_mode": labels})

    def _predict_segmented(self, gps: pd.DataFrame, cfg: ModeDetectConfig) -> pd.DataFrame:
        """Segment trips with PELT, then predict per segment."""
        features_df = self._extract_segmented_features(gps, cfg)
        X = features_df.reindex(columns=self._feature_list, fill_value=0)

        y_pred = self._model.predict(X)
        labels = self._encoder.inverse_transform(y_pred)
        proba = self._model.predict_proba(X)
        confidence = proba.max(axis=1)

        result = pd.DataFrame({
            "trip_key": features_df["trip_key"].values,
            "segment": features_df["segment"].values,
            "predicted_mode": labels,
            "confidence": confidence,
        })

        if cfg.postprocess_enabled:
            from .postprocessing import postprocess_segments
            result = postprocess_segments(result, features_df, cfg,
                                          proba=proba,
                                          class_names=list(self._encoder.classes_))

        return result

    # ── Internal: feature extraction ──────────────────────────────────

    def _extract_trip_features(self, gps: pd.DataFrame, cfg: ModeDetectConfig) -> pd.DataFrame:
        """Extract and merge all trip-level features."""
        stats = compute_trip_statistics(gps, cfg)
        pct_map = compute_percentile_map(gps, cfg)

        stop_features = None
        if self._ensure_stop_resources(cfg):
            from .features.stops import compute_stop_features
            stop_features = compute_stop_features(gps, self._stop_tree, self._stop_df, cfg)

        bus_seq_features = None
        if self._stop_tree is not None and self._stop_df is not None:
            from .features.stops import compute_bus_route_sequence_features
            bus_seq_features = compute_bus_route_sequence_features(
                gps, self._stop_tree, self._stop_df, cfg,
                radius_m=cfg.bus_seq_radius_m,
            )

        metro_ep_features = None
        if self._stop_df is not None:
            from .features.stops import compute_metro_endpoint_features
            metro_ep_features = compute_metro_endpoint_features(gps, self._stop_df, cfg)

        route_features = None
        if self._ensure_route_resources(cfg):
            route_features = feat_routes.compute_route_features(gps, self._route_balltrees, cfg)

        return self._merge_features(stats, pct_map, stop_features, route_features,
                                    bus_seq_features=bus_seq_features,
                                    metro_ep_features=metro_ep_features)

    def _extract_segmented_features(self, gps: pd.DataFrame, cfg: ModeDetectConfig) -> pd.DataFrame:
        """Segment each trip, then extract per-segment features."""
        # Only load BallTrees if binary route signals aren't already in the data
        rsig_cols = [c for c in gps.columns if c.startswith("_rsig_")]
        if not rsig_cols:
            self._ensure_route_resources(cfg)

        n_jobs = cfg.n_jobs if cfg.n_jobs > 0 else (os.cpu_count() or 1)

        if n_jobs <= 1:
            # Sequential (original path)
            all_gps_segmented = []
            for trip_key, trip_df in gps.groupby(cfg.col_trip_key, sort=False):
                trip_df = trip_df.sort_values(cfg.col_timestamp)
                rsig_cols = [c for c in trip_df.columns if c.startswith("_rsig_")]
                if rsig_cols:
                    route_signals = {c.replace("_rsig_", ""): trip_df[c].values for c in rsig_cols}
                    breakpoints = feat_seg.segment_trip_signals(trip_df, route_signals, cfg)
                elif cfg.speed_only_segmentation:
                    breakpoints = feat_seg.segment_trip_speed(trip_df, cfg)
                else:
                    route_signals = {}
                    if self._route_balltrees:
                        lat = trip_df[cfg.col_latitude].astype("float64").values
                        lon = trip_df[cfg.col_longitude].astype("float64").values
                        for mode_name, rbt in self._route_balltrees.items():
                            if mode_name in feat_routes.ALL_ROUTE_MODES:
                                route_signals[mode_name] = feat_routes.generate_route_signal(
                                    rbt, lat, lon, cfg.route_search_radius_m,
                                )
                    if route_signals:
                        breakpoints = feat_seg.segment_trip_signals(trip_df, route_signals, cfg)
                    else:
                        breakpoints = feat_seg.segment_trip_speed(trip_df, cfg)
                all_gps_segmented.append(feat_seg.assign_segments(trip_df, breakpoints))
            gps_seg = pd.concat(all_gps_segmented, ignore_index=True)
        else:
            # Parallel segmentation via ProcessPoolExecutor
            from tqdm import tqdm

            trip_keys = gps[cfg.col_trip_key].unique()
            # Use many small chunks for granular progress, but only n_jobs workers
            n_chunks = min(max(n_jobs * 20, 200), len(trip_keys))
            key_chunks = np.array_split(trip_keys, n_chunks)

            # Build GPS chunks (each worker gets only its trips)
            # Use groupby for O(n) chunking instead of repeated .isin() scans
            key_to_chunk = {}
            for i, chunk_keys in enumerate(key_chunks):
                for k in chunk_keys:
                    key_to_chunk[k] = i
            chunk_ids = gps[cfg.col_trip_key].map(key_to_chunk)
            gps_chunks = [group for _, group in gps.assign(_chunk=chunk_ids).groupby("_chunk", sort=True, observed=True)]
            # Drop temp column
            gps_chunks = [c.drop(columns=["_chunk"]) for c in gps_chunks]

            # Only serialize BallTrees if signals aren't pre-computed
            rsig_in_data = any(c.startswith("_rsig_") for c in gps.columns)
            rbt_bytes = _pickle.dumps({} if rsig_in_data else self._route_balltrees)
            cfg_bytes = _pickle.dumps(cfg)

            logger.info("Segmenting %d trips across %d workers...", len(trip_keys), n_jobs)

            with _cf.ProcessPoolExecutor(
                max_workers=n_jobs,
                initializer=_init_seg_worker,
                initargs=(rbt_bytes, cfg_bytes),
            ) as pool:
                results = list(tqdm(
                    pool.map(_segment_trip_chunk, gps_chunks),
                    total=n_chunks,
                    desc="Segmenting trips",
                    unit="chunk",
                ))

            gps_seg = pd.concat(
                [r for r in results if len(r) > 0], ignore_index=True,
            )

        # Store segmented GPS for downstream access (e.g. segment time ranges)
        self._last_segmented_gps = gps_seg

        # Extract features at segment level
        stats = compute_trip_statistics(gps_seg, cfg, segment_col="segment")
        pct_map = compute_percentile_map(gps_seg, cfg, segment_col="segment")

        stop_features = None
        # Use cached per-point stop data to avoid BallTree reload
        stop_cache = None
        if hasattr(self, '_ckpt_dir') and self._ckpt_dir is not None:
            stop_cache = self._ckpt_dir / "03_stop_point_cache.npz"
        # Always ensure stop resources are loaded before attempting stop features
        has_stops = self._ensure_stop_resources(cfg)
        if stop_cache is not None and stop_cache.exists() and has_stops:
            # Check cache size matches current GPS data
            try:
                probe = np.load(stop_cache, mmap_mode="r")
                cache_len = len(probe["counts"])
                probe.close()
            except Exception:
                cache_len = -1
            n_points = len(gps_seg)
            if cache_len == n_points:
                from .features.stops import compute_stop_features
                gps_seg_sorted = gps_seg.sort_values([cfg.col_trip_key, cfg.col_timestamp]).reset_index(drop=True)
                stop_features = compute_stop_features(
                    gps_seg_sorted, self._stop_tree, self._stop_df, cfg,
                    segment_col="segment",
                    point_cache_path=stop_cache,
                )
            else:
                logger.info("Stop cache size mismatch (%d vs %d points) — using BallTree.",
                            cache_len, n_points)
                stop_cache = None  # fall through to BallTree path
        else:
            stop_cache = None
        if stop_cache is None and has_stops:
            from .features.stops import compute_stop_features
            stop_features = compute_stop_features(
                gps_seg, self._stop_tree, self._stop_df, cfg, segment_col="segment",
            )

        route_features = None
        rsig_cols = [c for c in gps_seg.columns if c.startswith("_rsig_")]
        if rsig_cols:
            # Compute route match % directly from binary signals — no BallTree needed
            key_col = cfg.col_trip_key
            group_cols = [key_col, "segment"]
            route_features = gps_seg.groupby(group_cols, sort=False, observed=True)[rsig_cols].mean()
            route_features.columns = [c.replace("_rsig_", "") + "_match_pct" for c in rsig_cols]
            route_features = route_features.reset_index().rename(columns={key_col: "trip_key"})
        elif self._route_balltrees:
            route_features = feat_routes.compute_route_features(
                gps_seg, self._route_balltrees, cfg, segment_col="segment",
            )

        # Bus route sequence features at segment level
        bus_seq_features = None
        if self._stop_tree is not None and self._stop_df is not None:
            from .features.stops import compute_bus_route_sequence_features
            bus_seq_features = compute_bus_route_sequence_features(
                gps_seg, self._stop_tree, self._stop_df, cfg,
                segment_col="segment", radius_m=cfg.bus_seq_radius_m,
            )

        # Metro endpoint features at segment level
        metro_ep_features = None
        if self._stop_df is None:
            self._ensure_stop_resources(cfg)
        if self._stop_df is not None:
            from .features.stops import compute_metro_endpoint_features
            metro_ep_features = compute_metro_endpoint_features(
                gps_seg, self._stop_df, cfg, segment_col="segment",
            )

        return self._merge_features(stats, pct_map, stop_features, route_features,
                                    bus_seq_features=bus_seq_features,
                                    metro_ep_features=metro_ep_features)

    # ── Internal: training ────────────────────────────────────────────

    def _train_model(self, merged: pd.DataFrame, cfg: ModeDetectConfig) -> None:
        """Train XGBoost with optional forward feature selection + K-fold CV."""
        if cfg.hierarchical:
            return self._train_model_hierarchical(merged, cfg)
        return self._train_model_flat(merged, cfg)

    def _train_model_flat(self, merged: pd.DataFrame, cfg: ModeDetectConfig) -> None:
        """Train a single multi-class XGBoost model (original approach)."""
        from sklearn.metrics import f1_score
        from sklearn.model_selection import train_test_split

        mode_col = cfg.col_main_mode
        if mode_col not in merged.columns:
            raise ModeDetectError("Merged feature table is missing the mode label column.")

        # Drop rows with missing labels
        merged = merged.dropna(subset=[mode_col])

        # Encode labels
        self._encoder = LabelEncoder()
        y = self._encoder.fit_transform(merged[mode_col].values)

        # Feature matrix
        exclude = {"trip_key", mode_col, "segment", "main_mode", cfg.col_main_mode, cfg.col_trip_key}
        feature_cols = [c for c in merged.columns if c not in exclude]

        # XGBoost params
        n_classes = len(self._encoder.classes_)
        xgb_kwargs = {
            "objective": "multi:softprob",
            "num_class": n_classes,
            "tree_method": "hist",
            "random_state": cfg.random_state,
            "eval_metric": "mlogloss",
        }
        n_jobs = cfg.n_jobs if cfg.n_jobs != -1 else os.cpu_count()
        xgb_kwargs["n_jobs"] = n_jobs
        if cfg.xgb_params:
            xgb_kwargs.update(cfg.xgb_params)

        # ── Forward feature selection ─────────────────────────────────
        if cfg.feature_selection:
            logger.info("Running forward feature selection on %d candidate features...", len(feature_cols))
            feature_cols = self._forward_feature_selection(
                merged, feature_cols, y, xgb_kwargs, cfg,
            )
            logger.info("Selected %d features: %s", len(feature_cols), feature_cols)

        self._feature_list = feature_cols
        X = merged[feature_cols].values

        # ── Compute sample weights for class balancing ─────────────────
        sample_weights = None
        if cfg.class_weight == "balanced":
            from sklearn.utils.class_weight import compute_sample_weight
            sample_weights = compute_sample_weight("balanced", y)
            logger.info("Using balanced class weights (inverse frequency)")

        # ── Hyperparameter tuning (optional) ───────────────────────────
        if cfg.hyperparam_tuning:
            tuned = self._tune_hyperparams(X, y, xgb_kwargs, sample_weights, cfg)
            xgb_kwargs.update(tuned)
            logger.info("Tuned XGBoost params: %s", tuned)

        # ── Stratified K-fold training ────────────────────────────────
        skf = StratifiedKFold(n_splits=cfg.n_folds, shuffle=True, random_state=cfg.random_state)
        best_f1 = -1.0
        best_model = None

        # Collect out-of-fold predictions for honest evaluation
        oof_preds = np.full(len(y), -1, dtype=int)
        oof_confidence = np.full(len(y), np.nan, dtype=float)
        trip_keys = merged["trip_key"].values if "trip_key" in merged.columns else merged[cfg.col_trip_key].values

        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            clf = XGBClassifier(**xgb_kwargs)
            fit_kwargs = {}
            if sample_weights is not None:
                fit_kwargs["sample_weight"] = sample_weights[train_idx]
            clf.fit(X[train_idx], y[train_idx], **fit_kwargs)

            y_pred = clf.predict(X[val_idx])
            oof_preds[val_idx] = y_pred
            proba = clf.predict_proba(X[val_idx])
            oof_confidence[val_idx] = proba.max(axis=1)
            f1 = f1_score(y[val_idx], y_pred, average="macro")

            logger.info("Fold %d/%d — macro F1: %.4f", fold + 1, cfg.n_folds, f1)

            if f1 > best_f1:
                best_f1 = f1
                best_model = clf

        self._model = best_model
        oof_dict = {
            "trip_key": trip_keys,
            "true_label": self._encoder.inverse_transform(y),
            "pred_label": self._encoder.inverse_transform(oof_preds),
            "confidence": oof_confidence,
        }
        if "segment" in merged.columns:
            oof_dict["segment"] = merged["segment"].values
        self._oof_predictions = pd.DataFrame(oof_dict)
        oof_f1 = f1_score(y, oof_preds, average="macro")
        logger.info("Best fold macro F1: %.4f, OOF macro F1: %.4f", best_f1, oof_f1)

    def _train_model_hierarchical(self, merged: pd.DataFrame, cfg: ModeDetectConfig) -> None:
        """Train a 3-stage hierarchical model.

        Stage 1: NON_MOTORIZED vs MOTORIZED (movement features only)
        Stage 2a: WALKING vs BIKE (movement features only)
        Stage 2b: BUS/CAR/SUBWAY/TRAIN/TRAMWAY (all features)
        """
        from sklearn.metrics import f1_score
        from .config import NONMOTORIZED_MODES, MOTORIZED_MODES, is_proximity_feature

        mode_col = cfg.col_main_mode
        merged = merged.dropna(subset=[mode_col])

        exclude = {"trip_key", mode_col, "segment", "main_mode", cfg.col_main_mode, cfg.col_trip_key}
        all_feature_cols = [c for c in merged.columns if c not in exclude]
        movement_cols = [c for c in all_feature_cols if not is_proximity_feature(c)]

        logger.info("Hierarchical model: %d movement features, %d total features",
                     len(movement_cols), len(all_feature_cols))

        trip_keys = merged["trip_key"].values if "trip_key" in merged.columns else merged[cfg.col_trip_key].values
        has_segment = "segment" in merged.columns

        # ── Stage 1: NON_MOTORIZED vs MOTORIZED ──────────────────────
        logger.info("=== Stage 1: NON_MOTORIZED vs MOTORIZED ===")
        stage1_label = merged[mode_col].map(
            lambda m: "NON_MOTORIZED" if m in NONMOTORIZED_MODES else "MOTORIZED"
        ).values

        s1_model, s1_encoder, s1_oof_preds, s1_oof_conf = self._train_single_stage(
            merged[movement_cols].values, stage1_label, movement_cols, cfg, "Stage 1")
        self._model_stage1 = s1_model
        self._encoder_stage1 = s1_encoder
        self._feature_list_stage1 = movement_cols

        s1_labels = s1_encoder.inverse_transform(s1_oof_preds)
        s1_acc = np.mean(s1_labels == stage1_label)
        logger.info("Stage 1 OOF accuracy: %.4f", s1_acc)

        # ── Stage 2a: WALKING vs BIKE ────────────────────────────────
        logger.info("=== Stage 2a: WALKING vs BIKE ===")
        nm_mask = merged[mode_col].isin(NONMOTORIZED_MODES).values
        nm_labels = merged[mode_col].values[nm_mask]

        s2a_model, s2a_encoder, s2a_oof_preds, s2a_oof_conf = self._train_single_stage(
            merged[movement_cols].values[nm_mask], nm_labels, movement_cols, cfg, "Stage 2a")
        self._model_stage2a = s2a_model
        self._encoder_stage2a = s2a_encoder
        self._feature_list_stage2a = movement_cols

        s2a_labels = s2a_encoder.inverse_transform(s2a_oof_preds)
        s2a_f1 = f1_score(nm_labels, s2a_labels, average="macro")
        logger.info("Stage 2a OOF macro F1: %.4f (%d samples)", s2a_f1, nm_mask.sum())

        # ── Stage 2b: BUS/CAR/SUBWAY/TRAIN/TRAMWAY ───────────────────
        logger.info("=== Stage 2b: BUS/CAR/SUBWAY/TRAIN/TRAMWAY ===")
        m_mask = merged[mode_col].isin(MOTORIZED_MODES).values
        m_labels = merged[mode_col].values[m_mask]

        s2b_model, s2b_encoder, s2b_oof_preds, s2b_oof_conf = self._train_single_stage(
            merged[all_feature_cols].values[m_mask], m_labels, all_feature_cols, cfg, "Stage 2b")
        self._model_stage2b = s2b_model
        self._encoder_stage2b = s2b_encoder
        self._feature_list_stage2b = all_feature_cols

        s2b_labels = s2b_encoder.inverse_transform(s2b_oof_preds)
        s2b_f1 = f1_score(m_labels, s2b_labels, average="macro")
        logger.info("Stage 2b OOF macro F1: %.4f (%d samples)", s2b_f1, m_mask.sum())

        self._hierarchical = True

        # ── Combined OOF predictions ──────────────────────────────────
        # Cascade: Stage 1 routes to 2a or 2b
        all_true = merged[mode_col].values
        all_pred = np.empty(len(all_true), dtype=object)
        all_conf = np.full(len(all_true), np.nan)

        # For non-motorized true samples
        nm_pred_stage1 = s1_labels[nm_mask]
        nm_idx = np.where(nm_mask)[0]
        for i, idx in enumerate(nm_idx):
            if nm_pred_stage1[i] == "NON_MOTORIZED":
                all_pred[idx] = s2a_labels[i]
                all_conf[idx] = s1_oof_conf[idx] * s2a_oof_conf[i]
            else:
                # Stage 1 misclassified as MOTORIZED — Stage 2b wasn't trained on this sample
                # Use the most common motorized mode as fallback
                all_pred[idx] = "CAR"
                all_conf[idx] = s1_oof_conf[idx] * 0.5

        # For motorized true samples
        m_pred_stage1 = s1_labels[m_mask]
        m_idx = np.where(m_mask)[0]
        s2b_i = 0
        for i, idx in enumerate(m_idx):
            if m_pred_stage1[i] == "MOTORIZED":
                all_pred[idx] = s2b_labels[s2b_i]
                all_conf[idx] = s1_oof_conf[idx] * s2b_oof_conf[s2b_i]
            else:
                # Stage 1 misclassified as NON_MOTORIZED
                all_pred[idx] = "WALKING"
                all_conf[idx] = s1_oof_conf[idx] * 0.5
            s2b_i += 1

        # Also create a flat encoder for the 7-class output
        self._encoder = LabelEncoder()
        self._encoder.fit(list(NONMOTORIZED_MODES | MOTORIZED_MODES))
        self._feature_list = all_feature_cols  # used by is_fitted check

        oof_dict = {
            "trip_key": trip_keys,
            "true_label": all_true,
            "pred_label": all_pred,
            "confidence": all_conf,
        }
        if has_segment:
            oof_dict["segment"] = merged["segment"].values
        self._oof_predictions = pd.DataFrame(oof_dict)

        combined_f1 = f1_score(all_true, all_pred, average="macro")
        logger.info("Combined OOF macro F1: %.4f", combined_f1)

    def _train_single_stage(
        self,
        X: np.ndarray,
        labels: np.ndarray,
        feature_cols: list[str],
        cfg: ModeDetectConfig,
        stage_name: str,
    ) -> tuple[XGBClassifier, LabelEncoder, np.ndarray, np.ndarray]:
        """Train one XGBoost stage with K-fold CV. Returns (model, encoder, oof_preds, oof_conf)."""
        from sklearn.metrics import f1_score

        encoder = LabelEncoder()
        y = encoder.fit_transform(labels)
        n_classes = len(encoder.classes_)

        objective = "binary:logistic" if n_classes == 2 else "multi:softprob"
        xgb_kwargs = {
            "objective": objective,
            "tree_method": "hist",
            "random_state": cfg.random_state,
            "eval_metric": "logloss" if n_classes == 2 else "mlogloss",
        }
        if n_classes > 2:
            xgb_kwargs["num_class"] = n_classes
        n_jobs = cfg.n_jobs if cfg.n_jobs != -1 else os.cpu_count()
        xgb_kwargs["n_jobs"] = n_jobs
        if cfg.xgb_params:
            xgb_kwargs.update({k: v for k, v in cfg.xgb_params.items()
                               if k not in ("objective", "num_class", "eval_metric")})

        sample_weights = None
        if cfg.class_weight == "balanced":
            from sklearn.utils.class_weight import compute_sample_weight
            sample_weights = compute_sample_weight("balanced", y)

        skf = StratifiedKFold(n_splits=cfg.n_folds, shuffle=True, random_state=cfg.random_state)
        best_f1 = -1.0
        best_model = None
        oof_preds = np.full(len(y), -1, dtype=int)
        oof_conf = np.full(len(y), np.nan)

        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            clf = XGBClassifier(**xgb_kwargs)
            fit_kwargs = {}
            if sample_weights is not None:
                fit_kwargs["sample_weight"] = sample_weights[train_idx]
            clf.fit(X[train_idx], y[train_idx], **fit_kwargs)

            y_pred = clf.predict(X[val_idx])
            oof_preds[val_idx] = y_pred
            proba = clf.predict_proba(X[val_idx])
            oof_conf[val_idx] = proba.max(axis=1)
            f1 = f1_score(y[val_idx], y_pred, average="macro")
            logger.info("%s fold %d/%d — macro F1: %.4f", stage_name, fold + 1, cfg.n_folds, f1)

            if f1 > best_f1:
                best_f1 = f1
                best_model = clf

        return best_model, encoder, oof_preds, oof_conf

    def _forward_feature_selection(
        self,
        merged: pd.DataFrame,
        feature_cols: list[str],
        y: np.ndarray,
        xgb_kwargs: dict,
        cfg: ModeDetectConfig,
    ) -> list[str]:
        """Greedy forward feature selection on a single train/test split.

        Starts with no features, adds the one that improves macro F1 the
        most at each step. Stops when no feature improves the score.
        """
        from sklearn.metrics import f1_score
        from sklearn.model_selection import train_test_split

        X_all = merged[feature_cols]
        indices = np.arange(len(y))
        X_train, X_test, y_train, y_test, idx_train, _idx_test = train_test_split(
            X_all, y, indices, test_size=cfg.test_size, stratify=y, random_state=cfg.random_state,
        )

        # Compute sample weights for feature selection too
        sw_train = None
        if cfg.class_weight == "balanced":
            from sklearn.utils.class_weight import compute_sample_weight
            sw_train = compute_sample_weight("balanced", y_train)

        selected = []
        remaining = list(feature_cols)
        best_overall = None

        # Use threads for parallel candidate evaluation within each step.
        # XGBoost releases the GIL during C++ training, so threads work well.
        # Each XGBoost uses 1 thread; we run n_parallel candidates concurrently.
        n_parallel = min(cfg.n_jobs if cfg.n_jobs > 0 else (os.cpu_count() or 1), 15)
        # Force XGBoost to use 1 thread per model so threads don't fight
        xgb_single = {**xgb_kwargs, "n_jobs": 1}

        def _eval_candidate(candidate):
            cols = selected + [candidate]
            clf = XGBClassifier(**xgb_single)
            fit_kw = {"sample_weight": sw_train} if sw_train is not None else {}
            clf.fit(X_train[cols], y_train, **fit_kw)
            y_pred = clf.predict(X_test[cols])
            return candidate, f1_score(y_test, y_pred, average="macro")

        for step in range(len(feature_cols)):
            if n_parallel > 1 and len(remaining) > 1:
                with _cf.ThreadPoolExecutor(max_workers=n_parallel) as pool:
                    results = list(pool.map(_eval_candidate, remaining))
            else:
                results = [_eval_candidate(c) for c in remaining]

            best_feature, best_score = max(results, key=lambda x: x[1])

            if best_overall is not None and best_score <= best_overall:
                logger.info(
                    "Step %d: no improvement (%.4f <= %.4f). Stopping.",
                    step + 1, best_score, best_overall,
                )
                break

            selected.append(best_feature)
            remaining.remove(best_feature)
            best_overall = best_score
            logger.info(
                "Step %d: +%s → macro F1 = %.4f (%d features, %d remaining)",
                step + 1, best_feature, best_overall, len(selected), len(remaining),
            )

            if not remaining:
                break

        return selected

    def _tune_hyperparams(
        self,
        X: np.ndarray,
        y: np.ndarray,
        base_kwargs: dict,
        sample_weights: np.ndarray | None,
        cfg: ModeDetectConfig,
    ) -> dict:
        """Random search over XGBoost hyperparameters using 3-fold CV."""
        from sklearn.metrics import f1_score
        from sklearn.model_selection import StratifiedKFold as SKF

        rng = np.random.RandomState(cfg.random_state)

        param_space = {
            "n_estimators": [100, 200, 300, 500],
            "max_depth": [3, 4, 5, 6, 8, 10],
            "learning_rate": [0.01, 0.05, 0.1, 0.2, 0.3],
            "subsample": [0.7, 0.8, 0.9, 1.0],
            "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
            "min_child_weight": [1, 3, 5, 10],
            "gamma": [0, 0.1, 0.5, 1.0],
        }

        skf = SKF(n_splits=3, shuffle=True, random_state=cfg.random_state)
        best_score = -1.0
        best_params = {}

        for i in range(cfg.tuning_n_iter):
            candidate = {k: rng.choice(v) for k, v in param_space.items()}

            trial_kwargs = {**base_kwargs, **candidate}
            scores = []
            for train_idx, val_idx in skf.split(X, y):
                clf = XGBClassifier(**trial_kwargs)
                fit_kw = {}
                if sample_weights is not None:
                    fit_kw["sample_weight"] = sample_weights[train_idx]
                clf.fit(X[train_idx], y[train_idx], **fit_kw)
                y_pred = clf.predict(X[val_idx])
                scores.append(f1_score(y[val_idx], y_pred, average="macro"))

            mean_f1 = np.mean(scores)
            logger.info(
                "Tuning %d/%d — F1=%.4f | n_est=%s depth=%s lr=%s",
                i + 1, cfg.tuning_n_iter, mean_f1,
                candidate["n_estimators"], candidate["max_depth"],
                candidate["learning_rate"],
            )

            if mean_f1 > best_score:
                best_score = mean_f1
                best_params = candidate

        logger.info("Best tuning score: %.4f with %s", best_score, best_params)
        return best_params

    # ── Internal: feature merging ─────────────────────────────────────

    def _merge_features(
        self,
        stats: pd.DataFrame,
        pct_map: pd.DataFrame,
        stop_features: pd.DataFrame | None,
        route_features: pd.DataFrame | None,
        bus_seq_features: pd.DataFrame | None = None,
        metro_ep_features: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Merge all feature DataFrames on trip_key (+ segment if present)."""
        has_segment = "segment" in stats.columns
        merge_on = ["trip_key", "segment"] if has_segment else ["trip_key"]

        # Select only optimal percentile columns (if known) plus trip_key/segment
        if self._optimal_percentiles:
            keep_cols = merge_on + [c for c in self._optimal_percentiles if c in pct_map.columns]
            pct_map = pct_map[keep_cols]

        merged = stats.merge(pct_map, on=merge_on, how="left")

        if stop_features is not None:
            # Keep only optimal stop percentiles (if known) + non-percentile stop cols
            if self._optimal_stop_percentiles:
                stop_pct_cols = {c for c in stop_features.columns if "_P" in c and (
                    c.startswith("STOPS_MINDIST_P") or
                    c.startswith("STOPS_NUM_P") or
                    c.startswith("STOPS_CLOSEST_")
                )}
                keep = set(self._optimal_stop_percentiles)
                drop = stop_pct_cols - keep
                stop_features = stop_features.drop(columns=[c for c in drop if c in stop_features.columns])
            merged = merged.merge(stop_features, on=merge_on, how="left")

        if route_features is not None:
            merged = merged.merge(route_features, on=merge_on, how="left")

        if bus_seq_features is not None:
            merged = merged.merge(bus_seq_features, on=merge_on, how="left")

        if metro_ep_features is not None:
            merged = merged.merge(metro_ep_features, on=merge_on, how="left")

        return merged

    # ── Internal: external resource management ────────────────────────

    def _ensure_stop_resources(self, cfg: ModeDetectConfig) -> bool:
        """Lazy-load GTFS stops and BallTree. Returns True if available."""
        if self._stop_tree is not None:
            return True
        if not validate_gtfs(cfg):
            return False

        from .features.stops import build_stop_balltree, load_gtfs_stops

        try:
            stops = load_gtfs_stops(cfg.gtfs_dir)
            self._stop_tree, self._stop_df = build_stop_balltree(stops)
            return True
        except Exception as exc:
            logger.warning("Failed to load GTFS stops: %s", exc)
            return False

    def _ensure_route_resources(self, cfg: ModeDetectConfig) -> bool:
        """Lazy-load OSM route BallTrees. Returns True if available."""
        if self._route_balltrees:
            return True
        if not validate_osm(cfg):
            return False

        routes_dir = cfg.osm_routes_dir
        if routes_dir is None and cfg.osm_pbf_path is not None:
            logger.warning("OSM PBF provided but not extracted. Run .prepare_osm() first.")
            return False

        for mode in feat_routes.ALL_ROUTE_MODES:
            pq = routes_dir / f"{mode}.parquet"
            # Also check student-style naming: e.g. cycling_routes.parquet
            if not pq.exists():
                pq = routes_dir / f"{mode}_routes.parquet"
            if pq.exists():
                logger.info("Loading route BallTree: %s ...", mode)
                self._route_balltrees[mode] = feat_routes.build_route_balltree(
                    pq, densify_spacing_m=cfg.route_densify_spacing_m,
                    network_mode=mode if mode in feat_routes.NETWORK_MODES else None,
                )

        return bool(self._route_balltrees)

    def _compute_stop_features_fit(
        self, gps: pd.DataFrame, stats: pd.DataFrame, cfg: ModeDetectConfig,
    ) -> pd.DataFrame | None:
        """Compute stop features during fit (with optimal percentile selection)."""
        if not self._ensure_stop_resources(cfg):
            return None

        from .features.stops import compute_stop_features

        # Sort GPS consistently so per-point cache aligns with segment-level reuse
        gps = gps.sort_values([cfg.col_trip_key, cfg.col_timestamp]).reset_index(drop=True)
        ckpt = getattr(self, '_ckpt_dir', None)
        cache_path = ckpt / "03_stop_point_cache.npz" if ckpt else None
        stop_feats = compute_stop_features(
            gps, self._stop_tree, self._stop_df, cfg,
            point_cache_path=cache_path,
        )

        # JS divergence to select optimal percentile per stop feature group
        stop_pct_cols = [c for c in stop_feats.columns if "_P" in c and (
            c.startswith("STOPS_MINDIST_P") or
            c.startswith("STOPS_NUM_P") or
            c.startswith("STOPS_CLOSEST_")
        )]
        if stop_pct_cols:
            logger.info("Selecting optimal stop percentiles via JS divergence (%d candidates)...",
                        len(stop_pct_cols))
            self._optimal_stop_percentiles = self._find_optimal_stop_percentiles(
                stop_feats, stats, cfg, stop_pct_cols,
            )
            logger.info("Selected %d stop percentiles: %s",
                        len(self._optimal_stop_percentiles), self._optimal_stop_percentiles)

        return stop_feats

    def _find_optimal_stop_percentiles(
        self,
        stop_feats: pd.DataFrame,
        stats: pd.DataFrame,
        cfg: ModeDetectConfig,
        pct_cols: list[str],
    ) -> list[str]:
        """Select the best percentile per stop feature group using JS divergence.

        Same algorithm as ``find_optimal_percentiles`` but applied to stop columns.
        """
        from itertools import combinations
        from .features.percentiles import (
            _histogram_normalised,
            _jensen_shannon,
            _make_pooled_edges,
        )

        mode_col = cfg.col_main_mode
        df = stop_feats.merge(
            stats[["trip_key", mode_col]].drop_duplicates(),
            on="trip_key", how="inner",
        )

        # Drop rows where all stop percentiles are NaN
        check_col = next((c for c in pct_cols if "TRAM_P" in c and c.endswith("50")), None)
        if check_col and check_col in df.columns:
            df = df.dropna(subset=[check_col])

        modes = df[mode_col].dropna().unique()
        if len(modes) < 2:
            return []

        js_records = []
        for col in pct_cols:
            vals = df[col].dropna().values
            edges = _make_pooled_edges(vals)
            if edges is None:
                continue

            histograms = {}
            for m in modes:
                mv = df.loc[df[mode_col] == m, col].dropna().values
                if len(mv) == 0:
                    continue
                histograms[m] = _histogram_normalised(mv, edges)

            for a, b in combinations(histograms.keys(), 2):
                js = _jensen_shannon(histograms[a], histograms[b])
                js_records.append({"col": col, "js": js})

        if not js_records:
            return []

        import pandas as _pd
        df_js = _pd.DataFrame(js_records)
        df_agg = df_js.groupby("col")["js"].mean().reset_index()
        df_agg["feature"] = df_agg["col"].str.split("_P").str[0]
        best = df_agg.loc[df_agg.groupby("feature")["js"].idxmax(), "col"].tolist()
        return best

    def _compute_route_features(
        self, gps: pd.DataFrame, cfg: ModeDetectConfig,
    ) -> pd.DataFrame | None:
        """Compute route matching features."""
        if not self._ensure_route_resources(cfg):
            return None
        return feat_routes.compute_route_features(gps, self._route_balltrees, cfg)

    # ── Checks ────────────────────────────────────────────────────────

    # ── Checkpoint helpers ────────────────────────────────────────────

    @staticmethod
    def _ckpt_load(ckpt_dir: Path | None, name: str) -> pd.DataFrame | None:
        """Load a checkpoint parquet if it exists."""
        if ckpt_dir is None:
            return None
        path = ckpt_dir / name
        if path.exists():
            return pd.read_parquet(path)
        return None

    @staticmethod
    def _ckpt_save(ckpt_dir: Path | None, name: str, df: pd.DataFrame | None) -> None:
        """Save a DataFrame as a checkpoint parquet."""
        if ckpt_dir is None or df is None:
            return
        path = ckpt_dir / name
        df.to_parquet(path, index=False)
        logger.info("Checkpoint saved: %s (%d rows)", name, len(df))

    def _check_fitted(self) -> None:
        if not self.is_fitted:
            raise ModeDetectError(
                "ModeDetector is not fitted. Call .fit() first or load a saved model with ModeDetector.load()."
            )
