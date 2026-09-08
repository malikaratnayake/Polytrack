"""
trait_classifier.py
====================
Wraps the vendored TRAIT feature extractor (trait_features.py) and a bundled
XGBoost model to score a saved insect track for how much its trajectory
shape looks like a real insect versus noise (wind-blown debris, shadows,
etc). Trained on honeybee trajectories from TRAIT's own camera-trap
dataset (see models/trait/xgboost_prauc_results.json) - a different domain
to any given Polytrack deployment, so treat the score as informational
until validated against Polytrack's own verified tracks.

Recorder scores every saved track and appends the result to
verification_Info.csv (see Recorder._trait_score in insect_recorder.py).
It never influences whether a track is kept.
"""

import logging

import numpy as np
import pandas as pd

from polytrack.trait_features import ALL_FEATURES, extract_all_features, smooth_coords

LOGGER = logging.getLogger()


class TraitClassifier:

    def __init__(self,
                 model_path: str,
                 threshold: float = 0.53,
                 sg_window: int = 11,
                 sg_poly: int = 2) -> None:
        import xgboost as xgb  # local import: xgboost stays optional unless TRAIT scoring is enabled

        self.threshold = threshold
        self.sg_window = sg_window
        self.sg_poly = sg_poly
        self._xgb = xgb
        self._booster = xgb.Booster()
        self._booster.load_model(model_path)
        LOGGER.info(f"TRAIT classifier loaded: {model_path}")

    def score_track(self, insect_track: list, fps: float) -> tuple[float | None, str | None]:
        """
        insect_track: the per-frame record list Recorder accumulates for a
        track (as passed to save_track), each record [nframe, x, y, ...]
        with x/y None on occlusion frames.

        Returns (probability, label) with label "insect" or "not_insect",
        or (None, None) if the track has fewer than 5 detected positions
        (TRAIT's own minimum for full feature extraction).
        """
        frames = [record[0] for record in insect_track]
        xs = [record[1] for record in insect_track]
        ys = [record[2] for record in insect_track]

        if sum(1 for x in xs if x is not None) < 5:
            return None, None

        df = pd.DataFrame({"nframe": frames, "x": xs, "y": ys}).astype(
            {"nframe": "int64", "x": "float64", "y": "float64"}
        )

        # Mirrors TRAIT's generate_features.build_feature_table on-the-fly
        # smoothing exactly (positional NaN-fill, then Savitzky-Golay) -
        # the path the bundled model was actually trained on.
        x_raw = df["x"].to_numpy(dtype=float)
        y_raw = df["y"].to_numpy(dtype=float)
        idx = np.arange(len(x_raw))
        for arr in (x_raw, y_raw):
            nans = np.isnan(arr)
            if nans.any() and (~nans).any():
                arr[nans] = np.interp(idx[nans], idx[~nans], arr[~nans])
        sx, sy = smooth_coords(x_raw, y_raw, method="savgol", window_length=self.sg_window, polyorder=self.sg_poly)
        df["sx"] = sx
        df["sy"] = sy

        feats = extract_all_features(
            df, fps=fps, xcol="sx", ycol="sy", fcol="nframe", xcol_raw="x", ycol_raw="y",
        )
        vector = np.array([[feats[name] for name in ALL_FEATURES]], dtype=float)
        dmatrix = self._xgb.DMatrix(vector, feature_names=ALL_FEATURES, missing=np.nan)
        probability = float(self._booster.predict(dmatrix)[0])
        label = "insect" if probability >= self.threshold else "not_insect"
        return probability, label
