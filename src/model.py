"""Load the trained crop-yield AI model and make safe, leakage-free predictions.

This module provides:
- A strict leakage guard that blocks ``Production`` and ``Area`` from ever
  being used as AI input features (because ``Yield = Production / Area``).
- ``MedianYieldBaseline``: a simple, beginner-friendly benchmark model that
  predicts each crop's typical past yield.
- Helper functions to load the saved model/metrics and predict yields for a
  DataFrame or a list of candidate crops.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

from src.config import FEATURE_COLUMNS, METRICS_PATH, MODEL_PATH

# Columns that directly reveal the answer (Yield = Production / Area).
# Including them in training features would be "cheating" (target leakage).
FORBIDDEN_LEAKAGE_COLUMNS: tuple[str, ...] = ("Production", "Area")


def validate_feature_columns(columns: Iterable[str]) -> list[str]:
    """Make sure feature columns do not contain target-leakage columns.

    Raises a ``ValueError`` with a plain-English message if ``Production`` or
    ``Area`` is found in ``columns``.
    """
    col_list = list(columns)
    leaked = [col for col in FORBIDDEN_LEAKAGE_COLUMNS if col in col_list]
    if leaked:
        leaked_str = ", ".join(leaked)
        raise ValueError(
            f"Target leakage detected! These columns are not allowed as AI model "
            f"inputs because they directly reveal Yield: {leaked_str}."
        )
    return col_list


def assert_no_leakage_in_config() -> None:
    """Verify the shared ``FEATURE_COLUMNS`` config contains no leakage columns."""
    validate_feature_columns(FEATURE_COLUMNS)


class MedianYieldBaseline(BaseEstimator, RegressorMixin):
    """Simple baseline that predicts the typical (median) historical yield.

    How it makes a guess for a given row:
    1. First look up the median yield for that exact ``(State, Season, Crop)``.
    2. If that exact mix was never seen during training, use the median yield
       for that ``Crop`` across all states and seasons.
    3. If the crop itself was never seen, fall back to the overall median yield.
    """

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "MedianYieldBaseline":
        """Learn median historical yields from the training data."""
        validate_feature_columns(X.columns)

        data = X[["State", "Season", "Crop"]].copy()
        target = pd.Series(np.asarray(y, dtype=float), index=data.index, name="Yield")
        data["Yield"] = target

        self.overall_median_: float = float(target.median())
        self.crop_medians_: dict[str, float] = (
            data.groupby("Crop")["Yield"].median().astype(float).to_dict()
        )
        self.group_medians_: dict[tuple[str, str, str], float] = {
            (str(state), str(season), str(crop)): float(val)
            for (state, season, crop), val in (
                data.groupby(["State", "Season", "Crop"])["Yield"].median().items()
            )
        }
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict typical yield for each row using the fallback lookup rules."""
        validate_feature_columns(X.columns)

        preds = np.empty(len(X), dtype=float)
        states = X["State"].astype(str).str.strip().tolist()
        seasons = X["Season"].astype(str).str.strip().tolist()
        crops = X["Crop"].astype(str).str.strip().tolist()

        for i, (state, season, crop) in enumerate(zip(states, seasons, crops)):
            key = (state, season, crop)
            if key in self.group_medians_:
                preds[i] = self.group_medians_[key]
            elif crop in self.crop_medians_:
                preds[i] = self.crop_medians_[crop]
            else:
                preds[i] = self.overall_median_
        return preds


def load_model(path: Path | str = MODEL_PATH) -> Any:
    """Load the saved yield prediction model from disk."""
    model_path = Path(path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Could not find the trained AI model at '{model_path}'. "
            "Run `python -m src.train` first to create it."
        )
    return joblib.load(model_path)


def load_metrics(path: Path | str = METRICS_PATH) -> dict[str, Any]:
    """Load the saved model comparison metrics and explanations from JSON."""
    metrics_path = Path(path)
    if not metrics_path.exists():
        raise FileNotFoundError(
            f"Could not find the model metrics file at '{metrics_path}'. "
            "Run `python -m src.train` first to create it."
        )
    with metrics_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def predict_yields(model: Any, df: pd.DataFrame) -> np.ndarray:
    """Predict crop yields for a DataFrame and clip negative values to 0.0.

    Checks that the shared feature list has no target leakage and that all
    required columns exist in ``df``. Only the approved feature columns are
    passed to the model.
    """
    assert_no_leakage_in_config()

    missing = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing:
        missing_str = ", ".join(missing)
        raise ValueError(
            f"Cannot predict yields because these required columns are missing: {missing_str}."
        )

    if df.empty:
        return np.array([], dtype=float)

    features = df[FEATURE_COLUMNS].copy()
    validate_feature_columns(features.columns)

    raw_preds = np.asarray(model.predict(features), dtype=float)
    return np.clip(raw_preds, 0.0, None)


def predict_crop_yields(
    model: Any,
    candidate_crops: Sequence[str],
    state: str,
    season: str,
    year: int,
    rainfall_mm: float,
    fert_per_ha: float,
) -> pd.DataFrame:
    """Predict expected yield for each candidate crop under one farm scenario.

    Returns a DataFrame with two columns:
    - ``Crop``: the crop name
    - ``predicted_yield``: the AI estimate (never below 0.0)
    """
    crops = [str(crop).strip() for crop in candidate_crops if str(crop).strip()]
    if not crops:
        return pd.DataFrame(columns=["Crop", "predicted_yield"])

    input_df = pd.DataFrame(
        {
            "Crop": crops,
            "Crop_Year": int(year),
            "Season": str(season).strip(),
            "State": str(state).strip(),
            "Annual_Rainfall": float(rainfall_mm),
            "fert_per_ha": float(fert_per_ha),
        }
    )

    preds = predict_yields(model, input_df)
    return pd.DataFrame(
        {
            "Crop": crops,
            "predicted_yield": preds.astype(float),
        }
    )
