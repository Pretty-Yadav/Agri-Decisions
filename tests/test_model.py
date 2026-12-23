"""Beginner-friendly tests for the leakage-free crop yield AI model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import FEATURE_COLUMNS, METRICS_PATH, MODEL_PATH
from src.model import (
    load_metrics,
    load_model,
    predict_crop_yields,
    predict_yields,
    validate_feature_columns,
)


def test_feature_columns_block_target_leakage() -> None:
    """Production and Area must never be used as model inputs."""
    assert "Production" not in FEATURE_COLUMNS
    assert "Area" not in FEATURE_COLUMNS

    with pytest.raises(ValueError, match="Production"):
        validate_feature_columns(["Crop", "Production"])

    with pytest.raises(ValueError, match="Area"):
        validate_feature_columns(["Crop", "Area"])


def test_saved_model_exists_and_is_small() -> None:
    """The saved model file should exist and stay under 20 MB for easy deployment."""
    assert MODEL_PATH.exists(), f"Missing model file: {MODEL_PATH}"
    size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
    assert size_mb < 20.0, f"Model file is too large: {size_mb:.2f} MB (limit: 20 MB)."


def test_metrics_file_contains_all_models_and_winner() -> None:
    """metrics.json should record both all-crop and non-Coconut scores for 3 models."""
    assert METRICS_PATH.exists(), f"Missing metrics file: {METRICS_PATH}"
    metrics = load_metrics(METRICS_PATH)

    comparison = metrics.get("comparison", [])
    assert len(comparison) == 3

    model_names = [entry["model_name"] for entry in comparison]
    assert metrics.get("selected_model") in model_names

    for entry in comparison:
        for group_key in ("all_crops", "non_coconut"):
            assert group_key in entry
            for score_key in ("MAE", "RMSE", "R2"):
                assert score_key in entry[group_key]
                assert np.isfinite(float(entry[group_key][score_key]))


def test_model_predictions_are_valid_and_non_negative() -> None:
    """Both predict_yields() and predict_crop_yields() should return clean, finite numbers."""
    model = load_model(MODEL_PATH)

    sample_df = pd.DataFrame(
        {
            "Crop": ["Rice", "Maize", "Jute"],
            "Crop_Year": [2020, 2020, 2020],
            "Season": ["Kharif", "Kharif", "Kharif"],
            "State": ["Assam", "Assam", "Assam"],
            "Annual_Rainfall": [2200.0, 2200.0, 2200.0],
            "fert_per_ha": [193.61, 193.61, 193.61],
        }
    )

    preds = predict_yields(model, sample_df)
    assert len(preds) == len(sample_df)
    assert np.isfinite(preds).all()
    assert (preds >= 0.0).all()

    crop_preds_df = predict_crop_yields(
        model=model,
        candidate_crops=["Rice", "Maize", "Jute"],
        state="Assam",
        season="Kharif",
        year=2020,
        rainfall_mm=2200.0,
        fert_per_ha=193.61,
    )
    assert list(crop_preds_df.columns) == ["Crop", "predicted_yield"]
    assert len(crop_preds_df) == 3
    assert np.isfinite(crop_preds_df["predicted_yield"].to_numpy()).all()
    assert (crop_preds_df["predicted_yield"] >= 0.0).all()
