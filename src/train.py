"""Train, compare, and save the crop-yield AI model for Agri-Decisions.

Run this module directly (`python -m src.train`) to:
1. Load the cleaned Indian crop dataset and split by year (1997-2016 train, 2017-2020 test).
2. Double-check that target-leakage columns (`Production`, `Area`) are excluded.
3. Train and compare three models:
   - Simple Median Yield Baseline
   - Random Forest Regressor (compact)
   - Histogram Gradient Boosting Regressor
4. Evaluate every model on BOTH all crops and non-Coconut crops.
5. Select the winner using lowest non-Coconut RMSE and save it under 20 MB.
"""

from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

from src.config import (
    CATEGORICAL_FEATURES,
    EXCLUDED_DEFAULT_CROPS,
    FEATURE_COLUMNS,
    METRICS_PATH,
    MODEL_PATH,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    TRAIN_END_YEAR,
)
from src.data import load_clean_data, split_train_test
from src.model import (
    FORBIDDEN_LEAKAGE_COLUMNS,
    MedianYieldBaseline,
    assert_no_leakage_in_config,
    validate_feature_columns,
)

MAX_MODEL_SIZE_MB = 20.0
HEARTBEAT_INTERVAL_SECONDS = 15.0


def log_heartbeat(message: str) -> None:
    """Print a timestamped progress message so long runs stay visibly active."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[heartbeat {timestamp}] {message}", flush=True)


@contextmanager
def heartbeat_step(step_name: str, interval: float = HEARTBEAT_INTERVAL_SECONDS) -> Iterator[None]:
    """Emit periodic `[heartbeat]` updates if a training step runs longer than 15s."""
    stop_event = threading.Event()
    start_time = time.perf_counter()

    def _beat() -> None:
        while not stop_event.wait(interval):
            elapsed = time.perf_counter() - start_time
            log_heartbeat(f"Still working on: {step_name} ({elapsed:.1f}s elapsed)...")

    thread = threading.Thread(target=_beat, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop_event.set()
        thread.join(timeout=1.0)


def _build_models() -> list[tuple[str, str, Any]]:
    """Create the three candidate models to compare."""
    # Random Forest with one-hot encoded categories (kept compact so the saved file is small).
    rf_preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("num", "passthrough", NUMERIC_FEATURES),
        ]
    )
    random_forest = Pipeline(
        steps=[
            ("preprocess", rf_preprocessor),
            (
                "model",
                TransformedTargetRegressor(
                    regressor=RandomForestRegressor(
                        n_estimators=120,
                        max_depth=24,
                        min_samples_leaf=2,
                        random_state=42,
                        n_jobs=-1,
                    ),
                    func=np.log1p,
                    inverse_func=np.expm1,
                ),
            ),
        ]
    )

    # HistGradientBoosting with ordinal-encoded categories treated natively as categories.
    hgb_preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                CATEGORICAL_FEATURES,
            ),
            ("num", "passthrough", NUMERIC_FEATURES),
        ]
    )
    cat_indices = list(range(len(CATEGORICAL_FEATURES)))
    hist_gb = Pipeline(
        steps=[
            ("preprocess", hgb_preprocessor),
            (
                "model",
                TransformedTargetRegressor(
                    regressor=HistGradientBoostingRegressor(
                        categorical_features=cat_indices,
                        max_iter=300,
                        max_depth=10,
                        learning_rate=0.05,
                        random_state=42,
                    ),
                    func=np.log1p,
                    inverse_func=np.expm1,
                ),
            ),
        ]
    )

    return [
        (
            "Median Yield Baseline",
            "Simple benchmark that predicts each crop's typical (median) past yield "
            "for the same state and season.",
            MedianYieldBaseline(),
        ),
        (
            "Random Forest Regressor",
            "An ensemble of 100 decision trees (max depth 18) trained on historical "
            "crop, weather, and fertilizer patterns.",
            random_forest,
        ),
        (
            "HistGradientBoosting Regressor",
            "A fast boosting model that learns from previous mistakes step by step, "
            "with built-in support for crop, state, and season categories.",
            hist_gb,
        ),
    ]


def _compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
    """Calculate standard accuracy metrics for a slice of test rows."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
        "row_count": int(len(y_true)),
    }


def _evaluate_model(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    non_coconut_mask: pd.Series,
) -> dict[str, dict[str, float | int]]:
    """Evaluate a fitted model on both all crops and non-Coconut crops."""
    raw_preds = np.asarray(model.predict(X_test), dtype=float)
    preds = np.clip(raw_preds, 0.0, None)

    y_all = np.asarray(y_test, dtype=float)
    all_metrics = _compute_regression_metrics(y_all, preds)

    mask = np.asarray(non_coconut_mask, dtype=bool)
    non_coconut_metrics = _compute_regression_metrics(y_all[mask], preds[mask])

    return {
        "all_crops": all_metrics,
        "non_coconut": non_coconut_metrics,
    }


def train_and_save_models(
    model_path: Path | str = MODEL_PATH,
    metrics_path: Path | str = METRICS_PATH,
) -> dict[str, Any]:
    """Run the full training, evaluation, comparison, and saving workflow."""
    log_heartbeat("Starting Agri-Decisions AI model training pipeline...")

    # Strict leakage guard before loading or touching any model inputs.
    assert_no_leakage_in_config()
    validate_feature_columns(FEATURE_COLUMNS)
    log_heartbeat(
        f"Leakage guard passed: verified {list(FORBIDDEN_LEAKAGE_COLUMNS)} are NOT in FEATURE_COLUMNS."
    )

    df = load_clean_data()
    train_df, test_df = split_train_test(df, train_end_year=TRAIN_END_YEAR)

    X_train = train_df[FEATURE_COLUMNS].copy()
    y_train = train_df[TARGET_COLUMN].copy()
    X_test = test_df[FEATURE_COLUMNS].copy()
    y_test = test_df[TARGET_COLUMN].copy()

    # Double-check the actual feature matrices passed into training.
    validate_feature_columns(X_train.columns)
    validate_feature_columns(X_test.columns)

    non_coconut_train_mask = ~train_df["Crop"].isin(EXCLUDED_DEFAULT_CROPS)
    non_coconut_test_mask = ~test_df["Crop"].isin(EXCLUDED_DEFAULT_CROPS)

    train_years = f"{int(train_df['Crop_Year'].min())}-{int(train_df['Crop_Year'].max())}"
    test_years = f"{int(test_df['Crop_Year'].min())}-{int(test_df['Crop_Year'].max())}"

    log_heartbeat(
        f"Loaded data split: train={len(train_df):,} rows ({train_years}), "
        f"test={len(test_df):,} rows ({test_years}, "
        f"{int(non_coconut_test_mask.sum()):,} non-Coconut rows)."
    )

    comparison: list[dict[str, Any]] = []
    fitted_models: dict[str, Any] = {}

    for name, description, estimator in _build_models():
        log_heartbeat(f"Fitting model: {name}...")
        fit_start = time.perf_counter()
        with heartbeat_step(f"fitting {name}"):
            estimator.fit(X_train, y_train)
        fit_seconds = round(time.perf_counter() - fit_start, 2)
        log_heartbeat(f"Finished fitting {name} in {fit_seconds:.2f}s. Evaluating on test years...")

        scores = _evaluate_model(estimator, X_test, y_test, non_coconut_test_mask)
        log_heartbeat(
            f"Evaluated {name} | "
            f"Non-Coconut RMSE={scores['non_coconut']['RMSE']:.4f}, "
            f"MAE={scores['non_coconut']['MAE']:.4f}, R2={scores['non_coconut']['R2']:.4f} | "
            f"All-Crops RMSE={scores['all_crops']['RMSE']:.4f}, "
            f"MAE={scores['all_crops']['MAE']:.4f}, R2={scores['all_crops']['R2']:.4f}"
        )

        fitted_models[name] = estimator
        comparison.append(
            {
                "model_name": name,
                "description": description,
                "fit_time_seconds": fit_seconds,
                "all_crops": scores["all_crops"],
                "non_coconut": scores["non_coconut"],
            }
        )

    # Select winner based on lowest non-Coconut RMSE.
    winner = min(comparison, key=lambda entry: entry["non_coconut"]["RMSE"])
    best_name = str(winner["model_name"])
    best_model = fitted_models[best_name]

    log_heartbeat(
        f"Winner selected: {best_name} (lowest non-Coconut RMSE = "
        f"{winner['non_coconut']['RMSE']:.4f} tonnes/ha)."
    )

    # Save winning model with compression and verify size < 20 MB.
    out_model_path = Path(model_path)
    out_model_path.parent.mkdir(parents=True, exist_ok=True)
    log_heartbeat(f"Saving winning model to '{out_model_path}' with compress=3...")
    with heartbeat_step(f"saving {out_model_path}"):
        joblib.dump(best_model, out_model_path, compress=3)

    model_size_bytes = out_model_path.stat().st_size
    model_size_mb = round(model_size_bytes / (1024 * 1024), 3)
    size_ok = model_size_mb < MAX_MODEL_SIZE_MB
    if not size_ok:
        raise RuntimeError(
            f"Saved model '{out_model_path}' is {model_size_mb:.2f} MB, which exceeds "
            f"the {MAX_MODEL_SIZE_MB:.0f} MB limit."
        )
    log_heartbeat(f"Saved model size verified: {model_size_mb:.3f} MB (< {MAX_MODEL_SIZE_MB:.0f} MB).")

    metrics_payload: dict[str, Any] = {
        "selected_model": best_name,
        "selection_criterion": "Lowest RMSE on non-Coconut crops (test years 2017-2020).",
        "selection_reason": (
            "Coconut yields in this dataset are counted in individual nuts per hectare "
            "(often thousands per hectare), while other crops are counted in tonnes per "
            "hectare (usually under 100). If we picked the winner using all crops mixed "
            "together, Coconut errors would drown out every regular food crop. Choosing "
            "by non-Coconut RMSE picks the model that is most accurate for normal crops."
        ),
        "metric_explanations": {
            "MAE": (
                "Mean Absolute Error — the average size of the model's prediction miss "
                "in the same units as yield (tonnes per hectare for non-Coconut crops). "
                "Lower is better."
            ),
            "RMSE": (
                "Root Mean Squared Error — like MAE, but penalizes big mistakes more "
                "heavily. Lower is better."
            ),
            "R2": (
                "R-squared (R²) — how much of the ups and downs in real yields the model "
                "explains. 1.0 is perfect, 0.0 is no better than guessing the average, "
                "and below 0.0 is worse than guessing the average."
            ),
        },
        "train_split": {
            "years": train_years,
            "row_count": int(len(train_df)),
            "non_coconut_row_count": int(non_coconut_train_mask.sum()),
        },
        "test_split": {
            "years": test_years,
            "row_count": int(len(test_df)),
            "non_coconut_row_count": int(non_coconut_test_mask.sum()),
        },
        "feature_columns": list(FEATURE_COLUMNS),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "numeric_features": list(NUMERIC_FEATURES),
        "target_column": TARGET_COLUMN,
        "excluded_for_selection": list(EXCLUDED_DEFAULT_CROPS),
        "leakage_guard": {
            "passed": True,
            "blocked_columns": list(FORBIDDEN_LEAKAGE_COLUMNS),
            "note": (
                "Production and Area were strictly excluded from the AI model inputs "
                "because Yield is calculated directly as Production divided by Area."
            ),
        },
        "model_file_path": str(out_model_path).replace("\\", "/"),
        "model_file_size_mb": model_size_mb,
        "model_size_under_20mb": size_ok,
        "comparison": comparison,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    out_metrics_path = Path(metrics_path)
    out_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with out_metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    log_heartbeat(f"Saved model metrics and explanations to '{out_metrics_path}'.")
    log_heartbeat("Training pipeline complete!")
    return metrics_payload


def main() -> None:
    """Entry point for `python -m src.train`."""
    payload = train_and_save_models()
    print("\n=== Model Comparison Summary ===")
    for entry in payload["comparison"]:
        nc = entry["non_coconut"]
        ac = entry["all_crops"]
        marker = " [WINNER]" if entry["model_name"] == payload["selected_model"] else ""
        print(
            f"- {entry['model_name']}{marker} ({entry['fit_time_seconds']:.2f}s)\n"
            f"    Non-Coconut ({nc['row_count']:,} rows): "
            f"MAE={nc['MAE']:.4f} | RMSE={nc['RMSE']:.4f} | R2={nc['R2']:.4f}\n"
            f"    All Crops   ({ac['row_count']:,} rows): "
            f"MAE={ac['MAE']:.4f} | RMSE={ac['RMSE']:.4f} | R2={ac['R2']:.4f}"
        )
    print(f"\nSaved model: {payload['model_file_path']} ({payload['model_file_size_mb']:.3f} MB)")
    print(f"Saved metrics: {METRICS_PATH}")


if __name__ == "__main__":
    main()
