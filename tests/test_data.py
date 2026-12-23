"""Beginner-friendly tests for loading, cleaning, and summarizing the crop data."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src.config import DATA_SUMMARY_PATH, RAW_DATA_PATH, TRAIN_END_YEAR
from src.data import (
    compute_rainfall_thresholds,
    get_candidate_crops,
    get_historical_baseline_plan,
    get_rainfall_info,
    load_clean_data,
    split_train_test,
)


@pytest.fixture(scope="module")
def clean_df() -> pd.DataFrame:
    """Load and clean the full historical Indian crop dataset once per test run."""
    return load_clean_data(RAW_DATA_PATH)


@pytest.fixture(scope="module")
def thresholds_df(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Compute Dry/Normal/Wet rainfall thresholds using only the training years."""
    train_df, _ = split_train_test(clean_df, train_end_year=TRAIN_END_YEAR)
    return compute_rainfall_thresholds(train_df)


def test_clean_data_keeps_all_rows_and_trims_spaces(clean_df: pd.DataFrame) -> None:
    """Cleaning must keep all 19,689 rows and strip extra spaces from text labels."""
    assert len(clean_df) == 19689
    for col in ("Crop", "Season", "State"):
        values = clean_df[col].astype(str)
        assert (values == values.str.strip()).all(), f"Extra spaces left in column '{col}'."


def test_derived_columns_and_known_quirk_counts(clean_df: pd.DataFrame) -> None:
    """Helper columns should exist and match the known counts of unusual records."""
    expected_cols = {
        "fert_per_ha",
        "calc_yield",
        "is_coconut",
        "is_zero_yield",
        "is_yield_mismatch",
    }
    assert expected_cols.issubset(set(clean_df.columns))

    assert int(clean_df["is_zero_yield"].sum()) == 112
    assert int(clean_df["is_yield_mismatch"].sum()) == 1441
    assert int(clean_df["is_coconut"].sum()) == 172


def test_time_aware_split_has_no_year_overlap(clean_df: pd.DataFrame) -> None:
    """Training years must be <= 2016 and test years must be >= 2017 with no overlap."""
    train_df, test_df = split_train_test(clean_df, train_end_year=TRAIN_END_YEAR)

    assert not train_df.empty
    assert not test_df.empty
    assert int(train_df["Crop_Year"].max()) <= 2016
    assert int(test_df["Crop_Year"].min()) >= 2017
    assert set(train_df["Crop_Year"]).isdisjoint(set(test_df["Crop_Year"]))
    assert len(train_df) + len(test_df) == len(clean_df)


def test_rainfall_thresholds_and_info_descriptions(thresholds_df: pd.DataFrame) -> None:
    """Dry (p25) <= Normal (p50) <= Wet (p75) and friendly text should be returned."""
    assert (thresholds_df["p25"] <= thresholds_df["p50"]).all()
    assert (thresholds_df["p50"] <= thresholds_df["p75"]).all()

    for tier in (
        "Dry Year (Less Rain)",
        "Normal Year (Average Rain)",
        "Wet Year (More Rain)",
    ):
        info = get_rainfall_info(thresholds_df, state="Assam", season="Kharif", tier=tier)
        assert info["p25"] <= info["p50"] <= info["p75"]
        assert info["p25"] <= info["rainfall_mm"] <= info["p75"]
        assert isinstance(info["description"], str) and len(info["description"]) > 20

    # Sparse / unknown state+season should fall back safely instead of crashing.
    fallback_info = get_rainfall_info(
        thresholds_df,
        state="Example Unknown State",
        season="Kharif",
        tier="Dry Year (Less Rain)",
    )
    assert fallback_info["used_fallback"] is True
    assert fallback_info["p25"] <= fallback_info["p50"] <= fallback_info["p75"]
    assert "no exact training record" in fallback_info["description"].lower()


def test_candidate_crops_coconut_toggle(clean_df: pd.DataFrame) -> None:
    """Coconut should be hidden by default and shown when include_coconut=True."""
    default_crops = get_candidate_crops(
        clean_df, state="Kerala", season="Whole Year", include_coconut=False
    )
    with_coconut = get_candidate_crops(
        clean_df, state="Kerala", season="Whole Year", include_coconut=True
    )

    assert "Coconut" not in default_crops["Crop"].tolist()
    assert "Coconut" in with_coconut["Crop"].tolist()


def test_historical_baseline_plan_sums_to_total_land(clean_df: pd.DataFrame) -> None:
    """The historical baseline land split should add up to the requested farm size."""
    total_land = 25.0
    plan = get_historical_baseline_plan(
        clean_df,
        state="Assam",
        season="Kharif",
        total_land_ha=total_land,
        include_coconut=False,
    )

    assert not plan.empty
    assert abs(float(plan["allocated_ha"].sum()) - total_land) < 0.05
    assert (plan["allocated_ha"] >= 0).all()


def test_data_summary_artifact_exists_and_matches_counts() -> None:
    """The saved data_summary.json file should exist and match the key dataset totals."""
    assert DATA_SUMMARY_PATH.exists(), f"Missing summary file: {DATA_SUMMARY_PATH}"

    with DATA_SUMMARY_PATH.open("r", encoding="utf-8") as f:
        summary = json.load(f)

    assert summary["row_count"] == 19689
    assert summary["unique_states_count"] == 30
    assert summary["unique_seasons_count"] == 6
    assert summary["unique_crops_count"] == 55
    assert summary["data_quirks"]["zero_yield_count"] == 112
    assert summary["data_quirks"]["yield_mismatch_count"] == 1441
    assert summary["data_quirks"]["coconut_stats"]["row_count"] == 172
