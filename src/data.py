"""Load, clean, check, and summarize the Indian crop yield dataset.

Run this module directly (`python -m src.data`) to rebuild
`artifacts/data_summary.json` and print a plain-English check of the data.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    DATA_SUMMARY_PATH,
    EXCLUDED_DEFAULT_CROPS,
    RAINFALL_TIERS,
    RAW_DATA_PATH,
    SEASON_LABELS,
    TRAIN_END_YEAR,
)


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Divide two columns safely, returning NaN when the bottom number is 0."""
    denom = denominator.replace(0, np.nan)
    return numerator / denom


def load_raw_data(path: Path | str = RAW_DATA_PATH) -> pd.DataFrame:
    """Read the untouched CSV file of historical Indian crop records."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Could not find the crop dataset at '{csv_path}'. "
            "Make sure the file exists before running this step."
        )
    return pd.read_csv(csv_path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Tidy text columns, add per-hectare numbers, and flag known data quirks.

    Important: this function keeps ALL rows (19,689 in the original dataset).
    Instead of quietly deleting unusual records, it marks them with simple
    True/False flag columns so downstream steps can handle them transparently.
    """
    cleaned = df.copy()

    # Remove extra spaces around names (e.g. "Kharif     " -> "Kharif").
    for col in ("Crop", "Season", "State"):
        cleaned[col] = cleaned[col].astype(str).str.strip()

    # Ensure year is stored as a whole number.
    cleaned["Crop_Year"] = cleaned["Crop_Year"].astype(int)

    # Calculate per-hectare rates safely.
    cleaned["fert_per_ha"] = _safe_divide(cleaned["Fertilizer"], cleaned["Area"])
    cleaned["calc_yield"] = _safe_divide(cleaned["Production"], cleaned["Area"])

    # Add plain-English quality flags without dropping any rows.
    cleaned["is_coconut"] = cleaned["Crop"].isin(EXCLUDED_DEFAULT_CROPS)
    cleaned["is_zero_yield"] = cleaned["Yield"] == 0
    cleaned["is_yield_mismatch"] = (
        (cleaned["Yield"] - cleaned["calc_yield"]).abs() > 1.0
    ).fillna(False)

    return cleaned


def load_clean_data(path: Path | str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV file and return the cleaned, flagged DataFrame."""
    return clean_data(load_raw_data(path))


def split_train_test(
    df: pd.DataFrame,
    train_end_year: int = TRAIN_END_YEAR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split data by year so the AI learns on older years and is tested on newer ones.

    With the default `train_end_year=2016`:
    - Training set: 1997 to 2016
    - Test set: 2017 to 2020
    """
    train_df = df.loc[df["Crop_Year"] <= train_end_year].copy()
    test_df = df.loc[df["Crop_Year"] > train_end_year].copy()
    return train_df, test_df


def compute_rainfall_thresholds(train_df: pd.DataFrame) -> pd.DataFrame:
    """Compute Dry (p25), Normal (p50), and Wet (p75) rainfall amounts from training data only.

    For each State and Season, we look at the distinct years in the training set
    so that a state growing 20 crops in one rainy year doesn't get counted 20 times.
    If a State+Season pair has fewer than 3 distinct years, we fall back to the
    same Season across all states, and finally to the whole training dataset.
    """
    # Deduplicate to one rainfall value per (State, Season, Crop_Year).
    yearly_rain = (
        train_df.groupby(["State", "Season", "Crop_Year"], as_index=False)[
            "Annual_Rainfall"
        ]
        .median()
    )

    overall_p25, overall_p50, overall_p75 = np.percentile(
        yearly_rain["Annual_Rainfall"], [25, 50, 75]
    )

    season_stats: dict[str, tuple[float, float, float, int]] = {}
    for season, grp in yearly_rain.groupby("Season"):
        n_years = int(grp["Crop_Year"].nunique())
        p25, p50, p75 = np.percentile(grp["Annual_Rainfall"], [25, 50, 75])
        season_stats[str(season)] = (float(p25), float(p50), float(p75), n_years)

    rows: list[dict[str, Any]] = []
    for (state, season), grp in yearly_rain.groupby(["State", "Season"]):
        n_years = int(grp["Crop_Year"].nunique())
        if n_years >= 3:
            p25, p50, p75 = np.percentile(grp["Annual_Rainfall"], [25, 50, 75])
            used_fallback = False
            fallback_level = "state_season"
            source_note = (
                f"Based on {n_years} past years of {season} records in {state}."
            )
        elif season in season_stats and season_stats[str(season)][3] >= 3:
            p25, p50, p75, s_years = season_stats[str(season)]
            used_fallback = True
            fallback_level = "season"
            source_note = (
                f"Used average {season} rainfall across India ({s_years} years) "
                f"because {state} only has {n_years} year(s) of data for this season."
            )
        else:
            p25, p50, p75 = overall_p25, overall_p50, overall_p75
            used_fallback = True
            fallback_level = "overall"
            source_note = (
                f"Used overall India rainfall averages because {state} ({season}) "
                f"has fewer than 3 years of data."
            )

        rows.append(
            {
                "State": str(state),
                "Season": str(season),
                "years_count": n_years,
                "p25": float(round(p25, 2)),
                "p50": float(round(p50, 2)),
                "p75": float(round(p75, 2)),
                "used_fallback": used_fallback,
                "fallback_level": fallback_level,
                "source_note": source_note,
            }
        )

    thresholds = pd.DataFrame(rows).sort_values(["State", "Season"]).reset_index(drop=True)
    return thresholds


def get_rainfall_info(
    thresholds_df: pd.DataFrame,
    state: str,
    season: str,
    tier: str = "Normal Year (Average Rain)",
) -> dict[str, Any]:
    """Look up the rainfall amount (in mm) for a State, Season, and simple tier label.

    Returns a dictionary with `rainfall_mm`, `p25`, `p50`, `p75`, `used_fallback`,
    and a plain-English `description` that can be shown directly in the UI.
    """
    if tier not in RAINFALL_TIERS:
        valid = ", ".join(RAINFALL_TIERS.keys())
        raise ValueError(f"Unknown rainfall tier '{tier}'. Choose one of: {valid}.")

    tier_pct = RAINFALL_TIERS[tier]["percentile"]
    col_map = {25: "p25", 50: "p50", 75: "p75"}
    target_col = col_map[int(tier_pct)]

    clean_state = state.strip()
    clean_season = season.strip()

    match = thresholds_df.loc[
        (thresholds_df["State"] == clean_state)
        & (thresholds_df["Season"] == clean_season)
    ]

    if not match.empty:
        row = match.iloc[0]
        p25, p50, p75 = float(row["p25"]), float(row["p50"]), float(row["p75"])
        used_fallback = bool(row["used_fallback"])
        source_note = str(row["source_note"])
    else:
        season_match = thresholds_df.loc[thresholds_df["Season"] == clean_season]
        base_df = season_match if not season_match.empty else thresholds_df
        p25 = float(round(base_df["p25"].median(), 2))
        p50 = float(round(base_df["p50"].median(), 2))
        p75 = float(round(base_df["p75"].median(), 2))
        used_fallback = True
        if not season_match.empty:
            source_note = (
                f"No exact training record for {clean_state} in {clean_season}, "
                f"so we used typical {clean_season} rainfall across India."
            )
        else:
            source_note = (
                f"No exact training record for {clean_state} in {clean_season}, "
                f"so we used overall India rainfall averages."
            )

    rainfall_mm = {"p25": p25, "p50": p50, "p75": p75}[target_col]
    tier_short = str(RAINFALL_TIERS[tier]["short_label"])
    friendly_season = SEASON_LABELS.get(clean_season, clean_season)

    description = (
        f"{tier_short} for {clean_state} during {friendly_season}: "
        f"{rainfall_mm:.0f} mm of rain per year. "
        f"(Dry: {p25:.0f} mm, Normal: {p50:.0f} mm, Wet: {p75:.0f} mm.) "
        f"{source_note}"
    )

    return {
        "rainfall_mm": round(rainfall_mm, 2),
        "p25": round(p25, 2),
        "p50": round(p50, 2),
        "p75": round(p75, 2),
        "used_fallback": used_fallback,
        "description": description,
    }


def get_year_fertilizer_intensity(df: pd.DataFrame, year: int | None = None) -> float:
    """Return the typical fertilizer use (kg per hectare) for a given year.

    In this dataset, fertilizer per hectare is nearly identical for every record
    in the same year. If the requested year is missing, we pick the nearest
    available year (or the latest year if `year` is None).
    """
    valid = df.dropna(subset=["fert_per_ha"])
    if valid.empty:
        raise ValueError("Cannot compute fertilizer intensity because no valid rows exist.")

    available_years = sorted(valid["Crop_Year"].astype(int).unique().tolist())
    if year is None:
        chosen_year = available_years[-1]
    elif int(year) in available_years:
        chosen_year = int(year)
    else:
        chosen_year = min(available_years, key=lambda y: (abs(y - int(year)), -y))

    value = valid.loc[valid["Crop_Year"] == chosen_year, "fert_per_ha"].median()
    return float(round(value, 2))


def _reliability_note(years_observed: int) -> str:
    """Turn a count of observed years into a simple beginner-friendly note."""
    if years_observed >= 10:
        return "Strong history (10+ years recorded — reliable average)."
    if years_observed >= 5:
        return "Moderate history (5-9 years recorded — fairly reliable)."
    if years_observed >= 3:
        return "Limited history (3-4 years recorded — treat as a rough guide)."
    return "Very little history (1-2 years recorded — low confidence)."


def get_candidate_crops(
    df: pd.DataFrame,
    state: str,
    season: str,
    include_coconut: bool = False,
) -> pd.DataFrame:
    """List crops historically grown in a State and Season with plain-English stats.

    Coconut is excluded by default because its yield is measured in nuts per hectare
    rather than tonnes per hectare.
    """
    subset = df.loc[
        (df["State"] == state.strip()) & (df["Season"] == season.strip())
    ].copy()

    if not include_coconut and "is_coconut" in subset.columns:
        subset = subset.loc[~subset["is_coconut"]]
    elif not include_coconut:
        subset = subset.loc[~subset["Crop"].isin(EXCLUDED_DEFAULT_CROPS)]

    if subset.empty:
        return pd.DataFrame(
            columns=[
                "Crop",
                "avg_yield",
                "median_rainfall_mm",
                "avg_area_ha",
                "years_observed",
                "reliability_note",
            ]
        )

    grouped = (
        subset.groupby("Crop", as_index=False)
        .agg(
            avg_yield=("Yield", "mean"),
            median_rainfall_mm=("Annual_Rainfall", "median"),
            avg_area_ha=("Area", "mean"),
            years_observed=("Crop_Year", "nunique"),
        )
        .sort_values(["years_observed", "avg_area_ha"], ascending=[False, False])
        .reset_index(drop=True)
    )

    grouped["avg_yield"] = grouped["avg_yield"].round(3)
    grouped["median_rainfall_mm"] = grouped["median_rainfall_mm"].round(1)
    grouped["avg_area_ha"] = grouped["avg_area_ha"].round(1)
    grouped["reliability_note"] = grouped["years_observed"].apply(_reliability_note)

    return grouped


def get_historical_baseline_plan(
    df: pd.DataFrame,
    state: str,
    season: str,
    total_land_ha: float,
    include_coconut: bool = False,
) -> pd.DataFrame:
    """Build a simple starting land plan based on how farmers historically split land.

    For example, if farmers in a state usually put 60% of their land in Rice and
    40% in Maize, a 10-hectare farm gets 6.0 ha Rice and 4.0 ha Maize.
    """
    if total_land_ha <= 0:
        raise ValueError("Total land must be greater than 0 hectares.")

    candidates = get_candidate_crops(
        df, state=state, season=season, include_coconut=include_coconut
    )
    if candidates.empty:
        return pd.DataFrame(
            columns=[
                "Crop",
                "avg_area_ha",
                "share_pct",
                "allocated_ha",
                "avg_yield",
                "estimated_output",
                "reliability_note",
            ]
        )

    plan = candidates[["Crop", "avg_area_ha", "avg_yield", "reliability_note"]].copy()
    total_hist_area = float(plan["avg_area_ha"].sum())
    if total_hist_area <= 0:
        plan["share_pct"] = 0.0
        plan["allocated_ha"] = 0.0
    else:
        plan["share_pct"] = (plan["avg_area_ha"] / total_hist_area * 100.0).round(2)
        plan["allocated_ha"] = (
            plan["avg_area_ha"] / total_hist_area * float(total_land_ha)
        ).round(3)

    plan["estimated_output"] = (plan["allocated_ha"] * plan["avg_yield"]).round(3)

    return plan[
        [
            "Crop",
            "avg_area_ha",
            "share_pct",
            "allocated_ha",
            "avg_yield",
            "estimated_output",
            "reliability_note",
        ]
    ].sort_values("allocated_ha", ascending=False).reset_index(drop=True)


def build_data_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Create a plain-English summary dictionary covering dataset size and quirks."""
    train_df, test_df = split_train_test(df, train_end_year=TRAIN_END_YEAR)

    # Check whether fertilizer per hectare is basically constant within each year.
    fert_spread = df.groupby("Crop_Year")["fert_per_ha"].agg(["min", "max", "median"])
    max_within_year_diff = float((fert_spread["max"] - fert_spread["min"]).max())
    is_constant_per_year = max_within_year_diff < 1e-4

    coconut_df = df.loc[df["is_coconut"]]
    non_coconut_df = df.loc[~df["is_coconut"]]

    top_crops_by_records = (
        non_coconut_df["Crop"].value_counts().head(10).to_dict()
    )
    top_states_by_records = df["State"].value_counts().head(10).to_dict()

    missing_values = {col: int(count) for col, count in df.isna().sum().items()}
    # Ignore helper columns if calc_yield/fert_per_ha have NaN from 0 area
    raw_cols = [
        "Crop",
        "Crop_Year",
        "Season",
        "State",
        "Area",
        "Production",
        "Annual_Rainfall",
        "Fertilizer",
        "Pesticide",
        "Yield",
    ]
    raw_missing_total = int(sum(missing_values.get(c, 0) for c in raw_cols))

    summary: dict[str, Any] = {
        "overview_note": (
            "Historical Indian crop records from 1997 to 2020 covering 30 states, "
            "6 seasons, and 55 crops. No rows were deleted during cleaning; unusual "
            "records are flagged so they can be handled clearly."
        ),
        "row_count": int(len(df)),
        "column_count": int(df.shape[1]),
        "year_min": int(df["Crop_Year"].min()),
        "year_max": int(df["Crop_Year"].max()),
        "train_split": {
            "years": f"{int(train_df['Crop_Year'].min())}-{int(train_df['Crop_Year'].max())}",
            "row_count": int(len(train_df)),
        },
        "test_split": {
            "years": f"{int(test_df['Crop_Year'].min())}-{int(test_df['Crop_Year'].max())}",
            "row_count": int(len(test_df)),
        },
        "unique_states_count": int(df["State"].nunique()),
        "unique_crops_count": int(df["Crop"].nunique()),
        "unique_seasons_count": int(df["Season"].nunique()),
        "states": sorted(df["State"].unique().tolist()),
        "seasons": sorted(df["Season"].unique().tolist()),
        "crops": sorted(df["Crop"].unique().tolist()),
        "missing_values_in_raw_columns": raw_missing_total,
        "data_quirks": {
            "zero_yield_count": int(df["is_zero_yield"].sum()),
            "zero_yield_note": (
                "Rows where recorded yield is 0 (for example, failed harvests or "
                "very small rounded production)."
            ),
            "yield_mismatch_count": int(df["is_yield_mismatch"].sum()),
            "yield_mismatch_note": (
                "Rows where the reported Yield differs from Production / Area by "
                "more than 1.0 unit — usually caused by state-level averaging across "
                "districts or unit differences like Coconut."
            ),
            "coconut_stats": {
                "row_count": int(len(coconut_df)),
                "median_yield": float(round(coconut_df["Yield"].median(), 2))
                if not coconut_df.empty
                else 0.0,
                "max_yield": float(round(coconut_df["Yield"].max(), 2))
                if not coconut_df.empty
                else 0.0,
                "note": (
                    "Coconut yield is counted in individual nuts per hectare, not "
                    "tonnes per hectare, so it is excluded by default when comparing crops."
                ),
            },
            "constant_fert_per_year_check": {
                "is_constant_per_year": is_constant_per_year,
                "max_within_year_diff_kg_per_ha": max_within_year_diff,
                "latest_year": int(fert_spread.index.max()),
                "latest_year_fert_kg_per_ha": float(
                    round(fert_spread["median"].iloc[-1], 2)
                ),
                "note": (
                    "Fertilizer per hectare is practically the same for every crop "
                    "and state inside a single year. That means it acts like a yearly "
                    "national average rather than a farm-by-farm fertilizer test."
                ),
            },
        },
        "top_crops_by_records_excluding_coconut": {
            str(k): int(v) for k, v in top_crops_by_records.items()
        },
        "top_states_by_records": {
            str(k): int(v) for k, v in top_states_by_records.items()
        },
    }
    return summary


def save_data_summary(
    df: pd.DataFrame,
    path: Path | str = DATA_SUMMARY_PATH,
) -> dict[str, Any]:
    """Build the plain-English data summary and write it to a JSON file."""
    summary = build_data_summary(df)
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    """Run the data cleaning pipeline, save the summary JSON, and print checks."""
    df = load_clean_data(RAW_DATA_PATH)
    summary = save_data_summary(df, DATA_SUMMARY_PATH)

    train_df, test_df = split_train_test(df)
    thresholds = compute_rainfall_thresholds(train_df)
    sample_rain = get_rainfall_info(
        thresholds, state="Assam", season="Kharif", tier="Normal Year (Average Rain)"
    )
    latest_fert = get_year_fertilizer_intensity(df, year=2020)

    print("Agri-Decisions data summary created successfully!")
    print(f"- Saved summary to: {DATA_SUMMARY_PATH}")
    print(f"- Total rows kept: {summary['row_count']:,} ({summary['year_min']}-{summary['year_max']})")
    print(
        f"- Train split: {len(train_df):,} rows ({summary['train_split']['years']}) | "
        f"Test split: {len(test_df):,} rows ({summary['test_split']['years']})"
    )
    print(
        f"- Unique: {summary['unique_states_count']} states, "
        f"{summary['unique_seasons_count']} seasons, "
        f"{summary['unique_crops_count']} crops"
    )
    quirks = summary["data_quirks"]
    print(f"- Zero-yield rows flagged: {quirks['zero_yield_count']}")
    print(f"- Yield-mismatch rows flagged (>1.0): {quirks['yield_mismatch_count']}")
    print(f"- Coconut rows flagged: {quirks['coconut_stats']['row_count']}")
    print(
        f"- Fertilizer per ha constant within year: "
        f"{quirks['constant_fert_per_year_check']['is_constant_per_year']} "
        f"(2020 value: {latest_fert} kg/ha)"
    )
    print(f"- Sample rainfall lookup: {sample_rain['description']}")


if __name__ == "__main__":
    main()
