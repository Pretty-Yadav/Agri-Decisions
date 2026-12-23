"""Shared settings, labels, and plain-English explanations for Agri-Decisions.

Everything in this file is kept in one place so the data code, AI model code,
planner, and web app all agree on file paths, feature names, and friendly wording.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# File locations (relative to the project root)
# ---------------------------------------------------------------------------
RAW_DATA_PATH = Path("data/Crop_Data/crop_yield.csv")
DATA_SUMMARY_PATH = Path("artifacts/data_summary.json")
MODEL_PATH = Path("models/yield_model.joblib")
METRICS_PATH = Path("models/metrics.json")

# ---------------------------------------------------------------------------
# Time-aware train/test split
# ---------------------------------------------------------------------------
# We train the AI model on older years (1997-2016) and test it on newer years
# (2017-2020) so we measure how well it predicts the future, not just the past.
TRAIN_END_YEAR = 2016

# ---------------------------------------------------------------------------
# Crop defaults
# ---------------------------------------------------------------------------
# Coconut yield is recorded in individual nuts per hectare instead of tonnes
# per hectare. Mixing nuts with tonnes would make comparisons unfair, so Coconut
# is turned off by default unless a user explicitly chooses to include it.
EXCLUDED_DEFAULT_CROPS: tuple[str, ...] = ("Coconut",)

# ---------------------------------------------------------------------------
# AI model columns (NO Production or Area to prevent target leakage!)
# ---------------------------------------------------------------------------
# Production and Area are left out on purpose because Yield is calculated as
# Production divided by Area — giving the model those numbers would be cheating.
FEATURE_COLUMNS: list[str] = [
    "Crop",
    "Crop_Year",
    "Season",
    "State",
    "Annual_Rainfall",
    "fert_per_ha",
]
CATEGORICAL_FEATURES: list[str] = ["Crop", "Season", "State"]
NUMERIC_FEATURES: list[str] = ["Crop_Year", "Annual_Rainfall", "fert_per_ha"]
TARGET_COLUMN = "Yield"

# ---------------------------------------------------------------------------
# Friendly season names
# ---------------------------------------------------------------------------
SEASON_LABELS: dict[str, str] = {
    "Autumn": "Autumn (Post-Monsoon / Late Harvest)",
    "Kharif": "Kharif (Monsoon / Rainy Season)",
    "Rabi": "Rabi (Winter / Cool Season)",
    "Summer": "Summer (Hot / Dry Season)",
    "Whole Year": "Whole Year (Grows Across All Seasons)",
    "Winter": "Winter (Cold Season)",
}

# ---------------------------------------------------------------------------
# Simple 3-tier rainfall scenarios
# ---------------------------------------------------------------------------
# Exact millimeter numbers come from each state and season's historical training
# records: Dry = 25th percentile, Normal = 50th percentile (median), Wet = 75th.
RAINFALL_TIERS: dict[str, dict[str, str | int]] = {
    "Dry Year (Less Rain)": {
        "percentile": 25,
        "short_label": "Dry Year",
        "description": "A drier-than-usual year (lower 25% of past rainfall for this area and season).",
    },
    "Normal Year (Average Rain)": {
        "percentile": 50,
        "short_label": "Normal Year",
        "description": "A typical year (the middle value of past rainfall for this area and season).",
    },
    "Wet Year (More Rain)": {
        "percentile": 75,
        "short_label": "Wet Year",
        "description": "A wetter-than-usual year (upper 75% of past rainfall for this area and season).",
    },
}

DEFAULT_RAINFALL_TIER = "Normal Year (Average Rain)"

# ---------------------------------------------------------------------------
# Data-trust badges shown next to numbers in the app
# ---------------------------------------------------------------------------
PROVENANCE_BADGES: dict[str, str] = {
    "From Data": "Calculated directly from the historical Indian crop records (1997-2020).",
    "AI Estimate": "Predicted by the machine learning model using past crop, weather, and fertilizer patterns.",
    "Your Input": "A number or choice that you entered yourself in the app.",
    "Project Assumption": "A transparent default assumption used when the dataset does not include real-world prices or limits.",
}

# ---------------------------------------------------------------------------
# Plain-English beginner glossary
# ---------------------------------------------------------------------------
GLOSSARY: dict[str, str] = {
    "Hectare": "A unit of farmland area equal to 10,000 square meters (about 2.5 acres, or roughly one and a half football fields).",
    "Tonne": "A metric ton equal to 1,000 kilograms (about 2,205 pounds).",
    "Yield": "How much crop you harvest from one hectare of land, usually measured in tonnes per hectare (except Coconut, which is counted in nuts).",
    "Fertilizer": "Nutrients added to soil to help crops grow; in this dataset it is measured as kilograms used per hectare.",
    "Annual Rainfall": "The total amount of rain a state received in a year, measured in millimeters.",
    "Kharif": "The main rainy (monsoon) planting season in India, usually starting around June and harvested around October.",
    "Rabi": "The cool winter planting season in India, usually sown around October to December and harvested in spring.",
    "Whole Year": "Crops that take most or all of the year to grow and are not tied to one short season.",
    "Dry Year": "A rainfall scenario representing a drier-than-usual year based on past records (25th percentile).",
    "Normal Year": "A rainfall scenario representing a typical, middle-of-the-road year based on past records (50th percentile).",
    "Wet Year": "A rainfall scenario representing a rainier-than-usual year based on past records (75th percentile).",
    "Historical Baseline Plan": "A simple starting plan that divides your land in the same proportions farmers actually used in past records.",
    "Target Leakage": "Accidentally giving an AI model clues that would not be available in real life before harvest, like final production totals.",
}
