"""Beginner-friendly tests for the linear-programming crop planner."""

from __future__ import annotations

import pandas as pd

from src.optimizer import compare_plans, optimize_crop_plan


def _sample_crops_df() -> pd.DataFrame:
    """Small sample crop table with a mix of regular crops plus Coconut."""
    return pd.DataFrame(
        {
            "Crop": ["Rice", "Maize", "Jute", "Sugarcane", "Coconut"],
            "predicted_yield": [2.8, 3.4, 2.2, 42.0, 9500.0],
        }
    )


def _sample_baseline_df() -> pd.DataFrame:
    """Small historical baseline split summing to 10 hectares."""
    return pd.DataFrame(
        {
            "Crop": ["Rice", "Maize", "Jute", "Sugarcane"],
            "allocated_ha": [5.0, 2.5, 1.5, 1.0],
            "avg_yield": [2.5, 3.0, 2.0, 38.0],
            "estimated_output": [12.5, 7.5, 3.0, 38.0],
        }
    )


def test_budget_constraints_and_non_negative_land() -> None:
    """Total land, fertilizer used, and every crop allocation must respect limits."""
    result = optimize_crop_plan(
        _sample_crops_df(),
        total_land_ha=10.0,
        fertilizer_budget_kg=1500.0,
        default_fert_per_ha=193.61,
        preset="Balanced Portfolio",
    )

    assert result.status == "Optimal"
    assert result.total_land_used_ha <= 10.0 + 1e-6
    assert result.total_fertilizer_used_kg <= 1500.0 + 1e-6
    assert (result.allocation_df["allocated_ha"] >= 0.0).all()


def test_balanced_portfolio_caps_single_crop_at_40_percent() -> None:
    """Balanced Portfolio should spread land and keep every crop at or below 40%."""
    result = optimize_crop_plan(
        _sample_crops_df(),
        total_land_ha=10.0,
        fertilizer_budget_kg=2500.0,
        default_fert_per_ha=193.61,
        preset="Balanced Portfolio",
        max_crop_share=0.40,
    )

    assert result.status == "Optimal"
    assert result.crops_selected_count >= 3
    assert result.allocation_df["land_share_pct"].max() <= 40.0 + 1e-2


def test_max_production_matches_or_beats_balanced_portfolio() -> None:
    """When unconstrained, Max Production should harvest at least as much as Balanced."""
    crops = _sample_crops_df()
    balanced = optimize_crop_plan(
        crops,
        total_land_ha=10.0,
        fertilizer_budget_kg=2500.0,
        default_fert_per_ha=193.61,
        preset="Balanced Portfolio",
    )
    max_prod = optimize_crop_plan(
        crops,
        total_land_ha=10.0,
        fertilizer_budget_kg=2500.0,
        default_fert_per_ha=193.61,
        preset="Max Production",
    )

    assert balanced.status == "Optimal"
    assert max_prod.status == "Optimal"
    assert max_prod.total_estimated_production >= balanced.total_estimated_production - 1e-6


def test_dry_year_safe_applies_cap_and_assumption_warning() -> None:
    """Dry-Year Safe in a Dry Year caps crops at 25% and explains its assumption."""
    result = optimize_crop_plan(
        _sample_crops_df(),
        total_land_ha=10.0,
        fertilizer_budget_kg=2500.0,
        default_fert_per_ha=193.61,
        preset="Dry-Year Safe",
        rainfall_tier="Dry Year (Less Rain)",
    )

    assert result.status == "Optimal"
    assert result.max_crop_share_used == 0.25
    assert result.allocation_df["land_share_pct"].max() <= 25.0 + 1e-2
    assert any(
        "project assumption" in w.lower() and "dry-year" in w.lower()
        for w in result.warnings
    )


def test_coconut_excluded_by_default_and_warned_when_included() -> None:
    """Coconut stays out by default; including it adds a plain-English mixed-unit warning."""
    default_res = optimize_crop_plan(
        _sample_crops_df(),
        total_land_ha=10.0,
        fertilizer_budget_kg=2500.0,
        default_fert_per_ha=193.61,
        include_coconut=False,
    )
    assert default_res.status == "Optimal"
    assert "Coconut" not in default_res.allocation_df["Crop"].tolist()

    coco_res = optimize_crop_plan(
        _sample_crops_df(),
        total_land_ha=10.0,
        fertilizer_budget_kg=2500.0,
        default_fert_per_ha=193.61,
        include_coconut=True,
    )
    assert coco_res.status == "Optimal"
    assert "Coconut" in coco_res.allocation_df["Crop"].tolist()
    assert any("nuts per hectare" in w.lower() for w in coco_res.warnings)


def test_per_crop_fertilizer_overrides_change_plan() -> None:
    """Giving a high-yield crop a much higher fertilizer rate should change the plan."""
    base_res = optimize_crop_plan(
        _sample_crops_df(),
        total_land_ha=10.0,
        fertilizer_budget_kg=1200.0,
        default_fert_per_ha=100.0,
        preset="Balanced Portfolio",
    )
    override_res = optimize_crop_plan(
        _sample_crops_df(),
        total_land_ha=10.0,
        fertilizer_budget_kg=1200.0,
        default_fert_per_ha=100.0,
        fert_overrides={"Sugarcane": 500.0, "Rice": 50.0},
        preset="Balanced Portfolio",
    )

    assert base_res.status == "Optimal"
    assert override_res.status == "Optimal"
    assert override_res.total_fertilizer_used_kg <= 1200.0 + 1e-6

    override_row = override_res.allocation_df.loc[
        override_res.allocation_df["Crop"] == "Sugarcane"
    ].iloc[0]
    assert bool(override_row["is_fert_override"]) is True
    assert float(override_row["fert_per_ha_used"]) == 500.0
    assert override_res.total_fertilizer_used_kg != base_res.total_fertilizer_used_kg


def test_edge_cases_do_not_crash() -> None:
    """Empty inputs, zero fertilizer, single crop cap, zero yields, and infeasible rules."""
    empty_res = optimize_crop_plan(
        pd.DataFrame(columns=["Crop", "predicted_yield"]),
        total_land_ha=10.0,
        fertilizer_budget_kg=1000.0,
        default_fert_per_ha=100.0,
    )
    assert empty_res.status == "Empty"

    zero_fert_res = optimize_crop_plan(
        _sample_crops_df(),
        total_land_ha=10.0,
        fertilizer_budget_kg=0.0,
        default_fert_per_ha=193.61,
    )
    assert zero_fert_res.status == "Optimal"
    assert zero_fert_res.total_land_used_ha == 0.0

    single_crop_res = optimize_crop_plan(
        pd.DataFrame({"Crop": ["Rice"], "predicted_yield": [3.0]}),
        total_land_ha=10.0,
        fertilizer_budget_kg=2000.0,
        default_fert_per_ha=100.0,
        max_crop_share=0.40,
    )
    assert single_crop_res.status == "Optimal"
    assert abs(single_crop_res.total_land_used_ha - 4.0) < 1e-3

    zero_yield_res = optimize_crop_plan(
        pd.DataFrame({"Crop": ["Rice", "Maize"], "predicted_yield": [0.0, 0.0]}),
        total_land_ha=10.0,
        fertilizer_budget_kg=2000.0,
        default_fert_per_ha=100.0,
    )
    assert zero_yield_res.status == "Optimal"
    assert zero_yield_res.total_estimated_production == 0.0

    infeasible_res = optimize_crop_plan(
        _sample_crops_df(),
        total_land_ha=10.0,
        fertilizer_budget_kg=2000.0,
        default_fert_per_ha=100.0,
        min_crop_share=0.35,  # 4 non-Coconut crops * 35% = 140% > 100%
    )
    assert infeasible_res.status == "Infeasible"
    assert len(infeasible_res.suggestions) >= 1


def test_compare_plans_returns_takeaway_and_metrics() -> None:
    """compare_plans() should return valid side-by-side numbers and a plain-English takeaway."""
    result = optimize_crop_plan(
        _sample_crops_df(),
        total_land_ha=10.0,
        fertilizer_budget_kg=2500.0,
        default_fert_per_ha=193.61,
        preset="Balanced Portfolio",
    )
    comparison = compare_plans(
        result,
        baseline_df=_sample_baseline_df(),
        default_fert_per_ha=193.61,
    )

    assert comparison["has_baseline"] is True
    assert isinstance(comparison["takeaway"], str) and len(comparison["takeaway"]) > 10
    assert "optimized" in comparison and "baseline" in comparison and "diff" in comparison
    assert "estimated_production" in comparison["optimized"]
    assert "estimated_production" in comparison["baseline"]
    assert "estimated_production" in comparison["diff"]
