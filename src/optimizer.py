"""Simple linear-programming crop planner for Agri-Decisions.

This module decides how many hectares of each crop to plant so you get the
most out of your land and fertilizer budget without putting everything in one
crop (unless you choose to).

All labels, messages, warnings, and fix suggestions are written in plain,
everyday English for beginners.

Note on solvers:
This module always builds the planning problem with PuLP. If a PuLP solver
backend (such as CBC on PuLP 2/3 or HiGHS via ``highspy``) is installed, it
solves directly with PuLP. If no external PuLP solver binary is available in
the current environment (for example, default PuLP 4.x without ``highspy``),
it solves the exact same linear program with SciPy's HiGHS solver so the app
always works smoothly out of the box.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import pulp
from scipy.optimize import linprog

from src.config import EXCLUDED_DEFAULT_CROPS

# ---------------------------------------------------------------------------
# Preset planning goals (plain English labels and transparent defaults)
# ---------------------------------------------------------------------------
OPTIMIZER_PRESETS: dict[str, dict[str, Any]] = {
    "Balanced Portfolio": {
        "short_label": "Balanced Portfolio",
        "description": (
            "Spreads your land across multiple crops so you do not depend too "
            "heavily on just one harvest. Limits any single crop to a set "
            "share of your land (40% by default)."
        ),
        "default_max_crop_share": 0.40,
        "dry_year_max_crop_share": 0.35,
    },
    "Max Production": {
        "short_label": "Max Production",
        "description": (
            "Aims for the highest total estimated harvest from your land and "
            "fertilizer budget. By default, a single crop may use up to 100% "
            "of your land unless you lower the limit."
        ),
        "default_max_crop_share": 1.00,
        "dry_year_max_crop_share": 1.00,
    },
    "Dry-Year Safe": {
        "short_label": "Dry-Year Safe",
        "description": (
            "Conservative mode meant to reduce risk in drier years by capping "
            "how much land any single crop can take (30% by default, or 25% "
            "when rainfall is set to a Dry Year). "
            "Project Assumption: the dataset does not list crop-specific water "
            "needs, so this spreads risk instead of modeling exact irrigation."
        ),
        "default_max_crop_share": 0.30,
        "dry_year_max_crop_share": 0.25,
    },
}

DEFAULT_PRESET = "Balanced Portfolio"
DEFAULT_RAINFALL_TIER = "Normal Year (Average Rain)"

ALLOCATION_COLUMNS: list[str] = [
    "Crop",
    "allocated_ha",
    "land_share_pct",
    "predicted_yield",
    "estimated_production",
    "fert_per_ha_used",
    "fertilizer_used_kg",
    "is_fert_override",
    "is_coconut",
]


def _empty_allocation_df() -> pd.DataFrame:
    """Return an empty allocation table with the standard column layout."""
    return pd.DataFrame(columns=ALLOCATION_COLUMNS)


def _is_dry_year(rainfall_tier: str) -> bool:
    """Return True if the selected rainfall tier represents a dry year."""
    return "dry" in str(rainfall_tier).lower()


@dataclass
class OptimizationResult:
    """Result returned by :func:`optimize_crop_plan`.

    Provides both beginner-friendly summary text (``message``, ``warnings``,
    ``suggestions``) and structured numbers (``allocation_df``, totals, and
    percentages) for charts and tables.
    """

    status: str  # "Optimal", "Infeasible", "Empty", or "Invalid"
    message: str
    allocation_df: pd.DataFrame = field(default_factory=_empty_allocation_df)
    total_land_used_ha: float = 0.0
    total_land_budget_ha: float = 0.0
    land_used_pct: float = 0.0
    total_fertilizer_used_kg: float = 0.0
    total_fertilizer_budget_kg: float = 0.0
    fertilizer_used_pct: float = 0.0
    total_estimated_production: float = 0.0
    crops_selected_count: int = 0
    warnings: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    preset: str = DEFAULT_PRESET
    max_crop_share_used: float = 0.40
    min_crop_share_used: float = 0.0
    rainfall_tier: str = DEFAULT_RAINFALL_TIER
    solver_used: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Convert this result to a plain dictionary (with records for the table)."""
        return {
            "status": self.status,
            "message": self.message,
            "allocation_df": self.allocation_df,
            "allocation_records": self.allocation_df.to_dict(orient="records"),
            "total_land_used_ha": self.total_land_used_ha,
            "total_land_budget_ha": self.total_land_budget_ha,
            "land_used_pct": self.land_used_pct,
            "total_fertilizer_used_kg": self.total_fertilizer_used_kg,
            "total_fertilizer_budget_kg": self.total_fertilizer_budget_kg,
            "fertilizer_used_pct": self.fertilizer_used_pct,
            "total_estimated_production": self.total_estimated_production,
            "crops_selected_count": self.crops_selected_count,
            "warnings": list(self.warnings),
            "suggestions": list(self.suggestions),
            "preset": self.preset,
            "max_crop_share_used": self.max_crop_share_used,
            "min_crop_share_used": self.min_crop_share_used,
            "rainfall_tier": self.rainfall_tier,
            "solver_used": self.solver_used,
        }


def _select_pulp_solver() -> tuple[Any | None, str]:
    """Find the best available PuLP solver in the current environment."""
    # PuLP 2.x / 3.x exposes PULP_CBC_CMD with bundled CBC binary.
    cbc_cls = getattr(pulp, "PULP_CBC_CMD", None)
    if cbc_cls is not None:
        try:
            solver = cbc_cls(msg=False)
            if solver.available():
                return solver, "PuLP (CBC)"
        except Exception:
            pass

    # Prefer HiGHS when installed (e.g. via highspy or system binary).
    for solver_name in ("HiGHS", "HiGHS_CMD", "COIN_CMD", "GLPK_CMD"):
        solver_cls = getattr(pulp, solver_name, None)
        if solver_cls is None:
            continue
        try:
            solver = solver_cls(msg=False)
            if solver.available():
                return solver, f"PuLP ({solver_name})"
        except Exception:
            continue

    # Final check across any other installed PuLP backends.
    try:
        available = pulp.listSolvers(onlyAvailable=True)
    except Exception:
        available = []
    if available:
        name = available[0]
        try:
            solver = pulp.getSolver(name, msg=False)
            return solver, f"PuLP ({name})"
        except Exception:
            pass

    return None, "SciPy (HiGHS)"


def _solve_crop_lp(
    crops: list[str],
    yields: np.ndarray,
    fert_rates: np.ndarray,
    total_land_ha: float,
    fertilizer_budget_kg: float,
    min_ha: float,
    max_ha: float,
) -> tuple[str, np.ndarray | None, str]:
    """Build the LP in PuLP and solve it with PuLP (or SciPy HiGHS fallback).

    Decision variable for each crop i:
        x_i = hectares planted with crop i

    Objective:
        Maximize sum(predicted_yield_i * x_i)

    Constraints:
        1. Total land:       sum(x_i) <= total_land_ha
        2. Total fertilizer: sum(fert_rate_i * x_i) <= fertilizer_budget_kg
        3. Per-crop limits:  min_ha <= x_i <= max_ha
    """
    # Always build the PuLP model definition explicitly.
    prob = pulp.LpProblem("Agri_Decisions_Crop_Plan", pulp.LpMaximize)
    # Support both PuLP 4.x (prob.add_variable) and PuLP 2.x/3.x (pulp.LpVariable).
    if hasattr(prob, "add_variable"):
        x_vars = [
            prob.add_variable(f"crop_{i}", lowBound=min_ha, upBound=max_ha, cat="Continuous")
            for i in range(len(crops))
        ]
    else:
        x_vars = [
            pulp.LpVariable(f"crop_{i}", lowBound=min_ha, upBound=max_ha, cat="Continuous")
            for i in range(len(crops))
        ]
    prob += pulp.lpSum(float(yields[i]) * x_vars[i] for i in range(len(crops))), "Total_Estimated_Production"
    prob += pulp.lpSum(x_vars) <= float(total_land_ha), "Total_Land_Limit"
    prob += (
        pulp.lpSum(float(fert_rates[i]) * x_vars[i] for i in range(len(crops)))
        <= float(fertilizer_budget_kg)
    ), "Total_Fertilizer_Limit"

    solver, solver_label = _select_pulp_solver()
    if solver is not None:
        raw_status = prob.solve(solver)
        status_text = pulp.LpStatus.get(raw_status, "Unknown")
        if status_text == "Optimal":
            solution = np.array(
                [max(0.0, float(pulp.value(v) or 0.0)) for v in x_vars],
                dtype=float,
            )
            return "Optimal", solution, solver_label
        if status_text == "Infeasible":
            return "Infeasible", None, solver_label
        return "Invalid", None, solver_label

    # Exact same LP solved via SciPy HiGHS when no external PuLP binary is present.
    # SciPy minimizes c^T x, so we negate yields to maximize production.
    c = -yields.astype(float)
    a_ub = np.vstack(
        [
            np.ones(len(crops), dtype=float),
            fert_rates.astype(float),
        ]
    )
    b_ub = np.array([float(total_land_ha), float(fertilizer_budget_kg)], dtype=float)
    bounds = [(float(min_ha), float(max_ha)) for _ in crops]

    res = linprog(c, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if res.status == 0 and res.x is not None:
        solution = np.maximum(0.0, res.x.astype(float))
        return "Optimal", solution, solver_label
    if res.status == 2:
        return "Infeasible", None, solver_label
    return "Invalid", None, solver_label


def _prepare_candidates(
    crop_yields_df: pd.DataFrame,
    include_coconut: bool,
    selected_crops: list[str] | None,
    default_fert_per_ha: float,
    fert_overrides: dict[str, float] | None,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Filter candidate crops, attach fertilizer rates, and collect clear warnings."""
    warnings: list[str] = []
    suggestions: list[str] = []

    df = crop_yields_df.copy()
    df["Crop"] = df["Crop"].astype(str).str.strip()
    df["predicted_yield"] = pd.to_numeric(df["predicted_yield"], errors="coerce").fillna(0.0)
    df = df.drop_duplicates(subset=["Crop"], keep="first").reset_index(drop=True)

    # Track negative yields safely by clipping to 0.
    neg_yield_mask = df["predicted_yield"] < 0
    if neg_yield_mask.any():
        neg_names = ", ".join(df.loc[neg_yield_mask, "Crop"].tolist())
        df.loc[neg_yield_mask, "predicted_yield"] = 0.0
        warnings.append(
            f"Negative predicted yield values were set to 0 for: {neg_names}."
        )

    # Coconut filter (excluded by default because it uses nuts/ha instead of tonnes/ha).
    has_coconut_before = bool(df["Crop"].isin(EXCLUDED_DEFAULT_CROPS).any())
    if not include_coconut and has_coconut_before:
        df = df.loc[~df["Crop"].isin(EXCLUDED_DEFAULT_CROPS)].reset_index(drop=True)
        warnings.append(
            "Coconut was left out by default because its yield is counted in "
            "individual nuts per hectare, not tonnes per hectare."
        )
    elif include_coconut and has_coconut_before:
        non_coconut_present = bool((~df["Crop"].isin(EXCLUDED_DEFAULT_CROPS)).any())
        if non_coconut_present:
            warnings.append(
                "Coconut is included in this plan. Note: Coconut is measured in "
                "nuts per hectare while other crops are measured in tonnes per "
                "hectare, so combined harvest totals mix two different units."
            )
        else:
            warnings.append(
                "Coconut is measured in individual nuts per hectare, not tonnes per hectare."
            )

    # Optional user subset filter.
    if selected_crops is not None:
        wanted = {str(c).strip() for c in selected_crops}
        missing = sorted(wanted - set(df["Crop"].tolist()))
        df = df.loc[df["Crop"].isin(wanted)].reset_index(drop=True)
        if missing:
            warnings.append(
                "Some requested crops were not available after filtering: "
                + ", ".join(missing)
                + "."
            )

    if df.empty:
        return df, warnings, suggestions

    # Normalize fertilizer overrides dictionary.
    clean_overrides: dict[str, float] = {}
    if fert_overrides:
        for k, v in fert_overrides.items():
            clean_name = str(k).strip()
            rate = float(v)
            if rate < 0:
                warnings.append(
                    f"Fertilizer override for {clean_name} was below 0 and was raised to 0 kg/ha."
                )
                rate = 0.0
            clean_overrides[clean_name] = rate

    df["is_coconut"] = df["Crop"].isin(EXCLUDED_DEFAULT_CROPS)
    df["is_fert_override"] = df["Crop"].isin(clean_overrides.keys())
    df["fert_per_ha_used"] = df["Crop"].map(
        lambda c: clean_overrides.get(c, float(default_fert_per_ha))
    )

    if not clean_overrides:
        warnings.append(
            "In this historical dataset, fertilizer per hectare is nearly the same "
            "for every crop within a given year. You can enter custom per-crop "
            "fertilizer rates to test more realistic trade-offs."
        )
    else:
        overridden_names = sorted(
            c for c in df["Crop"].tolist() if c in clean_overrides
        )
        if overridden_names:
            warnings.append(
                "Custom fertilizer rates were used for: "
                + ", ".join(overridden_names)
                + ". All other crops used your default rate."
            )

    return df, warnings, suggestions


def optimize_crop_plan(
    crop_yields_df: pd.DataFrame,
    total_land_ha: float,
    fertilizer_budget_kg: float,
    default_fert_per_ha: float,
    fert_overrides: dict[str, float] | None = None,
    preset: str = DEFAULT_PRESET,
    max_crop_share: float | None = None,
    min_crop_share: float = 0.0,
    include_coconut: bool = False,
    rainfall_tier: str = DEFAULT_RAINFALL_TIER,
    selected_crops: list[str] | None = None,
) -> OptimizationResult:
    """Find the best crop mix for your available land and fertilizer budget.

    Parameters
    ----------
    crop_yields_df:
        Table containing at least ``Crop`` and ``predicted_yield``. Optional
        columns such as ``historical_avg_yield`` or ``reliability_note`` are
        allowed and safely ignored by the solver.
    total_land_ha:
        Total farmland available in hectares (must be greater than 0).
    fertilizer_budget_kg:
        Total fertilizer available in kilograms (0 or higher).
    default_fert_per_ha:
        Default kilograms of fertilizer needed per hectare (0 or higher).
    fert_overrides:
        Optional dictionary mapping a crop name to a custom kg/ha fertilizer
        rate so you can compare high-input vs. low-input crops.
    preset:
        One of ``"Balanced Portfolio"``, ``"Max Production"``, or
        ``"Dry-Year Safe"``.
    max_crop_share:
        Maximum share of total land any single crop may use (between 0.05 and
        1.0). If ``None``, the preset's built-in default is used.
    min_crop_share:
        Optional minimum share of total land given to every included crop
        (between 0.0 and 1.0). Set to 0.0 to let the planner skip weaker crops.
    include_coconut:
        Whether to allow Coconut in the plan. Defaults to ``False`` because
        Coconut is measured in nuts/ha rather than tonnes/ha.
    rainfall_tier:
        Simple rainfall scenario label (e.g. ``"Dry Year (Less Rain)"``,
        ``"Normal Year (Average Rain)"``, ``"Wet Year (More Rain)"``).
    selected_crops:
        Optional list of crop names to restrict the planner to.

    Returns
    -------
    OptimizationResult
        Structured planning result with plain-English message, warnings,
        suggestions, totals, and the per-crop allocation table.
    """
    # Validate preset label.
    if preset not in OPTIMIZER_PRESETS:
        valid_presets = ", ".join(OPTIMIZER_PRESETS.keys())
        return OptimizationResult(
            status="Invalid",
            message=f"Unknown planning style '{preset}'. Please choose one of: {valid_presets}.",
            suggestions=[f"Pick one of the supported presets: {valid_presets}."],
            preset=preset,
            rainfall_tier=rainfall_tier,
        )

    preset_cfg = OPTIMIZER_PRESETS[preset]
    dry_year = _is_dry_year(rainfall_tier)

    # Resolve max_crop_share from user input or preset default.
    if max_crop_share is None:
        effective_max_share = float(
            preset_cfg["dry_year_max_crop_share"]
            if dry_year
            else preset_cfg["default_max_crop_share"]
        )
    else:
        effective_max_share = float(max_crop_share)

    effective_min_share = float(min_crop_share)

    # Validate numeric inputs cleanly (never crash!).
    if total_land_ha <= 0:
        return OptimizationResult(
            status="Invalid",
            message="Total land must be greater than 0 hectares before a plan can be built.",
            total_land_budget_ha=float(total_land_ha),
            total_fertilizer_budget_kg=float(fertilizer_budget_kg),
            suggestions=["Enter a positive land size (for example, 10 hectares)."],
            preset=preset,
            max_crop_share_used=effective_max_share,
            min_crop_share_used=effective_min_share,
            rainfall_tier=rainfall_tier,
        )

    if fertilizer_budget_kg < 0:
        return OptimizationResult(
            status="Invalid",
            message="Fertilizer budget cannot be negative.",
            total_land_budget_ha=float(total_land_ha),
            total_fertilizer_budget_kg=float(fertilizer_budget_kg),
            suggestions=["Set the fertilizer budget to 0 kg or higher."],
            preset=preset,
            max_crop_share_used=effective_max_share,
            min_crop_share_used=effective_min_share,
            rainfall_tier=rainfall_tier,
        )

    if default_fert_per_ha < 0:
        return OptimizationResult(
            status="Invalid",
            message="Default fertilizer per hectare cannot be negative.",
            total_land_budget_ha=float(total_land_ha),
            total_fertilizer_budget_kg=float(fertilizer_budget_kg),
            suggestions=["Set the default fertilizer rate to 0 kg/ha or higher."],
            preset=preset,
            max_crop_share_used=effective_max_share,
            min_crop_share_used=effective_min_share,
            rainfall_tier=rainfall_tier,
        )

    if not (0.05 <= effective_max_share <= 1.0):
        return OptimizationResult(
            status="Invalid",
            message="Maximum land share per crop must be between 5% and 100%.",
            total_land_budget_ha=float(total_land_ha),
            total_fertilizer_budget_kg=float(fertilizer_budget_kg),
            suggestions=["Choose a max share per crop between 0.05 (5%) and 1.00 (100%)."],
            preset=preset,
            max_crop_share_used=effective_max_share,
            min_crop_share_used=effective_min_share,
            rainfall_tier=rainfall_tier,
        )

    if not (0.0 <= effective_min_share <= 1.0):
        return OptimizationResult(
            status="Invalid",
            message="Minimum land share per crop must be between 0% and 100%.",
            total_land_budget_ha=float(total_land_ha),
            total_fertilizer_budget_kg=float(fertilizer_budget_kg),
            suggestions=["Choose a min share per crop between 0.00 (0%) and 1.00 (100%)."],
            preset=preset,
            max_crop_share_used=effective_max_share,
            min_crop_share_used=effective_min_share,
            rainfall_tier=rainfall_tier,
        )

    # Validate input table structure.
    if crop_yields_df is None or crop_yields_df.empty:
        return OptimizationResult(
            status="Empty",
            message="There are no crop yield rows to plan with.",
            total_land_budget_ha=float(total_land_ha),
            total_fertilizer_budget_kg=float(fertilizer_budget_kg),
            suggestions=["Select a different state, season, or add candidate crops."],
            preset=preset,
            max_crop_share_used=effective_max_share,
            min_crop_share_used=effective_min_share,
            rainfall_tier=rainfall_tier,
        )

    required_cols = {"Crop", "predicted_yield"}
    missing_cols = required_cols - set(crop_yields_df.columns)
    if missing_cols:
        return OptimizationResult(
            status="Invalid",
            message=(
                "The crop table is missing required column(s): "
                + ", ".join(sorted(missing_cols))
                + "."
            ),
            total_land_budget_ha=float(total_land_ha),
            total_fertilizer_budget_kg=float(fertilizer_budget_kg),
            suggestions=["Provide a DataFrame with at least 'Crop' and 'predicted_yield' columns."],
            preset=preset,
            max_crop_share_used=effective_max_share,
            min_crop_share_used=effective_min_share,
            rainfall_tier=rainfall_tier,
        )

    # Filter crops and attach warnings & fertilizer rates.
    candidates, warnings, suggestions = _prepare_candidates(
        crop_yields_df=crop_yields_df,
        include_coconut=include_coconut,
        selected_crops=selected_crops,
        default_fert_per_ha=default_fert_per_ha,
        fert_overrides=fert_overrides,
    )

    if candidates.empty:
        return OptimizationResult(
            status="Empty",
            message="No eligible crops remain after your filters (for example, Coconut is hidden by default).",
            total_land_budget_ha=float(total_land_ha),
            total_fertilizer_budget_kg=float(fertilizer_budget_kg),
            warnings=warnings,
            suggestions=[
                "Select more crops in the crop filter.",
                "If this area only lists Coconut, turn on 'Include Coconut' to view it (note: measured in nuts/ha).",
            ],
            preset=preset,
            max_crop_share_used=effective_max_share,
            min_crop_share_used=effective_min_share,
            rainfall_tier=rainfall_tier,
        )

    # Transparent Dry-Year Safe / Dry Year rainfall note (Project Assumption).
    if preset == "Dry-Year Safe":
        if dry_year:
            warnings.append(
                f"Project Assumption (Dry-Year Safe mode): Because rainfall is set to "
                f"'{rainfall_tier}', each crop is capped at {effective_max_share * 100:.0f}% "
                "of your land to spread weather risk. The dataset does not list "
                "crop-specific water needs or irrigation math."
            )
        else:
            warnings.append(
                f"Project Assumption (Dry-Year Safe mode): Each crop is capped at "
                f"{effective_max_share * 100:.0f}% of your land as a cautious default. "
                "The dataset does not list crop-specific water needs or irrigation math."
            )
    elif dry_year:
        warnings.append(
            f"Dry-year notice: Rainfall is set to '{rainfall_tier}'. "
            "Yields reflect past dry-year patterns, but the dataset does not include "
            "crop-specific water needs or exact irrigation schedules."
        )

    num_crops = len(candidates)
    crops = candidates["Crop"].tolist()
    yields = candidates["predicted_yield"].to_numpy(dtype=float)
    fert_rates = candidates["fert_per_ha_used"].to_numpy(dtype=float)
    min_ha = effective_min_share * float(total_land_ha)
    max_ha = effective_max_share * float(total_land_ha)

    # Pre-check common infeasible cases so beginners get exact, helpful advice.
    if effective_min_share > effective_max_share + 1e-9:
        max_possible_min = effective_max_share * 100.0
        return OptimizationResult(
            status="Infeasible",
            message=(
                f"No valid plan exists because the minimum share per crop "
                f"({effective_min_share * 100:.0f}%) is higher than the maximum "
                f"share per crop ({effective_max_share * 100:.0f}%)."
            ),
            total_land_budget_ha=float(total_land_ha),
            total_fertilizer_budget_kg=float(fertilizer_budget_kg),
            warnings=warnings,
            suggestions=[
                f"Lower the minimum share per crop to {max_possible_min:.0f}% or less.",
                f"Or raise the maximum share per crop to at least {effective_min_share * 100:.0f}%.",
            ],
            preset=preset,
            max_crop_share_used=effective_max_share,
            min_crop_share_used=effective_min_share,
            rainfall_tier=rainfall_tier,
        )

    if effective_min_share * num_crops > 1.0 + 1e-9:
        max_allowed_min_pct = (1.0 / num_crops) * 100.0
        max_crops_allowed = int(1.0 / effective_min_share) if effective_min_share > 0 else num_crops
        return OptimizationResult(
            status="Infeasible",
            message=(
                f"No valid plan exists because giving {num_crops} crops at least "
                f"{effective_min_share * 100:.1f}% each adds up to "
                f"{effective_min_share * num_crops * 100:.1f}% of your land (more than 100%)."
            ),
            total_land_budget_ha=float(total_land_ha),
            total_fertilizer_budget_kg=float(fertilizer_budget_kg),
            warnings=warnings,
            suggestions=[
                f"Lower the minimum share per crop to {max_allowed_min_pct:.1f}% or less (or set it to 0%).",
                f"Or keep only {max_crops_allowed} crop(s) in your selected crop list.",
            ],
            preset=preset,
            max_crop_share_used=effective_max_share,
            min_crop_share_used=effective_min_share,
            rainfall_tier=rainfall_tier,
        )

    min_fert_needed = float(np.sum(fert_rates * min_ha))
    if min_fert_needed > float(fertilizer_budget_kg) + 1e-6:
        return OptimizationResult(
            status="Infeasible",
            message=(
                f"Your fertilizer budget ({fertilizer_budget_kg:,.1f} kg) is not enough "
                f"to cover the minimum required planting of {min_fert_needed:,.1f} kg."
            ),
            total_land_budget_ha=float(total_land_ha),
            total_fertilizer_budget_kg=float(fertilizer_budget_kg),
            warnings=warnings,
            suggestions=[
                f"Increase your fertilizer budget to at least {min_fert_needed:,.0f} kg.",
                "Or lower the minimum share per crop so the planner can skip crops when fertilizer is tight.",
            ],
            preset=preset,
            max_crop_share_used=effective_max_share,
            min_crop_share_used=effective_min_share,
            rainfall_tier=rainfall_tier,
        )

    # All-zero yields warning (still valid, produces 0 harvest).
    if float(np.max(yields)) <= 0.0:
        warnings.append(
            "Every candidate crop has a predicted yield of 0. The estimated harvest "
            "will be 0 — double-check the selected state, season, or rainfall scenario."
        )

    # Solve the linear program.
    lp_status, solution, solver_used = _solve_crop_lp(
        crops=crops,
        yields=yields,
        fert_rates=fert_rates,
        total_land_ha=float(total_land_ha),
        fertilizer_budget_kg=float(fertilizer_budget_kg),
        min_ha=min_ha,
        max_ha=max_ha,
    )

    if lp_status != "Optimal" or solution is None:
        return OptimizationResult(
            status="Infeasible" if lp_status == "Infeasible" else "Invalid",
            message=(
                "No valid crop plan could be found with the current land, "
                "fertilizer, and crop-share limits."
            ),
            total_land_budget_ha=float(total_land_ha),
            total_fertilizer_budget_kg=float(fertilizer_budget_kg),
            warnings=warnings,
            suggestions=[
                "Increase your fertilizer budget.",
                "Lower the minimum share per crop or raise the maximum share per crop.",
            ],
            preset=preset,
            max_crop_share_used=effective_max_share,
            min_crop_share_used=effective_min_share,
            rainfall_tier=rainfall_tier,
            solver_used=solver_used,
        )

    # Build clean allocation DataFrame.
    alloc_df = pd.DataFrame(
        {
            "Crop": candidates["Crop"].tolist(),
            "allocated_ha": np.round(solution, 4),
            "predicted_yield": np.round(yields, 4),
            "fert_per_ha_used": np.round(fert_rates, 2),
            "is_fert_override": candidates["is_fert_override"].astype(bool).tolist(),
            "is_coconut": candidates["is_coconut"].astype(bool).tolist(),
        }
    )

    # Clean tiny floating-point dust (< 0.0001 ha).
    alloc_df.loc[alloc_df["allocated_ha"] < 1e-4, "allocated_ha"] = 0.0
    alloc_df["land_share_pct"] = (
        alloc_df["allocated_ha"] / float(total_land_ha) * 100.0
    ).round(2)
    alloc_df["estimated_production"] = (
        alloc_df["allocated_ha"] * alloc_df["predicted_yield"]
    ).round(3)
    alloc_df["fertilizer_used_kg"] = (
        alloc_df["allocated_ha"] * alloc_df["fert_per_ha_used"]
    ).round(2)

    # Sort highest allocated land first.
    alloc_df = (
        alloc_df[ALLOCATION_COLUMNS]
        .sort_values(["allocated_ha", "estimated_production"], ascending=[False, False])
        .reset_index(drop=True)
    )

    total_land_used_ha = float(round(alloc_df["allocated_ha"].sum(), 3))
    total_fert_used_kg = float(round(alloc_df["fertilizer_used_kg"].sum(), 2))
    total_est_prod = float(round(alloc_df["estimated_production"].sum(), 3))
    land_used_pct = float(round((total_land_used_ha / float(total_land_ha)) * 100.0, 1))
    fert_used_pct = (
        float(round((total_fert_used_kg / float(fertilizer_budget_kg)) * 100.0, 1))
        if fertilizer_budget_kg > 0
        else 0.0
    )
    crops_selected_count = int((alloc_df["allocated_ha"] > 0).sum())

    # Helpful unused-land explanations and concrete fix suggestions.
    unused_land_ha = max(0.0, float(total_land_ha) - total_land_used_ha)
    if unused_land_ha > 0.05:
        cap_total_ha = num_crops * max_ha
        fert_for_full_land_min = float(np.min(fert_rates)) * float(total_land_ha)
        fert_for_full_land_weighted = float(np.mean(fert_rates)) * float(total_land_ha)

        if float(fertilizer_budget_kg) == 0.0 and total_land_used_ha == 0.0:
            warnings.append(
                "No land was planted because your fertilizer budget is 0 kg and "
                "every available crop uses fertilizer in this plan."
            )
            suggestions.append(
                f"Increase your fertilizer budget to at least {fert_for_full_land_min:,.0f} kg "
                f"to plant all {total_land_ha:,.1f} hectares using the lowest-fertilizer crop."
            )
        elif cap_total_ha < float(total_land_ha) - 0.05:
            needed_share_pct = min(100.0, (1.0 / num_crops) * 100.0)
            warnings.append(
                f"{unused_land_ha:,.2f} ha ({100.0 - land_used_pct:.1f}%) of your land "
                f"was left unused because only {num_crops} crop(s) are available and "
                f"each crop is capped at {effective_max_share * 100:.0f}%."
            )
            suggestions.append(
                f"Raise the max share per crop to at least {needed_share_pct:.0f}% "
                "to use all of your land."
            )
            if num_crops == 1:
                suggestions.append(
                    "Or add more candidate crops so the planner can spread your land across them."
                )
        elif total_fert_used_kg >= float(fertilizer_budget_kg) - 0.5:
            # Estimate fertilizer needed using the chosen/average mix.
            if total_land_used_ha > 0:
                avg_fert_used = total_fert_used_kg / total_land_used_ha
                est_needed = avg_fert_used * float(total_land_ha)
            else:
                est_needed = fert_for_full_land_weighted
            warnings.append(
                f"{unused_land_ha:,.2f} ha ({100.0 - land_used_pct:.1f}%) of your land "
                "was left unused because you ran out of fertilizer before filling all hectares."
            )
            suggestions.append(
                f"Increase your fertilizer budget to around {est_needed:,.0f} kg "
                f"to plant all {total_land_ha:,.1f} hectares at the current crop mix."
            )
        else:
            warnings.append(
                f"{unused_land_ha:,.2f} ha ({100.0 - land_used_pct:.1f}%) of your land "
                "was left unused under the current limits."
            )

    # Plain-English summary message.
    unit_note = "mixed units (includes Coconut nuts)" if (
        include_coconut and bool(alloc_df["is_coconut"].any())
    ) else "tonnes"

    if crops_selected_count == 0:
        message = (
            f"No crops could be planted with {fertilizer_budget_kg:,.0f} kg of fertilizer "
            f"across {total_land_ha:,.1f} ha. See the suggestions below to adjust your plan."
        )
    else:
        top_row = alloc_df.iloc[0]
        message = (
            f"Best {preset} plan found: planted {total_land_used_ha:,.2f} of "
            f"{total_land_ha:,.1f} ha ({land_used_pct:.1f}%) across "
            f"{crops_selected_count} crop(s), led by {top_row['Crop']} "
            f"({top_row['land_share_pct']:.1f}% of your land). "
            f"Estimated total harvest: {total_est_prod:,.2f} {unit_note} using "
            f"{total_fert_used_kg:,.0f} kg of fertilizer."
        )

    return OptimizationResult(
        status="Optimal",
        message=message,
        allocation_df=alloc_df,
        total_land_used_ha=total_land_used_ha,
        total_land_budget_ha=float(total_land_ha),
        land_used_pct=land_used_pct,
        total_fertilizer_used_kg=total_fert_used_kg,
        total_fertilizer_budget_kg=float(fertilizer_budget_kg),
        fertilizer_used_pct=fert_used_pct,
        total_estimated_production=total_est_prod,
        crops_selected_count=crops_selected_count,
        warnings=warnings,
        suggestions=suggestions,
        preset=preset,
        max_crop_share_used=effective_max_share,
        min_crop_share_used=effective_min_share,
        rainfall_tier=rainfall_tier,
        solver_used=solver_used,
    )


def compare_plans(
    optimized_result: OptimizationResult | dict[str, Any],
    baseline_df: pd.DataFrame,
    default_fert_per_ha: float,
    fert_overrides: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compare an optimized plan against a historical baseline land split.

    Works smoothly whether ``optimized_result`` is an :class:`OptimizationResult`
    or its ``.to_dict()`` dictionary, and accepts baseline DataFrames produced
    by :func:`src.data.get_historical_baseline_plan`.
    """
    if isinstance(optimized_result, OptimizationResult):
        opt = optimized_result.to_dict()
    else:
        opt = dict(optimized_result)

    opt_alloc: pd.DataFrame = opt.get("allocation_df", _empty_allocation_df())
    opt_land = float(opt.get("total_land_used_ha", 0.0))
    opt_prod = float(opt.get("total_estimated_production", 0.0))
    opt_fert = float(opt.get("total_fertilizer_used_kg", 0.0))
    opt_crops = int(opt.get("crops_selected_count", 0))
    opt_top_share = (
        float(opt_alloc["land_share_pct"].max())
        if not opt_alloc.empty and "land_share_pct" in opt_alloc.columns
        else 0.0
    )

    if baseline_df is None or baseline_df.empty:
        return {
            "has_baseline": False,
            "optimized": {
                "land_used_ha": round(opt_land, 2),
                "estimated_production": round(opt_prod, 2),
                "fertilizer_used_kg": round(opt_fert, 2),
                "crops_count": opt_crops,
                "top_crop_share_pct": round(opt_top_share, 1),
            },
            "baseline": {
                "land_used_ha": 0.0,
                "estimated_production": 0.0,
                "fertilizer_used_kg": 0.0,
                "crops_count": 0,
                "top_crop_share_pct": 0.0,
            },
            "diff": {},
            "takeaway": "No historical baseline mix was available to compare against.",
        }

    base = baseline_df.copy()
    base["Crop"] = base["Crop"].astype(str).str.strip()
    base_land_col = "allocated_ha" if "allocated_ha" in base.columns else None
    base_prod_col = (
        "estimated_output"
        if "estimated_output" in base.columns
        else ("estimated_production" if "estimated_production" in base.columns else None)
    )
    base_yield_col = (
        "avg_yield"
        if "avg_yield" in base.columns
        else ("predicted_yield" if "predicted_yield" in base.columns else None)
    )

    base_alloc = base[base_land_col].astype(float) if base_land_col else pd.Series(0.0, index=base.index)
    base_land = float(base_alloc.sum())

    if base_prod_col is not None:
        base_prod = float(base[base_prod_col].astype(float).sum())
    elif base_yield_col is not None:
        base_prod = float((base_alloc * base[base_yield_col].astype(float)).sum())
    else:
        base_prod = 0.0

    clean_overrides = {
        str(k).strip(): max(0.0, float(v)) for k, v in (fert_overrides or {}).items()
    }
    base_fert_rates = base["Crop"].map(
        lambda c: clean_overrides.get(c, float(default_fert_per_ha))
    )
    base_fert = float((base_alloc * base_fert_rates).sum())
    base_crops = int((base_alloc > 0).sum())
    base_top_share = (
        float((base_alloc.max() / base_land) * 100.0) if base_land > 0 else 0.0
    )

    prod_diff = opt_prod - base_prod
    prod_diff_pct = (prod_diff / base_prod * 100.0) if base_prod > 0 else 0.0
    fert_diff = opt_fert - base_fert
    land_diff = opt_land - base_land
    crops_diff = opt_crops - base_crops
    top_share_diff = opt_top_share - base_top_share

    if opt.get("status") != "Optimal":
        takeaway = (
            "The planner could not produce a valid plan to compare against the "
            "historical mix. Adjust your limits and try again."
        )
    elif prod_diff > 0.05:
        takeaway = (
            f"Compared with the historical mix, this plan estimates "
            f"{prod_diff:+,.2f} more output ({prod_diff_pct:+.1f}%) while planting "
            f"{opt_crops} crop(s) instead of {base_crops}."
        )
    elif prod_diff < -0.05:
        takeaway = (
            f"Compared with the historical mix, this plan estimates "
            f"{prod_diff:,.2f} less output ({prod_diff_pct:.1f}%), which reflects "
            "your tighter fertilizer or diversification limits."
        )
    else:
        takeaway = (
            "This plan produces roughly the same total output as the historical mix."
        )

    return {
        "has_baseline": True,
        "optimized": {
            "land_used_ha": round(opt_land, 2),
            "estimated_production": round(opt_prod, 2),
            "fertilizer_used_kg": round(opt_fert, 2),
            "crops_count": opt_crops,
            "top_crop_share_pct": round(opt_top_share, 1),
        },
        "baseline": {
            "land_used_ha": round(base_land, 2),
            "estimated_production": round(base_prod, 2),
            "fertilizer_used_kg": round(base_fert, 2),
            "crops_count": base_crops,
            "top_crop_share_pct": round(base_top_share, 1),
        },
        "diff": {
            "land_used_ha": round(land_diff, 2),
            "estimated_production": round(prod_diff, 2),
            "estimated_production_pct": round(prod_diff_pct, 1),
            "fertilizer_used_kg": round(fert_diff, 2),
            "crops_count": crops_diff,
            "top_crop_share_pct": round(top_share_diff, 1),
        },
        "takeaway": takeaway,
    }


def _run_smoke_tests() -> None:
    """Quick command-line check of presets, toggles, overrides, and edge cases."""
    sample_df = pd.DataFrame(
        {
            "Crop": ["Rice", "Maize", "Jute", "Sugarcane", "Coconut"],
            "predicted_yield": [2.8, 3.4, 2.2, 42.0, 9500.0],
        }
    )
    baseline_df = pd.DataFrame(
        {
            "Crop": ["Rice", "Maize", "Jute", "Sugarcane"],
            "allocated_ha": [5.0, 2.5, 1.5, 1.0],
            "avg_yield": [2.5, 3.0, 2.0, 38.0],
            "estimated_output": [12.5, 7.5, 3.0, 38.0],
        }
    )

    print("=== Agri-Decisions Optimizer Smoke Tests ===")

    # 1. Balanced Portfolio
    r_bal = optimize_crop_plan(
        sample_df,
        total_land_ha=10.0,
        fertilizer_budget_kg=2000.0,
        default_fert_per_ha=193.6,
        preset="Balanced Portfolio",
        max_crop_share=0.40,
    )
    print(f"\n[1] Balanced Portfolio -> {r_bal.status} ({r_bal.solver_used})")
    print(f"    {r_bal.message}")
    assert r_bal.status == "Optimal"
    assert r_bal.allocation_df["land_share_pct"].max() <= 40.01

    # 2. Max Production
    r_max = optimize_crop_plan(
        sample_df,
        total_land_ha=10.0,
        fertilizer_budget_kg=2000.0,
        default_fert_per_ha=193.6,
        preset="Max Production",
    )
    print(f"\n[2] Max Production -> {r_max.status}")
    print(f"    {r_max.message}")
    assert r_max.status == "Optimal"
    assert r_max.total_estimated_production >= r_bal.total_estimated_production

    # 3. Dry-Year Safe with Dry Year rainfall tier
    r_dry = optimize_crop_plan(
        sample_df,
        total_land_ha=10.0,
        fertilizer_budget_kg=2000.0,
        default_fert_per_ha=193.6,
        preset="Dry-Year Safe",
        rainfall_tier="Dry Year (Less Rain)",
    )
    print(f"\n[3] Dry-Year Safe (Dry Year) -> {r_dry.status}")
    print(f"    {r_dry.message}")
    print(f"    Max crop share applied: {r_dry.max_crop_share_used * 100:.0f}%")
    assert r_dry.status == "Optimal"
    assert r_dry.allocation_df["land_share_pct"].max() <= 25.01

    # 4. Coconut toggle
    r_coco = optimize_crop_plan(
        sample_df,
        total_land_ha=10.0,
        fertilizer_budget_kg=2000.0,
        default_fert_per_ha=193.6,
        preset="Balanced Portfolio",
        include_coconut=True,
    )
    print(f"\n[4] Coconut Included -> {r_coco.status}")
    print(f"    {r_coco.message}")
    assert r_coco.status == "Optimal"
    assert "Coconut" in r_coco.allocation_df["Crop"].tolist()
    assert any("nuts per hectare" in w for w in r_coco.warnings)

    # 5. Per-crop fertilizer override
    r_ovr = optimize_crop_plan(
        sample_df,
        total_land_ha=10.0,
        fertilizer_budget_kg=1200.0,
        default_fert_per_ha=150.0,
        fert_overrides={"Sugarcane": 400.0, "Maize": 80.0},
        preset="Balanced Portfolio",
    )
    print(f"\n[5] Fertilizer Override -> {r_ovr.status}")
    print(f"    {r_ovr.message}")
    assert r_ovr.status == "Optimal"
    assert r_ovr.total_fertilizer_used_kg <= 1200.05

    # 6. Infeasible case (min_crop_share * num_crops > 1.0)
    r_inf = optimize_crop_plan(
        sample_df,
        total_land_ha=10.0,
        fertilizer_budget_kg=2000.0,
        default_fert_per_ha=193.6,
        min_crop_share=0.35,  # 4 non-Coconut crops * 35% = 140% > 100%
    )
    print(f"\n[6] Infeasible Min Share -> {r_inf.status}")
    print(f"    {r_inf.message}")
    print(f"    Suggestion: {r_inf.suggestions[0]}")
    assert r_inf.status == "Infeasible"

    # 7. Fertilizer budget == 0
    r_zero_fert = optimize_crop_plan(
        sample_df,
        total_land_ha=10.0,
        fertilizer_budget_kg=0.0,
        default_fert_per_ha=193.6,
    )
    print(f"\n[7] Zero Fertilizer Budget -> {r_zero_fert.status}")
    print(f"    {r_zero_fert.message}")
    assert r_zero_fert.status == "Optimal"
    assert r_zero_fert.total_land_used_ha == 0.0

    # 8. Single candidate crop with max_crop_share = 0.40
    single_df = sample_df.iloc[[0]].copy()
    r_single = optimize_crop_plan(
        single_df,
        total_land_ha=10.0,
        fertilizer_budget_kg=2000.0,
        default_fert_per_ha=193.6,
        max_crop_share=0.40,
    )
    print(f"\n[8] Single Crop (40% cap) -> {r_single.status}")
    print(f"    {r_single.message}")
    print(f"    Suggestion: {r_single.suggestions[0]}")
    assert r_single.status == "Optimal"
    assert abs(r_single.total_land_used_ha - 4.0) < 1e-3

    # 9. All predicted_yield == 0
    zero_yield_df = pd.DataFrame({"Crop": ["Rice", "Maize"], "predicted_yield": [0.0, 0.0]})
    r_zero_y = optimize_crop_plan(
        zero_yield_df,
        total_land_ha=10.0,
        fertilizer_budget_kg=2000.0,
        default_fert_per_ha=193.6,
    )
    print(f"\n[9] All Zero Yields -> {r_zero_y.status}")
    assert r_zero_y.status == "Optimal"
    assert any("predicted yield of 0" in w for w in r_zero_y.warnings)

    # 10. Plan comparison vs. baseline
    cmp_res = compare_plans(
        r_bal,
        baseline_df=baseline_df,
        default_fert_per_ha=193.6,
    )
    print(f"\n[10] Compare vs. Baseline -> {cmp_res['takeaway']}")
    assert cmp_res["has_baseline"] is True

    print("\nAll 10 smoke tests passed!")


if __name__ == "__main__":
    _run_smoke_tests()
