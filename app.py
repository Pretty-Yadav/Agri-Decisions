"""Agri-Decisions — Beginner-friendly crop planning dashboard.

Focused strictly on helping a first-time user make and understand ONE clear
decision: which crops to plant, how much land goes to each, and how much
fertilizer it uses — with plain-English explanations and zero clutter.
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    DATA_SUMMARY_PATH,
    EXCLUDED_DEFAULT_CROPS,
    GLOSSARY,
    PROVENANCE_BADGES,
    RAINFALL_TIERS,
    SEASON_LABELS,
)
from src.data import (
    compute_rainfall_thresholds,
    get_candidate_crops,
    get_historical_baseline_plan,
    get_rainfall_info,
    get_year_fertilizer_intensity,
    load_clean_data,
    split_train_test,
)
from src.model import load_metrics, load_model, predict_crop_yields
from src.optimizer import OPTIMIZER_PRESETS, compare_plans, optimize_crop_plan

# ---------------------------------------------------------------------------
# Page Setup & Gentle Agri Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Agri-Decisions — Crop Planning Made Simple",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .hero-box {
        background: linear-gradient(135deg, #EEF5EA 0%, #F7FAF4 100%);
        border: 1px solid #C8E0BF;
        border-radius: 14px;
        padding: 1.15rem 1.4rem;
        margin-bottom: 1.0rem;
      }
      .hero-title {
        font-size: 1.7rem;
        font-weight: 700;
        color: #1B4332;
        margin: 0 0 0.25rem 0;
      }
      .hero-sub {
        font-size: 0.98rem;
        color: #2D4A32;
        margin: 0;
      }
      .decision-card {
        background-color: #E8F5E9;
        border-left: 5px solid #2E7D32;
        border-radius: 8px;
        padding: 0.95rem 1.15rem;
        margin-bottom: 0.9rem;
        color: #1B3A1E;
        font-size: 1.0rem;
      }
      .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin: 0.35rem 0 0.8rem 0;
      }
      .badge {
        display: inline-block;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        border: 1px solid transparent;
      }
      .badge-data { background:#E3F2FD; color:#0D47A1; border-color:#90CAF9; }
      .badge-ai { background:#F3E5F5; color:#4A148C; border-color:#CE93D8; }
      .badge-input { background:#FFF8E1; color:#8D6E00; border-color:#FFE082; }
      .badge-assumption { background:#FBE9E7; color:#BF360C; border-color:#FFAB91; }
      .soft-note {
        background-color: #F4F8F2;
        border: 1px solid #D5E4CF;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.75rem;
        color: #243624;
        font-size: 0.93rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading historical crop data...")
def cached_load_data() -> pd.DataFrame:
    return load_clean_data()


@st.cache_data(show_spinner=False)
def cached_rainfall_thresholds() -> pd.DataFrame:
    df = cached_load_data()
    train_df, _ = split_train_test(df)
    return compute_rainfall_thresholds(train_df)


@st.cache_data(show_spinner=False)
def cached_data_summary() -> dict[str, Any]:
    with open(DATA_SUMMARY_PATH, "r", encoding="utf-8") as handle:
        return json.load(handle)


@st.cache_resource(show_spinner="Loading AI crop-yield model...")
def cached_load_model() -> Any:
    return load_model()


@st.cache_data(show_spinner=False)
def cached_load_metrics() -> dict[str, Any]:
    return load_metrics()


# ---------------------------------------------------------------------------
# Small Chart & Badge Helpers (zero title/legend collisions!)
# ---------------------------------------------------------------------------
def _apply_clean_layout(
    fig: go.Figure,
    height: int = 340,
    show_legend: bool = True,
    bottom_margin: int = 70,
) -> go.Figure:
    """Apply clean, overlap-free Plotly layout with legend safely BELOW the chart."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        title=None,  # Titles are always rendered via st.markdown above the chart
        margin=dict(l=20, r=20, t=20, b=bottom_margin if show_legend else 40),
        showlegend=show_legend,
        legend=(
            dict(
                orientation="h",
                yanchor="top",
                y=-0.22,
                xanchor="center",
                x=0.5,
                title_text="",
            )
            if show_legend
            else None
        ),
        font=dict(size=13, color="#1F2D1F"),
    )
    return fig


def _render_badges(keys: list[str]) -> None:
    css_map = {
        "From Data": "badge-data",
        "AI Estimate": "badge-ai",
        "Your Input": "badge-input",
        "Project Assumption": "badge-assumption",
    }
    pills = []
    for key in keys:
        if key in PROVENANCE_BADGES:
            desc = PROVENANCE_BADGES[key]
            pills.append(
                f'<span class="badge {css_map[key]}" title="{desc}">'
                f"{key}</span>"
            )
    if pills:
        st.markdown(f'<div class="badge-row">{"".join(pills)}</div>', unsafe_allow_html=True)


def _format_num(value: float, decimals: int = 1) -> str:
    return f"{value:,.{decimals}f}"


def _build_reason_bullets(
    result: Any,
    state: str,
    season_label: str,
    rainfall_tier: str,
    preset: str,
    include_coconut: bool,
) -> list[str]:
    """Generate short, plain-English bullets explaining WHY this plan was chosen."""
    bullets: list[str] = []
    alloc = result.allocation_df
    if not alloc.empty:
        top = alloc.iloc[0]
        bullets.append(
            f"**Top pick — {top['Crop']}:** It gets **{_format_num(top['allocated_ha'])} ha** "
            f"({_format_num(top['land_share_pct'])}%) because the AI estimates a strong harvest of "
            f"**{_format_num(top['predicted_yield'], 2)}** per hectare for {state} in {season_label}."
        )
    if result.crops_selected_count > 1:
        bullets.append(
            f"**Spreading risk ({preset}):** Rather than betting everything on one crop, "
            f"your land is shared across **{result.crops_selected_count} crops** so one bad season "
            f"hurts less."
        )
    if "Dry Year" in rainfall_tier:
        bullets.append(
            "**Dry-Year caution:** Because you selected a Dry Year, we use a lower rainfall "
            "estimate and advise avoiding putting too much land into one crop "
            "*(Project Assumption — the dataset does not list exact crop water needs)*."
        )
    elif "Wet Year" in rainfall_tier:
        bullets.append(
            "**Wet-Year scenario:** Rainfall is set higher than average for this region based on "
            "past records."
        )
    if not include_coconut:
        bullets.append(
            "**Why Coconut is hidden by default:** Coconut is counted in individual **nuts**, "
            "while other crops are counted in **tonnes**, so mixing them would skew the math."
        )
    return bullets


# ---------------------------------------------------------------------------
# Load Data & Model
# ---------------------------------------------------------------------------
clean_df = cached_load_data()
rainfall_thresholds = cached_rainfall_thresholds()
data_summary = cached_data_summary()
model = cached_load_model()
metrics = cached_load_metrics()

# ---------------------------------------------------------------------------
# Sidebar — Simple Guided Inputs
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🛠️ Plan Your Farm")
    st.caption("Change any option below — your crop plan updates automatically.")

    all_states = sorted(clean_df["State"].unique().tolist())
    default_state_idx = all_states.index("Karnataka") if "Karnataka" in all_states else 0
    selected_state = st.selectbox(
        "1. Region / State",
        options=all_states,
        index=default_state_idx,
        help="Choose the Indian state or union territory you want to plan for.",
    )

    state_seasons = sorted(
        clean_df.loc[clean_df["State"] == selected_state, "Season"].unique().tolist()
    )
    default_season_idx = state_seasons.index("Kharif") if "Kharif" in state_seasons else 0
    selected_season = st.selectbox(
        "2. Growing Season",
        options=state_seasons,
        index=default_season_idx,
        format_func=lambda s: SEASON_LABELS.get(s, s),
        help="Pick when you plan to grow your crops.",
    )

    planning_year = st.slider(
        "3. Planning Year",
        min_value=1997,
        max_value=2025,
        value=2020,
        help="Choose a year. Historical records go from 1997 to 2020; later years extend the trend.",
    )
    if planning_year > 2020:
        st.caption(
            f"Note: Data ends in 2020, so {planning_year} extends historical patterns."
        )

    total_land_ha = st.number_input(
        "4. Total Land Size (hectares)",
        min_value=0.5,
        max_value=100_000.0,
        value=100.0,
        step=5.0,
        help="1 hectare is about 1.5 football/soccer fields (2.5 acres).",
    )
    st.caption("💡 1 hectare ≈ 1.5 football fields (2.5 acres).")

    default_fert_per_ha = get_year_fertilizer_intensity(clean_df, planning_year)
    suggested_fert_budget = round(total_land_ha * default_fert_per_ha, 0)

    if "fert_budget_kg" not in st.session_state:
        st.session_state["fert_budget_kg"] = suggested_fert_budget

    fertilizer_budget_kg = st.number_input(
        "5. Fertilizer Budget (kg)",
        min_value=0.0,
        max_value=50_000_000.0,
        value=float(st.session_state["fert_budget_kg"]),
        step=500.0,
        key="fert_budget_input",
        help="Total fertilizer available across all your land.",
    )
    if st.button(
        f"Use typical budget ({_format_num(suggested_fert_budget, 0)} kg)",
        width="stretch",
        help=f"Uses ~{_format_num(default_fert_per_ha, 1)} kg/ha from the dataset.",
    ):
        st.session_state["fert_budget_kg"] = suggested_fert_budget
        st.rerun()

    rainfall_tier_options = list(RAINFALL_TIERS.keys())
    selected_rainfall_tier = st.selectbox(
        "6. Rainfall Scenario",
        options=rainfall_tier_options,
        index=1,
        help="Pick whether you expect less rain, normal rain, or more rain than usual.",
    )
    rainfall_info = get_rainfall_info(
        rainfall_thresholds, selected_state, selected_season, selected_rainfall_tier
    )
    rainfall_mm = float(rainfall_info["rainfall_mm"])
    st.caption(
        f"🌧️ **{_format_num(rainfall_mm, 0)} mm/year** "
        f"(usual range: {_format_num(rainfall_info['p25'], 0)}–{_format_num(rainfall_info['p75'], 0)} mm)"
    )

    preset_options = list(OPTIMIZER_PRESETS.keys())
    selected_preset = st.radio(
        "7. Planning Style",
        options=preset_options,
        index=0,
        format_func=lambda p: p,
        help="Balanced spreads risk across crops; Max Production aims for the biggest total harvest; Dry-Year Safe is extra cautious.",
    )
    st.caption(OPTIMIZER_PRESETS[selected_preset]["description"])

    include_coconut = st.checkbox(
        "Include Coconut (nuts, not tonnes)",
        value=False,
        help="Off by default because Coconut is counted in individual nuts rather than tonnes.",
    )

    with st.expander("⚙️ Advanced Options (Optional)"):
        default_cap_pct = int(OPTIMIZER_PRESETS[selected_preset]["default_max_crop_share"] * 100)
        max_crop_share_pct = st.slider(
            "Max share for any single crop (%)",
            min_value=10,
            max_value=100,
            value=default_cap_pct,
            step=5,
            help="Lower values force more crop variety.",
        )
        min_crop_share_pct = st.slider(
            "Min share for each crop (%)",
            min_value=0,
            max_value=50,
            value=0,
            step=5,
            help="Leave at 0% unless you want every listed crop planted.",
        )
        st.caption(
            "In this dataset, every crop in the same year shares one national "
            "fertilizer rate per hectare. Edit values below to test custom rates."
        )
        preview_candidates = get_candidate_crops(
            clean_df, selected_state, selected_season, include_coconut=include_coconut
        )
        fert_overrides: dict[str, float] = {}
        if not preview_candidates.empty:
            editor_df = pd.DataFrame(
                {
                    "Crop": preview_candidates["Crop"].tolist(),
                    "Default kg/ha": [round(default_fert_per_ha, 1)] * len(preview_candidates),
                    "Custom kg/ha": [None] * len(preview_candidates),
                }
            )
            edited = st.data_editor(
                editor_df,
                hide_index=True,
                disabled=["Crop", "Default kg/ha"],
                width="stretch",
                key=f"fert_editor_{selected_state}_{selected_season}_{include_coconut}",
            )
            for _, row in edited.iterrows():
                val = row["Custom kg/ha"]
                if pd.notna(val):
                    try:
                        fval = float(val)
                        if fval >= 0:
                            fert_overrides[str(row["Crop"])] = fval
                    except (TypeError, ValueError):
                        pass

# ---------------------------------------------------------------------------
# Compute Core Decision Data (Single Source of Truth)
# ---------------------------------------------------------------------------
candidate_crops_df = get_candidate_crops(
    clean_df, selected_state, selected_season, include_coconut=include_coconut
)

pred_df = pd.DataFrame(columns=["Crop", "predicted_yield"])
if not candidate_crops_df.empty:
    pred_df = predict_crop_yields(
        model=model,
        candidate_crops=candidate_crops_df["Crop"].tolist(),
        state=selected_state,
        season=selected_season,
        year=planning_year,
        rainfall_mm=rainfall_mm,
        fert_per_ha=default_fert_per_ha,
    )
    crop_inputs_df = candidate_crops_df.merge(pred_df, on="Crop", how="left")
else:
    crop_inputs_df = pd.DataFrame(
        columns=["Crop", "predicted_yield", "historical_avg_yield", "reliability_note"]
    )

opt_result = optimize_crop_plan(
    crop_yields_df=crop_inputs_df,
    total_land_ha=total_land_ha,
    fertilizer_budget_kg=fertilizer_budget_kg,
    default_fert_per_ha=default_fert_per_ha,
    fert_overrides=fert_overrides or None,
    preset=selected_preset,
    max_crop_share=max_crop_share_pct / 100.0,
    min_crop_share=min_crop_share_pct / 100.0,
    include_coconut=include_coconut,
    rainfall_tier=selected_rainfall_tier,
)

baseline_df = get_historical_baseline_plan(
    clean_df,
    selected_state,
    selected_season,
    total_land_ha=total_land_ha,
    include_coconut=include_coconut,
)
comparison = compare_plans(
    optimized_result=opt_result,
    baseline_df=baseline_df,
    default_fert_per_ha=default_fert_per_ha,
    fert_overrides=fert_overrides or None,
)

season_friendly = SEASON_LABELS.get(selected_season, selected_season)
unit_label = "mixed units (tonnes + nuts)" if (
    include_coconut and not opt_result.allocation_df.empty and opt_result.allocation_df["is_coconut"].any()
) else "tonnes"

# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-box">
      <div class="hero-title">🌱 Agri-Decisions — Simple Crop Planning</div>
      <p class="hero-sub">
        Pick your region, season, land size, and budget on the left.
        We recommend a clear, easy-to-follow crop plan — no farming or math background needed.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 3 Clean, Decision-First Tabs
# ---------------------------------------------------------------------------
tab_plan, tab_compare, tab_about = st.tabs(
    [
        "✅ My Crop Plan",
        "⚖️ Plan vs. Past Practice",
        "ℹ️ How It Works & Limits",
    ]
)

# ===========================================================================
# TAB 1: MY CROP PLAN (The Main Decision Screen)
# ===========================================================================
with tab_plan:
    _render_badges(["Your Input", "AI Estimate", "From Data", "Project Assumption"])

    if opt_result.status != "Optimal" or opt_result.allocation_df.empty:
        st.error(f"**No plan could be created yet:** {opt_result.message}")
        if opt_result.suggestions:
            st.markdown("**How to fix this:**")
            for tip in opt_result.suggestions:
                st.markdown(f"- {tip}")
    else:
        alloc = opt_result.allocation_df.copy()
        st.markdown(
            f"""
            <div class="decision-card">
              <strong>Recommended Decision ({selected_state} · {season_friendly} · {planning_year}):</strong><br>
              Plant <strong>{opt_result.crops_selected_count} crop(s)</strong> across
              <strong>{_format_num(opt_result.total_land_used_ha)} of {_format_num(opt_result.total_land_budget_ha)} hectares</strong>
              using <strong>{_format_num(opt_result.total_fertilizer_used_kg, 0)} kg</strong> of fertilizer.
              Expected total harvest: <strong>{_format_num(opt_result.total_estimated_production)} {unit_label}</strong>.
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Key numbers at a glance
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Land Used", f"{_format_num(opt_result.total_land_used_ha)} ha", f"{_format_num(opt_result.land_used_pct, 0)}% of budget")
        m2.metric("Fertilizer Used", f"{_format_num(opt_result.total_fertilizer_used_kg, 0)} kg", f"{_format_num(opt_result.fertilizer_used_pct, 0)}% of budget")
        m3.metric("Crops Chosen", f"{opt_result.crops_selected_count}")
        m4.metric("Est. Total Harvest", f"{_format_num(opt_result.total_estimated_production)}", unit_label)

        # Budget progress bars
        b1, b2 = st.columns(2)
        with b1:
            st.caption(f"Land Budget Used ({_format_num(opt_result.land_used_pct, 0)}%)")
            st.progress(min(max(opt_result.land_used_pct / 100.0, 0.0), 1.0))
        with b2:
            st.caption(f"Fertilizer Budget Used ({_format_num(opt_result.fertilizer_used_pct, 0)}%)")
            st.progress(min(max(opt_result.fertilizer_used_pct / 100.0, 0.0), 1.0))

        st.markdown("")
        col_chart, col_why = st.columns([1.3, 1.0], gap="large")

        with col_chart:
            st.markdown("#### Recommended Land Split (hectares)")
            chart_df = alloc.sort_values("allocated_ha", ascending=True)
            fig_alloc = px.bar(
                chart_df,
                x="allocated_ha",
                y="Crop",
                orientation="h",
                text=chart_df["land_share_pct"].map(lambda v: f"{v:.1f}%"),
                color="allocated_ha",
                color_continuous_scale=["#81C784", "#2E7D32"],
                labels={"allocated_ha": "Hectares Planted", "Crop": ""},
            )
            fig_alloc.update_traces(textposition="outside", cliponaxis=False)
            fig_alloc.update_layout(coloraxis_showscale=False)
            _apply_clean_layout(fig_alloc, height=max(260, len(chart_df) * 46), show_legend=False)
            st.plotly_chart(fig_alloc, width="stretch")

        with col_why:
            st.markdown("#### Why We Suggest This Plan")
            for bullet in _build_reason_bullets(
                opt_result,
                selected_state,
                season_friendly,
                selected_rainfall_tier,
                selected_preset,
                include_coconut,
            ):
                st.markdown(f"- {bullet}")

            if opt_result.warnings:
                with st.expander("⚠️ Notes & Warnings", expanded=False):
                    for w in opt_result.warnings:
                        st.warning(w)
            if opt_result.suggestions:
                st.markdown("**Tips to adjust your plan:**")
                for tip in opt_result.suggestions:
                    st.markdown(f"- {tip}")

        st.markdown("#### Action Table: Exactly What to Plant")
        display_df = pd.DataFrame(
            {
                "Crop": alloc["Crop"],
                "Land to Plant (ha)": alloc["allocated_ha"].round(2),
                "Share of Land (%)": alloc["land_share_pct"].round(1),
                "AI Est. Yield (per ha)": alloc["predicted_yield"].round(2),
                f"Est. Harvest ({unit_label})": alloc["estimated_production"].round(2),
                "Fertilizer Needed (kg)": alloc["fertilizer_used_kg"].round(0),
            }
        )
        st.dataframe(display_df, hide_index=True, width="stretch")

        csv_bytes = display_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download My Crop Plan (CSV)",
            data=csv_bytes,
            file_name=f"agri_plan_{selected_state.lower().replace(' ', '_')}_{selected_season.lower()}_{planning_year}.csv",
            mime="text/csv",
        )


# ===========================================================================
# TAB 2: PLAN VS. PAST PRACTICE
# ===========================================================================
with tab_compare:
    st.markdown("### How Does This Compare to Past Farming Here?")
    st.caption(
        f"Comparing your suggested **{selected_preset}** plan against how farmers in "
        f"**{selected_state}** typically split land during **{season_friendly}**."
    )

    if opt_result.status != "Optimal" or baseline_df.empty:
        st.info("Adjust your sidebar settings until a valid crop plan is created to compare it with past history.")
    else:
        st.markdown(
            f'<div class="decision-card"><strong>Bottom Line:</strong> {comparison["takeaway"]}</div>',
            unsafe_allow_html=True,
        )

        opt_m = comparison["optimized"]
        diff = comparison["diff"]

        c1, c2, c3 = st.columns(3)
        c1.metric(
            f"Est. Harvest ({unit_label})",
            _format_num(opt_m["estimated_production"]),
            delta=f"{diff['estimated_production']:+,.1f} vs. past mix",
        )
        c2.metric(
            "Crops Planted",
            f"{opt_m['crops_count']}",
            delta=f"{diff['crops_count']:+d} vs. past mix",
        )
        c3.metric(
            "Biggest Single Crop Share",
            f"{_format_num(opt_m['top_crop_share_pct'])}%",
            delta=f"{diff['top_crop_share_pct']:+.1f}% vs. past mix",
            delta_color="inverse",
        )

        # Build clean side-by-side comparison bar chart (top 8 crops combined)
        opt_part = opt_result.allocation_df[["Crop", "allocated_ha"]].rename(
            columns={"allocated_ha": "Suggested Plan (ha)"}
        )
        base_part = baseline_df[["Crop", "allocated_ha"]].rename(
            columns={"allocated_ha": "Past Typical Split (ha)"}
        )
        merged = opt_part.merge(base_part, on="Crop", how="outer")
        merged["Suggested Plan (ha)"] = merged["Suggested Plan (ha)"].fillna(0.0)
        merged["Past Typical Split (ha)"] = merged["Past Typical Split (ha)"].fillna(0.0)
        merged["total"] = merged["Suggested Plan (ha)"] + merged["Past Typical Split (ha)"]
        merged = merged.sort_values("total", ascending=False).head(8)

        long_df = merged.melt(
            id_vars=["Crop"],
            value_vars=["Suggested Plan (ha)", "Past Typical Split (ha)"],
            var_name="Plan",
            value_name="Hectares",
        )

        st.markdown("#### Land Split: Suggested Plan vs. Past Typical Split (Top Crops)")
        fig_cmp = px.bar(
            long_df,
            x="Crop",
            y="Hectares",
            color="Plan",
            barmode="group",
            color_discrete_map={
                "Suggested Plan (ha)": "#2E7D32",
                "Past Typical Split (ha)": "#90A4AE",
            },
            labels={"Hectares": "Hectares Planted", "Crop": ""},
        )
        _apply_clean_layout(fig_cmp, height=380, show_legend=True, bottom_margin=85)
        st.plotly_chart(fig_cmp, width="stretch")


# ===========================================================================
# TAB 3: HOW IT WORKS & LIMITS
# ===========================================================================
with tab_about:
    st.markdown("### How Reliable Is This App?")
    st.caption(
        "We tested 3 simple methods on future years they had never seen before "
        "(trained on 1997–2016, tested on 2017–2020) so you can trust the numbers honestly."
    )

    comp_rows = metrics.get("comparison", [])
    winner_name = metrics.get("selected_model", "")
    if comp_rows:
        st.markdown("#### Average Prediction Error on Regular Crops (Lower Is Better)")
        st.caption(
            "Coconut is counted in nuts instead of tonnes, so we check regular crops "
            "separately to make a fair comparison."
        )
        err_df = pd.DataFrame(
            [
                {
                    "Model": f"{row['model_name']} (Selected)" if row["model_name"] == winner_name else row["model_name"],
                    "Typical Error (MAE)": row["non_coconut"]["MAE"],
                    "Big-Miss Error (RMSE)": row["non_coconut"]["RMSE"],
                }
                for row in comp_rows
            ]
        )
        err_long = err_df.melt(
            id_vars=["Model"],
            value_vars=["Typical Error (MAE)", "Big-Miss Error (RMSE)"],
            var_name="Error Type",
            value_name="Error (tonnes/ha)",
        )
        fig_err = px.bar(
            err_long,
            x="Model",
            y="Error (tonnes/ha)",
            color="Error Type",
            barmode="group",
            color_discrete_map={
                "Typical Error (MAE)": "#2E7D32",
                "Big-Miss Error (RMSE)": "#1565C0",
            },
            labels={"Model": "", "Error (tonnes/ha)": "Error (tonnes/ha)"},
        )
        _apply_clean_layout(fig_err, height=360, show_legend=True, bottom_margin=85)
        st.plotly_chart(fig_err, width="stretch")

        st.success(
            f"**Selected model: {winner_name}.** It uses **Crop, Year, Season, State, "
            f"Annual Rainfall, and Fertilizer per Hectare** — and strictly blocks "
            f"`Production` and `Area` so there is no cheating (target leakage)."
        )

    c_can, c_cant = st.columns(2)
    with c_can:
        st.markdown(
            """
            <div class="soft-note">
              <strong>✅ What This App Can Help You Do</strong>
              <ul>
                <li>Split a land and fertilizer budget across crops clearly.</li>
                <li>Avoid risking everything on one crop with Balanced or Dry-Year Safe modes.</li>
                <li>Compare a suggested plan against past regional farming patterns.</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_cant:
        st.markdown(
            """
            <div class="soft-note">
              <strong>⚠️ What This App Cannot Do (Missing Data)</strong>
              <ul>
                <li>No irrigation water supply or groundwater limits.</li>
                <li>No soil nutrients (N, P, K) or soil health tests.</li>
                <li>No crop market prices, farming costs, or profit estimates.</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.expander("📋 Honest Dataset Notes (4 Things to Know)"):
        quirks = data_summary.get("data_quirks", {})
        st.markdown(
            f"- **Coconut units:** `{quirks.get('coconut_stats', {}).get('row_count', 172)}` Coconut rows are counted in **nuts/ha**, not tonnes/ha — hidden by default.\n"
            f"- **Same fertilizer/ha per year:** Every crop in the same year shares practically the same dataset fertilizer rate (use *Advanced Options* in the sidebar to test custom per-crop rates).\n"
            f"- **Zero-yield rows:** `{quirks.get('zero_yield_count', 112)}` rows record zero production/yield (kept and flagged transparently).\n"
            f"- **Yield vs. Production ÷ Area:** `{quirks.get('yield_mismatch_count', 1441)}` rows differ by > 1 due to state-level averaging in the source file."
        )

    with st.expander("📖 Beginner's Glossary"):
        for term, definition in GLOSSARY.items():
            st.markdown(f"- **{term}:** {definition}")

    with st.expander("🧮 How the Planner Math Works (Optional)"):
        st.markdown(
            "We maximize total estimated harvest `sum(land_i × predicted_yield_i)` "
            "while making sure:\n"
            "- Total land planted ≤ your land budget\n"
            "- Total fertilizer used ≤ your fertilizer budget\n"
            "- Every crop stays within your min/max share limits (so one crop cannot take everything)\n"
            "- Land allocated to each crop is ≥ 0\n\n"
            "Solved with **PuLP** (automatically using **SciPy HiGHS** if no external CBC binary is installed)."
        )
