"""Agri-Decisions: Beginner-Friendly Crop Planning & Yield Explorer Dashboard.

Run locally with:
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    DATA_SUMMARY_PATH,
    DEFAULT_RAINFALL_TIER,
    EXCLUDED_DEFAULT_CROPS,
    GLOSSARY,
    METRICS_PATH,
    MODEL_PATH,
    PROVENANCE_BADGES,
    RAINFALL_TIERS,
    SEASON_LABELS,
    TRAIN_END_YEAR,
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
from src.optimizer import (
    DEFAULT_PRESET,
    OPTIMIZER_PRESETS,
    compare_plans,
    optimize_crop_plan,
)

# ---------------------------------------------------------------------------
# Page setup & friendly custom styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Agri-Decisions — Simple Crop Planner",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }
    .hero-card {
        background: linear-gradient(135deg, #EEF5EA 0%, #E3F0DC 100%);
        border: 1px solid #C8DEC0;
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 700;
        color: #1B4332;
        margin: 0 0 0.25rem 0;
    }
    .hero-subtitle {
        font-size: 1.02rem;
        color: #2D4A36;
        margin: 0;
    }
    .soft-card {
        background-color: #FFFFFF;
        border: 1px solid #DCE8D6;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        height: 100%;
    }
    .soft-card h4 {
        margin: 0 0 0.35rem 0;
        color: #1F4E29;
        font-size: 1.02rem;
    }
    .soft-card p {
        margin: 0;
        color: #2F3E2F;
        font-size: 0.92rem;
        line-height: 1.45;
    }
    .summary-banner {
        background-color: #EEF5EA;
        border-left: 5px solid #2E7D32;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        margin: 0.5rem 0 1rem 0;
        font-size: 1.02rem;
        color: #1F2D1F;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin: 0.35rem 0 0.85rem 0;
    }
    .badge {
        display: inline-block;
        padding: 0.22rem 0.62rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        border: 1px solid transparent;
    }
    .badge-data {
        background-color: #E8F2FA;
        color: #1B4F72;
        border-color: #BBD8EE;
    }
    .badge-ai {
        background-color: #F0ECFA;
        color: #4A2E82;
        border-color: #D2C6EC;
    }
    .badge-input {
        background-color: #E6F4EA;
        color: #1E6B34;
        border-color: #B7DEC2;
    }
    .badge-assumption {
        background-color: #FFF4E5;
        color: #8A4B08;
        border-color: #F2D0A4;
    }
    .step-number {
        display: inline-block;
        background-color: #2E7D32;
        color: #FFFFFF;
        font-weight: 700;
        border-radius: 50%;
        width: 1.65rem;
        height: 1.65rem;
        line-height: 1.65rem;
        text-align: center;
        margin-right: 0.45rem;
        font-size: 0.88rem;
    }
    .limitation-box {
        background-color: #FFF9EE;
        border: 1px solid #EED7A8;
        border-left: 5px solid #C67C13;
        border-radius: 10px;
        padding: 1rem 1.25rem;
        margin-top: 0.8rem;
    }
    .limitation-box h4 {
        margin: 0 0 0.4rem 0;
        color: #7D4A00;
    }
    .limitation-box li {
        color: #3D2E15;
        margin-bottom: 0.28rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

CHART_COLORS = [
    "#2E7D32",
    "#66BB6A",
    "#1565C0",
    "#F9A825",
    "#8D6E63",
    "#00897B",
    "#7E57C2",
    "#EF6C00",
    "#455A64",
    "#C62828",
]


# ---------------------------------------------------------------------------
# Cached loaders for smooth performance on Streamlit Cloud
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading historical crop records...")
def cached_load_data() -> pd.DataFrame:
    return load_clean_data()


@st.cache_data(show_spinner=False)
def cached_rainfall_thresholds() -> pd.DataFrame:
    df = cached_load_data()
    train_df, _ = split_train_test(df, train_end_year=TRAIN_END_YEAR)
    return compute_rainfall_thresholds(train_df)


@st.cache_data(show_spinner=False)
def cached_data_summary() -> dict[str, Any]:
    path = Path(DATA_SUMMARY_PATH)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def cached_metrics() -> dict[str, Any]:
    return load_metrics(METRICS_PATH)


@st.cache_resource(show_spinner="Loading crop yield AI model...")
def cached_load_model() -> Any:
    return load_model(MODEL_PATH)


def render_badges(labels: list[str]) -> None:
    """Render small color-coded provenance badges with plain-English tooltips."""
    css_map = {
        "From Data": "badge-data",
        "AI Estimate": "badge-ai",
        "Your Input": "badge-input",
        "Project Assumption": "badge-assumption",
    }
    pills = []
    for label in labels:
        tooltip = PROVENANCE_BADGES.get(label, "")
        css_cls = css_map.get(label, "badge-data")
        safe_title = tooltip.replace('"', "&quot;")
        pills.append(
            f'<span class="badge {css_cls}" title="{safe_title}">{label}</span>'
        )
    st.markdown(f'<div class="badge-row">{"".join(pills)}</div>', unsafe_allow_html=True)


def harvest_unit_label(include_coconut: bool, has_coconut: bool) -> str:
    """Return a clear unit label so users never confuse tonnes with nuts."""
    if include_coconut and has_coconut:
        return "mixed units (tonnes + Coconut nuts)"
    return "tonnes"


def apply_chart_theme(fig: go.Figure, height: int = 380) -> go.Figure:
    """Apply consistent, crisp light styling to Plotly charts."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#1F2D1F", family="sans-serif"),
        margin=dict(l=20, r=20, t=48, b=24),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#EDF2EC", zerolinecolor="#CFD9CC")
    fig.update_yaxes(showgrid=True, gridcolor="#EDF2EC", zerolinecolor="#CFD9CC")
    return fig


def friendly_model_label(model_name: str, selected_model: str) -> str:
    """Short, readable label for the 3 models in charts and tables."""
    if "Median" in model_name:
        base = "Median Baseline"
    elif "Random Forest" in model_name:
        base = "Random Forest"
    elif "HistGradient" in model_name:
        base = "HistGradientBoosting"
    else:
        base = model_name
    return f"{base} (Selected)" if model_name == selected_model else base


# ---------------------------------------------------------------------------
# Load data & artifacts
# ---------------------------------------------------------------------------
try:
    df = cached_load_data()
    thresholds_df = cached_rainfall_thresholds()
    data_summary = cached_data_summary()
    metrics = cached_metrics()
    model = cached_load_model()
except Exception as exc:
    st.error(
        "We could not load the project data or trained AI model files yet. "
        f"Details: {exc}"
    )
    st.stop()

# ---------------------------------------------------------------------------
# Top hero banner
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">🌱 Agri-Decisions — Crop Planning Made Simple</div>
        <p class="hero-subtitle">
            Explore 24 years of Indian crop history, preview expected harvests under different rainfall
            years, and get a plain-English plan for splitting your farmland and fertilizer budget.
            No farming or machine learning background needed!
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar controls (guided & beginner-friendly)
# ---------------------------------------------------------------------------
st.sidebar.header("🛠️ Set Up Your Scenario")
st.sidebar.caption(
    "Pick a place, season, and farm size below. Every chart and recommendation updates automatically."
)

all_states = sorted(df["State"].unique().tolist())
default_state = (
    "Karnataka"
    if "Karnataka" in all_states
    else ("Assam" if "Assam" in all_states else all_states[0])
)
selected_state = st.sidebar.selectbox(
    "1. Region / State",
    options=all_states,
    index=all_states.index(default_state),
    help="Choose the Indian state whose past crop history you want to explore and plan for.",
)

state_seasons = sorted(
    df.loc[df["State"] == selected_state, "Season"].unique().tolist()
)
default_season = "Kharif" if "Kharif" in state_seasons else state_seasons[0]
selected_season = st.sidebar.selectbox(
    "2. Growing Season",
    options=state_seasons,
    index=state_seasons.index(default_season),
    format_func=lambda s: SEASON_LABELS.get(s, s),
    help=(
        "Different crops grow best in different times of the year. "
        "Kharif is the rainy monsoon season, and Rabi is the cooler winter season."
    ),
)

planning_year = st.sidebar.slider(
    "3. Planning Year",
    min_value=1997,
    max_value=2025,
    value=2020,
    step=1,
    help=(
        "The dataset runs from 1997 to 2020. You can still test years up to 2025 — "
        "we reuse 2020's typical fertilizer rate for future years."
    ),
)
if planning_year > 2020:
    st.sidebar.caption(
        "ℹ️ Historical records end in 2020. For 2021–2025, the AI uses past patterns "
        "and 2020's typical national fertilizer rate."
    )
else:
    st.sidebar.caption("ℹ️ 2020 is the latest year in the historical dataset.")

total_land_ha = st.sidebar.number_input(
    "4. Total Land Size (hectares)",
    min_value=0.5,
    max_value=100000.0,
    value=100.0,
    step=10.0,
    help="1 hectare = 10,000 square meters — about the size of 1.5 football/soccer fields.",
)
st.sidebar.caption("💡 1 hectare is about 1.5 football/soccer fields (2.5 acres).")

default_fert_per_ha = get_year_fertilizer_intensity(df, year=planning_year)
suggested_fert_budget = round(float(total_land_ha) * float(default_fert_per_ha), 0)

# Keep a friendly starting fertilizer budget matched to the initial farm size,
# and offer a one-click sync button whenever the user adjusts land/year.
if "fertilizer_budget_kg" not in st.session_state:
    st.session_state["fertilizer_budget_kg"] = float(suggested_fert_budget)

fertilizer_budget_kg = st.sidebar.number_input(
    "5. Total Fertilizer Budget (kg)",
    min_value=0.0,
    max_value=50000000.0,
    step=500.0,
    key="fertilizer_budget_kg",
    help=(
        "Total kilograms of fertilizer you have for the whole farm. "
        f"In {min(planning_year, 2020)}, the dataset's typical rate is about "
        f"{default_fert_per_ha:.1f} kg per hectare."
    ),
)
if abs(fertilizer_budget_kg - suggested_fert_budget) > 50.0:
    if st.sidebar.button(
        f"Match budget to typical rate ({suggested_fert_budget:,.0f} kg)",
        help=(
            f"Sets your fertilizer budget to {total_land_ha:,.1f} ha × "
            f"{default_fert_per_ha:.1f} kg/ha."
        ),
    ):
        st.session_state["fertilizer_budget_kg"] = float(suggested_fert_budget)
        st.rerun()
else:
    st.sidebar.caption(
        f"💡 Based on ~{default_fert_per_ha:.1f} kg/ha (typical dataset rate for {min(planning_year, 2020)})."
    )

rainfall_tier = st.sidebar.radio(
    "6. Rainfall Scenario",
    options=list(RAINFALL_TIERS.keys()),
    index=list(RAINFALL_TIERS.keys()).index(DEFAULT_RAINFALL_TIER),
    help="Pick whether you want to plan for a drier, typical, or wetter year than usual.",
)
rain_info = get_rainfall_info(
    thresholds_df,
    state=selected_state,
    season=selected_season,
    tier=rainfall_tier,
)
st.sidebar.info(
    f"🌧️ **Estimated Rainfall:** {rain_info['rainfall_mm']:.0f} mm/year\n\n"
    f"{RAINFALL_TIERS[rainfall_tier]['description']}\n\n"
    f"Past range here: Dry **{rain_info['p25']:.0f}** | Normal **{rain_info['p50']:.0f}** | "
    f"Wet **{rain_info['p75']:.0f}** mm"
)

preset_name = st.sidebar.selectbox(
    "7. Planning Style",
    options=list(OPTIMIZER_PRESETS.keys()),
    index=list(OPTIMIZER_PRESETS.keys()).index(DEFAULT_PRESET),
    help="Choose whether to spread risk across multiple crops or chase maximum total harvest.",
)
st.sidebar.caption(OPTIMIZER_PRESETS[preset_name]["description"])

include_coconut = st.sidebar.checkbox(
    "Include Coconut (Warning: counted in nuts, not tonnes)",
    value=False,
    help=(
        "Leave this OFF for fair crop comparisons. In this dataset, Coconut yields "
        "are recorded in individual nuts per hectare (thousands), while other crops "
        "are recorded in tonnes per hectare."
    ),
)

# Compute candidate crops early so Advanced Options can show per-crop fertilizer editor.
candidate_crops_df = get_candidate_crops(
    df,
    state=selected_state,
    season=selected_season,
    include_coconut=include_coconut,
)

is_dry_selected = "dry" in rainfall_tier.lower()
preset_default_max = float(
    OPTIMIZER_PRESETS[preset_name]["dry_year_max_crop_share"]
    if is_dry_selected
    else OPTIMIZER_PRESETS[preset_name]["default_max_crop_share"]
)

fert_overrides: dict[str, float] = {}
with st.sidebar.expander("⚙️ Advanced Options (Optional)"):
    st.caption(
        "Leave these as they are unless you want to test stricter limits or "
        "custom fertilizer needs for specific crops."
    )
    use_custom_max_share = st.checkbox(
        "Customize max land share per crop",
        value=False,
        help="When off, the app automatically uses your Planning Style's recommended cap.",
    )
    if use_custom_max_share:
        max_crop_share_pct = st.slider(
            "Max share of land per crop (%)",
            min_value=5,
            max_value=100,
            value=int(round(preset_default_max * 100)),
            step=5,
            help="Stops any single crop from taking over too much of your farm.",
        )
        max_crop_share_arg: float | None = max_crop_share_pct / 100.0
    else:
        st.caption(
            f"Using preset default cap: **{preset_default_max * 100:.0f}%** max per crop."
        )
        max_crop_share_arg = None

    min_crop_share_pct = st.slider(
        "Min share of land per crop (%)",
        min_value=0,
        max_value=50,
        value=0,
        step=5,
        help=(
            "Keep at 0% to let the planner skip weaker crops. Raising this forces "
            "every listed crop to get at least that percentage of your land."
        ),
    )
    min_crop_share_arg = min_crop_share_pct / 100.0

    st.markdown("**Custom Fertilizer per Crop (optional)**")
    st.caption(
        "Note: In this historical dataset, every crop in the same year shares **one national "
        "fertilizer-per-hectare number**. Fill in the 'Custom kg/ha' column below if you want "
        "to test crops that need more or less fertilizer."
    )
    if not candidate_crops_df.empty:
        editor_base = pd.DataFrame(
            {
                "Crop": candidate_crops_df["Crop"].tolist(),
                "Default kg/ha": [round(default_fert_per_ha, 1)] * len(candidate_crops_df),
                "Custom kg/ha": [None] * len(candidate_crops_df),
            }
        )
        edited_fert = st.data_editor(
            editor_base,
            hide_index=True,
            disabled=["Crop", "Default kg/ha"],
            column_config={
                "Crop": st.column_config.TextColumn("Crop"),
                "Default kg/ha": st.column_config.NumberColumn(
                    "Default kg/ha", format="%.1f"
                ),
                "Custom kg/ha": st.column_config.NumberColumn(
                    "Custom kg/ha",
                    min_value=0.0,
                    max_value=5000.0,
                    step=10.0,
                    format="%.1f",
                    help="Leave blank to use the default yearly rate.",
                ),
            },
            key=f"fert_editor_{selected_state}_{selected_season}_{include_coconut}",
        )
        for _, row in edited_fert.iterrows():
            custom_val = row["Custom kg/ha"]
            if pd.notna(custom_val):
                fert_overrides[str(row["Crop"])] = float(custom_val)
    else:
        st.caption("No eligible crops for this combination to override.")

# ---------------------------------------------------------------------------
# Pre-compute AI predictions & optimizer result shared across Tabs 2, 3, 4
# ---------------------------------------------------------------------------
if not candidate_crops_df.empty:
    pred_df = predict_crop_yields(
        model=model,
        candidate_crops=candidate_crops_df["Crop"].tolist(),
        state=selected_state,
        season=selected_season,
        year=planning_year,
        rainfall_mm=rain_info["rainfall_mm"],
        fert_per_ha=default_fert_per_ha,
    )
    explorer_df = candidate_crops_df.merge(pred_df, on="Crop", how="left")
    explorer_df["predicted_yield"] = explorer_df["predicted_yield"].round(3)
    explorer_df["is_coconut"] = explorer_df["Crop"].isin(EXCLUDED_DEFAULT_CROPS)
else:
    explorer_df = pd.DataFrame(
        columns=[
            "Crop",
            "avg_yield",
            "predicted_yield",
            "median_rainfall_mm",
            "avg_area_ha",
            "years_observed",
            "reliability_note",
            "is_coconut",
        ]
    )

opt_result = optimize_crop_plan(
    crop_yields_df=explorer_df,
    total_land_ha=float(total_land_ha),
    fertilizer_budget_kg=float(fertilizer_budget_kg),
    default_fert_per_ha=float(default_fert_per_ha),
    fert_overrides=fert_overrides or None,
    preset=preset_name,
    max_crop_share=max_crop_share_arg,
    min_crop_share=min_crop_share_arg,
    include_coconut=include_coconut,
    rainfall_tier=rainfall_tier,
)

baseline_plan_df = get_historical_baseline_plan(
    df=df,
    state=selected_state,
    season=selected_season,
    total_land_ha=float(total_land_ha),
    include_coconut=include_coconut,
)

comparison_result = compare_plans(
    optimized_result=opt_result,
    baseline_df=baseline_plan_df,
    default_fert_per_ha=float(default_fert_per_ha),
    fert_overrides=fert_overrides or None,
)

# ---------------------------------------------------------------------------
# 5 Top-Level Tabs
# ---------------------------------------------------------------------------
tab_overview, tab_explorer, tab_optimizer, tab_compare, tab_model = st.tabs(
    [
        "🏠 Overview & Data Health",
        "📈 Yield Explorer",
        "🧮 Resource Optimizer",
        "⚖️ Historical Comparison",
        "🤖 Model & Limitations",
    ]
)

# ===========================================================================
# TAB 1: OVERVIEW & DATA HEALTH
# ===========================================================================
with tab_overview:
    st.subheader("Welcome! How to use this app in 3 simple steps")
    render_badges(["From Data"])

    step_cols = st.columns(3)
    with step_cols[0]:
        st.markdown(
            """
            <div class="soft-card">
                <h4><span class="step-number">1</span>Pick your place &amp; season</h4>
                <p>Use the menu on the left to choose an Indian state, a growing season
                (like monsoon <b>Kharif</b> or winter <b>Rabi</b>), and a rainfall year
                (Dry, Normal, or Wet).</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with step_cols[1]:
        st.markdown(
            """
            <div class="soft-card">
                <h4><span class="step-number">2</span>Explore past &amp; expected yields</h4>
                <p>Open <b>Yield Explorer</b> to see how crops performed over time and how
                our AI estimates expected harvest per hectare for your chosen year.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with step_cols[2]:
        st.markdown(
            """
            <div class="soft-card">
                <h4><span class="step-number">3</span>Get a simple land plan</h4>
                <p>Open <b>Resource Optimizer</b> to see how to split your hectares across
                crops, then compare that plan to history in <b>Historical Comparison</b>.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Dataset at a Glance")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Historical Records",
        f"{data_summary['row_count']:,}",
        help="Each row represents one crop grown in one Indian state during one season and year.",
    )
    m2.metric(
        "Years Covered",
        f"{data_summary['year_min']}–{data_summary['year_max']}",
        help="24 years of records. We train the AI on 1997–2016 and test it on newer years (2017–2020).",
    )
    m3.metric(
        "States Included",
        f"{data_summary['unique_states_count']}",
        help="Number of Indian states and union territories represented in the dataset.",
    )
    m4.metric(
        "Crops Tracked",
        f"{data_summary['unique_crops_count']}",
        help="Total distinct crops recorded, including Coconut (turned off by default).",
    )

    st.markdown("### Things to Know About This Dataset")
    st.caption(
        "Real-world data always has quirks. Instead of hiding or deleting unusual rows, "
        "this app flags them clearly in plain English."
    )
    quirks = data_summary["data_quirks"]
    q1, q2 = st.columns(2)
    with q1:
        st.markdown(
            f"""
            <div class="soft-card">
                <h4>🥥 Coconut is counted in nuts, not tonnes</h4>
                <p>There are <b>{quirks['coconut_stats']['row_count']:,} Coconut rows</b> with a
                typical yield of <b>{quirks['coconut_stats']['median_yield']:,.0f} nuts per hectare</b>.
                Other crops are counted in <b>tonnes per hectare</b> (usually under 100). Mixing them
                would distort totals, so Coconut is turned off by default.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with q2:
        fert_check = quirks["constant_fert_per_year_check"]
        st.markdown(
            f"""
            <div class="soft-card">
                <h4>🧪 Same fertilizer per hectare across a year</h4>
                <p>Inside any single year, fertilizer per hectare is practically identical for every
                crop and state (in {fert_check['latest_year']}, about
                <b>{fert_check['latest_year_fert_kg_per_ha']:.1f} kg/ha</b>). It acts like a yearly
                national average — you can enter custom per-crop rates in <i>Advanced Options</i>.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    q3, q4 = st.columns(2)
    with q3:
        st.markdown(
            f"""
            <div class="soft-card">
                <h4>0️⃣ {quirks['zero_yield_count']:,} zero-yield rows flagged</h4>
                <p>These records show a yield of <b>0</b> (for example, failed harvests or tiny
                output rounded down). We keep them in the dataset so averages remain honest.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with q4:
        st.markdown(
            f"""
            <div class="soft-card">
                <h4>🔍 {quirks['yield_mismatch_count']:,} rows where Yield ≠ Production ÷ Area</h4>
                <p>In these rows, the reported yield differs from <i>Production ÷ Area</i> by more
                than 1.0 unit — usually due to state-level averaging across districts or Coconut's
                different counting unit.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Most Recorded Crops & States")
    c_left, c_right = st.columns(2)
    with c_left:
        top_crops = pd.DataFrame(
            list(data_summary["top_crops_by_records_excluding_coconut"].items()),
            columns=["Crop", "Records"],
        ).sort_values("Records", ascending=True)
        fig_crops = px.bar(
            top_crops,
            x="Records",
            y="Crop",
            orientation="h",
            title="Top 10 Most Recorded Crops (excluding Coconut)",
            color_discrete_sequence=["#2E7D32"],
            labels={"Records": "Number of historical records", "Crop": ""},
        )
        st.plotly_chart(apply_chart_theme(fig_crops, 360), width="stretch")

    with c_right:
        top_states = pd.DataFrame(
            list(data_summary["top_states_by_records"].items()),
            columns=["State", "Records"],
        ).sort_values("Records", ascending=True)
        fig_states = px.bar(
            top_states,
            x="Records",
            y="State",
            orientation="h",
            title="Top 10 States by Number of Records",
            color_discrete_sequence=["#558B2F"],
            labels={"Records": "Number of historical records", "State": ""},
        )
        st.plotly_chart(apply_chart_theme(fig_states, 360), width="stretch")

    with st.expander("📖 Beginner's Glossary — Everyday definitions of key terms"):
        glossary_cols = st.columns(2)
        items = list(GLOSSARY.items())
        for idx, (term, definition) in enumerate(items):
            with glossary_cols[idx % 2]:
                st.markdown(f"**{term}:** {definition}")

# ===========================================================================
# TAB 2: YIELD EXPLORER
# ===========================================================================
with tab_explorer:
    friendly_season = SEASON_LABELS.get(selected_season, selected_season)
    st.subheader(f"Yield Explorer: {selected_state} — {friendly_season}")
    render_badges(["From Data", "AI Estimate", "Your Input"])

    st.markdown(
        f"""
        <div class="summary-banner">
            Showing historical harvests for <b>{selected_state}</b> during <b>{friendly_season}</b>,
            plus AI yield estimates for <b>{planning_year}</b> under a
            <b>{RAINFALL_TIERS[rainfall_tier]['short_label']}</b>
            (<b>{rain_info['rainfall_mm']:.0f} mm</b> of rain per year).
        </div>
        """,
        unsafe_allow_html=True,
    )

    hist_subset = df.loc[
        (df["State"] == selected_state) & (df["Season"] == selected_season)
    ].copy()
    if not include_coconut:
        hist_subset = hist_subset.loc[~hist_subset["is_coconut"]].copy()

    if hist_subset.empty or explorer_df.empty:
        st.warning(
            "There are no matching crop records for this state and season with your current "
            "filters. Try turning on 'Include Coconut' or picking a different season."
        )
    else:
        available_crops = explorer_df["Crop"].tolist()
        default_chart_crops = available_crops[: min(5, len(available_crops))]
        chosen_chart_crops = st.multiselect(
            "Pick crops to display in the historical charts below:",
            options=available_crops,
            default=default_chart_crops,
            help="Selecting fewer crops makes the trend lines easier to read.",
        )

        if chosen_chart_crops:
            plot_hist = hist_subset.loc[hist_subset["Crop"].isin(chosen_chart_crops)].copy()
            yearly_trend = (
                plot_hist.groupby(["Crop_Year", "Crop"], as_index=False)["Yield"].mean()
            )

            col_trend, col_rain = st.columns(2)
            with col_trend:
                fig_trend = px.line(
                    yearly_trend,
                    x="Crop_Year",
                    y="Yield",
                    color="Crop",
                    markers=True,
                    title="Past Harvest Yield Over Time (From Data)",
                    color_discrete_sequence=CHART_COLORS,
                    labels={
                        "Crop_Year": "Year",
                        "Yield": (
                            "Yield (mixed units)"
                            if include_coconut and plot_hist["is_coconut"].any()
                            else "Yield (tonnes per hectare)"
                        ),
                    },
                )
                fig_trend.add_vline(
                    x=planning_year,
                    line_dash="dot",
                    line_color="#555555",
                    annotation_text=f"Year {planning_year}",
                    annotation_position="top left",
                )
                st.plotly_chart(apply_chart_theme(fig_trend, 400), width="stretch")

            with col_rain:
                fig_scatter = px.scatter(
                    plot_hist,
                    x="Annual_Rainfall",
                    y="Yield",
                    color="Crop",
                    hover_data=["Crop_Year"],
                    title="Rainfall vs. Past Yield (From Data)",
                    color_discrete_sequence=CHART_COLORS,
                    labels={
                        "Annual_Rainfall": "Annual Rainfall (mm)",
                        "Yield": (
                            "Yield (mixed units)"
                            if include_coconut and plot_hist["is_coconut"].any()
                            else "Yield (tonnes per hectare)"
                        ),
                    },
                )
                fig_scatter.add_vline(
                    x=rain_info["rainfall_mm"],
                    line_dash="dash",
                    line_color="#1565C0",
                    annotation_text=f"{RAINFALL_TIERS[rainfall_tier]['short_label']}: {rain_info['rainfall_mm']:.0f} mm",
                    annotation_position="top right",
                )
                st.plotly_chart(apply_chart_theme(fig_scatter, 400), width="stretch")
        else:
            st.info("Select at least one crop above to display the trend and rainfall charts.")

        st.markdown("### All Crops Grown Here: Past Average vs. AI Estimate")
        st.caption(
            "Compare each crop's historical average (**From Data**) with the AI model's forecast "
            "for your chosen year and rainfall scenario (**AI Estimate**)."
        )

        display_explorer = explorer_df[
            [
                "Crop",
                "avg_yield",
                "predicted_yield",
                "years_observed",
                "median_rainfall_mm",
                "reliability_note",
            ]
        ].copy()
        display_explorer = display_explorer.rename(
            columns={
                "avg_yield": "Historical Avg Yield [From Data]",
                "predicted_yield": f"AI Forecast Yield ({planning_year}) [AI Estimate]",
                "years_observed": "Years Recorded",
                "median_rainfall_mm": "Typical Rain (mm)",
                "reliability_note": "Data Reliability",
            }
        )
        st.dataframe(
            display_explorer,
            hide_index=True,
            width="stretch",
            column_config={
                "Historical Avg Yield [From Data]": st.column_config.NumberColumn(format="%.2f"),
                f"AI Forecast Yield ({planning_year}) [AI Estimate]": st.column_config.NumberColumn(
                    format="%.2f"
                ),
                "Typical Rain (mm)": st.column_config.NumberColumn(format="%.0f"),
            },
        )

        st.caption(
            "💡 **What is Yield?** It is how much crop you harvest from 1 hectare of land "
            "(about 1.5 football fields), usually measured in **tonnes per hectare** "
            "(except Coconut, counted in individual nuts)."
        )

# ===========================================================================
# TAB 3: RESOURCE OPTIMIZER
# ===========================================================================
with tab_optimizer:
    st.subheader("Suggested Crop Plan for Your Farm")
    render_badges(["From Data", "AI Estimate", "Your Input", "Project Assumption"])

    has_coco_in_alloc = (
        bool(opt_result.allocation_df["is_coconut"].any())
        if not opt_result.allocation_df.empty and "is_coconut" in opt_result.allocation_df.columns
        else False
    )
    unit_text = harvest_unit_label(include_coconut, has_coco_in_alloc)

    if opt_result.status != "Optimal":
        if opt_result.status == "Empty":
            st.warning(f"⚠️ **No crops to plan with:** {opt_result.message}")
        else:
            st.error(f"🛑 **Could not build a valid plan ({opt_result.status}):** {opt_result.message}")

        if opt_result.suggestions:
            st.markdown("#### Easy ways to fix this:")
            for tip in opt_result.suggestions:
                st.markdown(f"- {tip}")
        if opt_result.warnings:
            with st.expander("See notes about your current settings"):
                for w in opt_result.warnings:
                    st.write(f"- {w}")
    else:
        # Big plain-English recommendation summary
        st.markdown(
            f"""
            <div class="summary-banner">
                <b>📋 Plain-English Recommendation:</b><br/>
                {opt_result.message}
            </div>
            """,
            unsafe_allow_html=True,
        )

        # KPI cards
        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "Land Used",
            f"{opt_result.total_land_used_ha:,.1f} / {opt_result.total_land_budget_ha:,.1f} ha",
            f"{opt_result.land_used_pct:.1f}% of farm",
        )
        k2.metric(
            "Fertilizer Used",
            f"{opt_result.total_fertilizer_used_kg:,.0f} / {opt_result.total_fertilizer_budget_kg:,.0f} kg",
            f"{opt_result.fertilizer_used_pct:.1f}% of budget",
        )
        k3.metric(
            "Estimated Total Harvest",
            f"{opt_result.total_estimated_production:,.1f}",
            unit_text,
            delta_color="off",
        )
        k4.metric(
            "Crops Selected",
            f"{opt_result.crops_selected_count}",
            f"Style: {opt_result.preset}",
            delta_color="off",
        )

        # Friendly progress bars
        p1, p2 = st.columns(2)
        with p1:
            st.write(f"**Land Budget Used:** {opt_result.land_used_pct:.1f}%")
            st.progress(min(1.0, max(0.0, opt_result.land_used_pct / 100.0)))
        with p2:
            st.write(f"**Fertilizer Budget Used:** {opt_result.fertilizer_used_pct:.1f}%")
            st.progress(min(1.0, max(0.0, opt_result.fertilizer_used_pct / 100.0)))

        # Charts for planted crops
        planted_df = opt_result.allocation_df.loc[
            opt_result.allocation_df["allocated_ha"] > 0
        ].copy()

        if not planted_df.empty:
            ch_left, ch_right = st.columns(2)
            with ch_left:
                bar_df = planted_df.sort_values("allocated_ha", ascending=True)
                fig_alloc = px.bar(
                    bar_df,
                    x="allocated_ha",
                    y="Crop",
                    orientation="h",
                    text="land_share_pct",
                    title="Recommended Hectares per Crop",
                    color="Crop",
                    color_discrete_sequence=CHART_COLORS,
                    labels={"allocated_ha": "Land Allocated (hectares)", "Crop": ""},
                )
                fig_alloc.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                fig_alloc.update_layout(showlegend=False)
                st.plotly_chart(apply_chart_theme(fig_alloc, 370), width="stretch")

            with ch_right:
                fig_donut = px.pie(
                    planted_df,
                    names="Crop",
                    values="allocated_ha",
                    hole=0.45,
                    title="Share of Your Land by Crop",
                    color_discrete_sequence=CHART_COLORS,
                )
                fig_donut.update_traces(textposition="inside", textinfo="percent+label")
                st.plotly_chart(apply_chart_theme(fig_donut, 370), width="stretch")
        else:
            st.info(
                "No hectares were planted with your current limits. Check the notes and suggestions below."
            )

        # Full allocation table
        st.markdown("### Full Crop-by-Crop Breakdown")
        table_df = opt_result.allocation_df[
            [
                "Crop",
                "allocated_ha",
                "land_share_pct",
                "predicted_yield",
                "estimated_production",
                "fert_per_ha_used",
                "fertilizer_used_kg",
                "is_fert_override",
            ]
        ].rename(
            columns={
                "allocated_ha": "Land (ha)",
                "land_share_pct": "Share of Farm (%)",
                "predicted_yield": "AI Yield per ha",
                "estimated_production": f"Est. Harvest ({unit_text})",
                "fert_per_ha_used": "Fertilizer Rate (kg/ha)",
                "fertilizer_used_kg": "Total Fertilizer (kg)",
                "is_fert_override": "Custom Rate?",
            }
        )
        st.dataframe(
            table_df,
            hide_index=True,
            width="stretch",
            column_config={
                "Land (ha)": st.column_config.NumberColumn(format="%.2f"),
                "Share of Farm (%)": st.column_config.NumberColumn(format="%.1f%%"),
                "AI Yield per ha": st.column_config.NumberColumn(format="%.2f"),
                f"Est. Harvest ({unit_text})": st.column_config.NumberColumn(format="%.2f"),
                "Fertilizer Rate (kg/ha)": st.column_config.NumberColumn(format="%.1f"),
                "Total Fertilizer (kg)": st.column_config.NumberColumn(format="%.0f"),
            },
        )

        # Warnings & suggestions
        if opt_result.suggestions:
            st.info(
                "**💡 Suggestions to improve or adjust this plan:**\n"
                + "\n".join(f"- {s}" for s in opt_result.suggestions)
            )
        if opt_result.warnings:
            with st.expander(f"ℹ️ Important notes & assumptions ({len(opt_result.warnings)})"):
                for w in opt_result.warnings:
                    st.markdown(f"- {w}")

        # Optional beginner math explainer
        with st.expander("🧮 How the math works (optional)"):
            st.markdown(
                f"""
                Behind the scenes, this app uses a classic planning method called **Linear Programming**
                (solved here with **{opt_result.solver_used or 'PuLP / SciPy'}**). You can think of it
                like packing a suitcase to fit the most value inside your weight limit:

                1. **Goal:** Get the highest total estimated harvest across all your crops.
                2. **Land Rule:** Total hectares planted cannot be more than **{opt_result.total_land_budget_ha:,.1f} ha**.
                3. **Fertilizer Rule:** Total fertilizer used cannot be more than **{opt_result.total_fertilizer_budget_kg:,.0f} kg**.
                4. **Diversity Rule:** No single crop can take more than **{opt_result.max_crop_share_used * 100:.0f}%**
                   of your land (and every crop must take at least **{opt_result.min_crop_share_used * 100:.0f}%**).

                *Remember:* This is a **decision-support estimate**, not a guarantee. Real farms also
                depend on irrigation water, soil health, pests, and market prices.
                """
            )

# ===========================================================================
# TAB 4: HISTORICAL COMPARISON
# ===========================================================================
with tab_compare:
    st.subheader("Our Suggested Plan vs. Historical State Land Split")
    render_badges(["From Data", "AI Estimate", "Your Input"])

    if not comparison_result.get("has_baseline"):
        st.warning(
            "No historical baseline mix is available for this exact state, season, and filter "
            "combination. Try another state or season in the left sidebar."
        )
    else:
        st.markdown(
            f"""
            <div class="summary-banner">
                <b>📊 Key Takeaway:</b> {comparison_result['takeaway']}
            </div>
            """,
            unsafe_allow_html=True,
        )

        opt_m = comparison_result["optimized"]
        base_m = comparison_result["baseline"]
        diff_m = comparison_result["diff"]

        d1, d2, d3, d4, d5 = st.columns(5)
        d1.metric(
            "Est. Harvest",
            f"{opt_m['estimated_production']:,.1f}",
            f"{diff_m['estimated_production']:+,.1f} ({diff_m['estimated_production_pct']:+.1f}%)",
            help="Our AI-based plan total compared with scaling past state crop shares to your farm size.",
        )
        d2.metric(
            "Land Used (ha)",
            f"{opt_m['land_used_ha']:,.1f}",
            f"{diff_m['land_used_ha']:+,.1f} ha",
        )
        d3.metric(
            "Fertilizer (kg)",
            f"{opt_m['fertilizer_used_kg']:,.0f}",
            f"{diff_m['fertilizer_used_kg']:+,.0f} kg",
        )
        d4.metric(
            "Crops Planted",
            f"{opt_m['crops_count']}",
            f"{diff_m['crops_count']:+d} vs history ({base_m['crops_count']})",
            delta_color="off",
        )
        d5.metric(
            "Biggest Single Crop",
            f"{opt_m['top_crop_share_pct']:.1f}%",
            f"{diff_m['top_crop_share_pct']:+.1f}% pts vs history ({base_m['top_crop_share_pct']:.1f}%)",
            delta_color="off",
        )

        # Build side-by-side comparison table
        opt_alloc_sub = opt_result.allocation_df[
            ["Crop", "allocated_ha", "land_share_pct"]
        ].rename(
            columns={
                "allocated_ha": "Suggested Plan (ha)",
                "land_share_pct": "Suggested Share (%)",
            }
        )
        base_sub = baseline_plan_df[["Crop", "allocated_ha", "share_pct"]].rename(
            columns={
                "allocated_ha": "Historical Mix (ha)",
                "share_pct": "Historical Share (%)",
            }
        )
        merged_cmp = pd.merge(opt_alloc_sub, base_sub, on="Crop", how="outer")
        for num_col in (
            "Suggested Plan (ha)",
            "Suggested Share (%)",
            "Historical Mix (ha)",
            "Historical Share (%)",
        ):
            merged_cmp[num_col] = pd.to_numeric(merged_cmp[num_col], errors="coerce").fillna(0.0)
        merged_cmp["Change (ha)"] = (
            merged_cmp["Suggested Plan (ha)"] - merged_cmp["Historical Mix (ha)"]
        ).round(2)
        merged_cmp = merged_cmp.sort_values(
            ["Suggested Plan (ha)", "Historical Mix (ha)"], ascending=[False, False]
        ).reset_index(drop=True)

        # Show top 12 crops in chart so labels stay clean and legible
        chart_cmp = merged_cmp.head(12).copy()
        melted_cmp = chart_cmp.melt(
            id_vars="Crop",
            value_vars=["Suggested Plan (ha)", "Historical Mix (ha)"],
            var_name="Plan",
            value_name="Hectares",
        )
        fig_cmp = px.bar(
            melted_cmp,
            x="Crop",
            y="Hectares",
            color="Plan",
            barmode="group",
            title=f"Land Split Comparison in {selected_state} ({selected_season}) — Top Crops",
            color_discrete_map={
                "Suggested Plan (ha)": "#2E7D32",
                "Historical Mix (ha)": "#90A4AE",
            },
            labels={"Hectares": "Hectares Allocated", "Crop": ""},
        )
        st.plotly_chart(apply_chart_theme(fig_cmp, 420), width="stretch")

        st.markdown("### Side-by-Side Table")
        st.caption(
            "The **Historical Mix** divides your farm in the exact same proportions recorded "
            "historically in this state and season."
        )
        st.dataframe(
            merged_cmp,
            hide_index=True,
            width="stretch",
            column_config={
                "Suggested Plan (ha)": st.column_config.NumberColumn(format="%.2f"),
                "Suggested Share (%)": st.column_config.NumberColumn(format="%.1f%%"),
                "Historical Mix (ha)": st.column_config.NumberColumn(format="%.2f"),
                "Historical Share (%)": st.column_config.NumberColumn(format="%.1f%%"),
                "Change (ha)": st.column_config.NumberColumn(format="%+.2f"),
            },
        )

# ===========================================================================
# TAB 5: MODEL & LIMITATIONS
# ===========================================================================
with tab_model:
    st.subheader("How Our AI Predicts Yields — And What It Cannot Do")
    render_badges(["From Data", "AI Estimate", "Project Assumption"])

    selected_model_name = metrics["selected_model"]
    st.markdown(
        f"""
        <div class="summary-banner">
            <b>🏆 Selected AI Model: {selected_model_name}</b>
            (file size: {metrics['model_file_size_mb']:.2f} MB)<br/>
            We trained all 3 models on older years (<b>{metrics['train_split']['years']}</b>,
            {metrics['train_split']['row_count']:,} rows) and tested them on newer unseen years
            (<b>{metrics['test_split']['years']}</b>, {metrics['test_split']['row_count']:,} rows)
            so we measure how well they predict the future — not just how well they memorize the past.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.info(f"**Why we chose {selected_model_name}:** {metrics['selection_reason']}")

    # Prepare comparison DataFrame
    comp_rows = []
    for entry in metrics["comparison"]:
        comp_rows.append(
            {
                "Model": friendly_model_label(entry["model_name"], selected_model_name),
                "Raw Name": entry["model_name"],
                "Description": entry["description"],
                "Fit Time (s)": entry["fit_time_seconds"],
                "Non-Coconut MAE": entry["non_coconut"]["MAE"],
                "Non-Coconut RMSE": entry["non_coconut"]["RMSE"],
                "Non-Coconut R²": entry["non_coconut"]["R2"],
                "All-Crop MAE": entry["all_crops"]["MAE"],
                "All-Crop RMSE": entry["all_crops"]["RMSE"],
                "All-Crop R²": entry["all_crops"]["R2"],
            }
        )
    comp_df = pd.DataFrame(comp_rows)

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        nc_melted = comp_df.melt(
            id_vars="Model",
            value_vars=["Non-Coconut MAE", "Non-Coconut RMSE"],
            var_name="Metric",
            value_name="Error (tonnes/ha)",
        )
        fig_nc = px.bar(
            nc_melted,
            x="Model",
            y="Error (tonnes/ha)",
            color="Metric",
            barmode="group",
            title="Regular Crops Only (Non-Coconut) — Lower Error Is Better",
            color_discrete_map={
                "Non-Coconut MAE": "#43A047",
                "Non-Coconut RMSE": "#1565C0",
            },
        )
        st.plotly_chart(apply_chart_theme(fig_nc, 360), width="stretch")

    with col_m2:
        all_melted = comp_df.melt(
            id_vars="Model",
            value_vars=["All-Crop MAE", "All-Crop RMSE"],
            var_name="Metric",
            value_name="Error (mixed units)",
        )
        fig_all = px.bar(
            all_melted,
            x="Model",
            y="Error (mixed units)",
            color="Metric",
            barmode="group",
            title="All Crops Mixed (includes Coconut nuts!) — Lower Is Better",
            color_discrete_map={
                "All-Crop MAE": "#8E24AA",
                "All-Crop RMSE": "#EF6C00",
            },
        )
        st.plotly_chart(apply_chart_theme(fig_all, 360), width="stretch")

    st.caption(
        "Notice how huge the right-hand chart's numbers look! That is because Coconut is counted in "
        "thousands of **nuts** per hectare instead of **tonnes** per hectare."
    )

    st.markdown("### Side-by-Side Model Scoreboard")
    display_comp = comp_df[
        [
            "Model",
            "Non-Coconut MAE",
            "Non-Coconut RMSE",
            "Non-Coconut R²",
            "All-Crop MAE",
            "All-Crop RMSE",
            "All-Crop R²",
            "Fit Time (s)",
        ]
    ]
    st.dataframe(
        display_comp,
        hide_index=True,
        width="stretch",
        column_config={
            "Non-Coconut MAE": st.column_config.NumberColumn(format="%.3f"),
            "Non-Coconut RMSE": st.column_config.NumberColumn(format="%.3f"),
            "Non-Coconut R²": st.column_config.NumberColumn(format="%.3f"),
            "All-Crop MAE": st.column_config.NumberColumn(format="%.2f"),
            "All-Crop RMSE": st.column_config.NumberColumn(format="%.2f"),
            "All-Crop R²": st.column_config.NumberColumn(format="%.3f"),
            "Fit Time (s)": st.column_config.NumberColumn(format="%.2f"),
        },
    )

    st.markdown("### What do MAE, RMSE, and R² mean in everyday English?")
    expl = metrics["metric_explanations"]
    e1, e2, e3 = st.columns(3)
    with e1:
        st.markdown(
            f"""
            <div class="soft-card">
                <h4>📏 MAE (Average Miss)</h4>
                <p>{expl['MAE']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with e2:
        st.markdown(
            f"""
            <div class="soft-card">
                <h4>⚖️ RMSE (Big-Mistake Penalty)</h4>
                <p>{expl['RMSE']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with e3:
        st.markdown(
            f"""
            <div class="soft-card">
                <h4>🎯 R² (Pattern Score)</h4>
                <p>{expl['R2']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    leakage = metrics["leakage_guard"]
    blocked_str = ", ".join(f"`{c}`" for c in leakage["blocked_columns"])
    st.success(
        f"✅ **No-Cheating Check Passed (Target Leakage Guard):** "
        f"{blocked_str} were strictly excluded from the AI inputs. "
        f"Because `Yield = Production ÷ Area`, giving the model those numbers would be cheating. "
        f"Inputs actually used: {', '.join(f'`{c}`' for c in metrics['feature_columns'])}."
    )

    st.markdown(
        """
        <div class="limitation-box">
            <h4>⚠️ What This App Can and Cannot Do</h4>
            <p><b>What it CAN do:</b> Summarize 24 years of historical Indian crop yields, compare
            past performance across states and seasons, estimate expected yields under Dry / Normal /
            Wet rainfall scenarios, and suggest transparent land-and-fertilizer crop splits.</p>
            <p><b>What it CANNOT do (missing from this dataset):</b></p>
            <ul>
                <li><b>Irrigation water supply &amp; groundwater limits:</b> It cannot tell you whether
                your well, canal, or reservoir has enough water for a thirsty crop.</li>
                <li><b>Soil nutrients (NPK) &amp; pH:</b> It does not know your specific field's soil
                nitrogen, phosphorus, potassium, or acidity.</li>
                <li><b>Crop prices, costs, or profits:</b> Recommendations optimize <i>estimated
                harvest amount</i>, not rupee/dollar profit — high-tonnage crops are not always the
                most profitable.</li>
                <li><b>Per-crop historical fertilizer amounts:</b> The dataset shares one national
                fertilizer-per-hectare figure per year, so custom overrides are user assumptions.</li>
                <li><b>Local weather shocks &amp; pests:</b> State-level annual rainfall hides local
                droughts, floods, heatwaves, and pest outbreaks.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
