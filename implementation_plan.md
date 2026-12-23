# Agri-Decisions — 3-Phase Swarm Implementation Plan

**Goal:** Build a beginner-friendly, data-driven agricultural crop planning and resource optimization dashboard using [crop_yield.csv](data/Crop_Data/crop_yield.csv) and deploy it to **Streamlit Community Cloud**.

**Target Repository:** `https://github.com/Pretty-Yadav/Agri-Decisions.git` (branch `main`)  
**Scope:** Strictly grounded in the single Mendeley Crop Yield Data India (v2) dataset (`19,689` rows, `1997–2020`, `55` crops, `30` states/UTs, `6` seasons). No unsupported claims about irrigation water supply, groundwater, soil NPK, or crop prices/profits.

---

## Key Data Findings & Agreed Design Decisions

1. **Coconut unit mismatch (`nuts/ha` vs `tonnes/ha`):** `Coconut` yield ranges up to `21,105` (median `8,466`) compared to `1.02` median for non-Coconut crops. It is **excluded from default tonnage optimization** (toggleable with a plain-English warning), and ML metrics are reported for **both all crops and non-Coconut crops**.
2. **Zero-yield / whitespace / aggregation quirks:** Strip trailing whitespace in `Crop` and `Season`; keep the `112` zero-production/zero-yield rows documented and flagged rather than silently dropped; document the `1,441` rows where `Yield` differs from `Production / Area` by `> 1`.
3. **Fertilizer per hectare is constant per year:** In `crop_yield.csv`, `Fertilizer / Area` is identical across all crops and states within each year (e.g., `95.17 kg/ha` in 1997, `98.80` in 1998). The app transparently explains this in plain English, uses the year's historical value as the default budget intensity, and provides **optional per-crop fertilizer overrides** so users can test realistic trade-offs.
4. **No target leakage:** `Production` and `Area` are never used as ML input features for predicting `Yield`.
5. **Simple, beginner-friendly language at all costs:** Every single word in the dashboard, tooltips, warnings, error messages, code comments, docstrings, and `README.md` must be plain, everyday English — no unexplained farming, ML, or math jargon (e.g., explain `Kharif`, `Rabi`, `hectares`, `tonnes/ha`, `R²`, and `LP` inline in simple terms, or put technical details behind an optional *"How this works"* expander). When in doubt, choose simpler, clearer, and more reliable over clever or complex.
6. **Streamlit Cloud fit:** Single-file `app.py` with 5 tabs and interactive Plotly charts; compact compressed `joblib` model (`< 20 MB`) committed to the repo for fast, low-RAM cold starts; pinned `requirements.txt`, `runtime.txt`, and `.streamlit/config.toml`.
7. **Heartbeat for long-running commands (`> 60s`):** Any command that might take more than 60 seconds (such as `pip install`, ML training/comparison in `src/train.py`, or large test/verification runs) must emit periodic progress heartbeats (e.g., step/timestamp status prints every 15–30 seconds) so execution stays responsive and keeps the cache fresh.
8. **Incremental git commits:** Commit each working feature, module, or fix separately with a clear, descriptive message (instead of one giant commit at the end). Every phase keeps a clean, working commit history on `main`, and we still pause before pushing to `origin/main`.

---

## Phase 1: Data Pipeline, ML Model & Optimizer Core

**Objective:** Build and validate the clean, modular Python backend in `src/` and generate the compact trained model + metrics artifacts in `models/`.

### Swarm Execution (Parallel Workers with Disjoint File Ownership)

| Worker | Owns | Deliverables |
|---|---|---|
| `data-eng` | `src/__init__.py`, `src/config.py`, `src/data.py`, `artifacts/data_summary.json` | - Load & clean `data/Crop_Data/crop_yield.csv` (strip whitespace, derive `fert_per_ha` and `calc_yield`, flag zero-yield rows & `Coconut`).<br>- Compute training-split rainfall thresholds per state/season mapped to **Dry Year** (`< p25`), **Normal Year** (`p25–p75`), **Wet Year** (`> p75`), with simple global fallback for sparse pairs.<br>- Define beginner-friendly display labels (season hints, unit labels, provenance tags) and the time-aware split (`1997–2016` train, `2017–2020` test).<br>- Export `artifacts/data_summary.json` for fast dashboard display. |
| `ml-eng` | `src/model.py`, `src/train.py`, `models/yield_model.joblib`, `models/metrics.json` | - Leakage-free feature pipeline (`Crop`, `Crop_Year`, `Season`, `State`, `Annual_Rainfall`, `fert_per_ha`) — strictly excluding `Production` and `Area`.<br>- Compare 3 models on the time-aware split (`1997–2016` → `2017–2020`): simple historical baseline, `RandomForestRegressor`, and `HistGradientBoostingRegressor`.<br>- Report `MAE`, `RMSE`, and `R²` for **all crops** and **non-Coconut crops** separately.<br>- Save the best compact model (`compress=3`, `< 20 MB`) to `models/yield_model.joblib` and full evaluation metadata to `models/metrics.json`. |
| `opt-eng` | `src/optimizer.py` | - PuLP linear programming optimizer maximizing estimated production `sum(A_i * Y_hat_i)` subject to land (`L_max`), fertilizer (`F_max`), and diversification constraints.<br>- 3 preset modes: **Balanced Portfolio** (max 40% share per crop, encourages variety), **Max Production** (unconstrained or user-capped), and **Dry-Year Safe** (transparently labelled conservative rainfall filter/warning).<br>- Default exclusion of `Coconut` (toggleable with warning), optional per-crop fertilizer override dict, infeasible-budget detection with plain-English fix suggestions, and historical-baseline comparison helper. |

### Shared Interface Contract
- `src/config.py` defines constants (`RAW_DATA_PATH`, `TRAIN_END_YEAR = 2016`, `EXCLUDED_DEFAULT_CROPS = ("Coconut",)`, `SEASON_LABELS`, `RAINFALL_TIERS`, `PROVENANCE_BADGES`).
- `src/data.py` runs first as the foundation; `ml-eng` and `opt-eng` consume its cleaned DataFrame and helper signatures directly.
- **Heartbeat rule:** `src/train.py` prints periodic progress/heartbeat lines during model fitting and evaluation (e.g., model start/finish, elapsed time) so commands potentially exceeding 60 seconds stay active and keep the cache fresh.
- **Plain-language rule:** User-facing messages, warning strings, and docstrings returned by `src/` modules must be written in simple, everyday English for someone completely new to agriculture.

### Phase 1 Exit Gate
- `python -m src.train` finishes cleanly, writes `models/yield_model.joblib` (`< 20 MB`) and `models/metrics.json`.
- Smoke check confirms `src/data.py`, `src/model.py`, and `src/optimizer.py` run end-to-end with no errors or target leakage.

---

## Phase 2: Beginner-Friendly Streamlit Dashboard

**Objective:** Build the interactive, single-file Streamlit dashboard (`app.py`) designed so a complete beginner in agriculture can immediately understand the data, predictions, and resource trade-offs.

### Swarm Execution

| Worker | Owns | Deliverables |
|---|---|---|
| `ui-eng` | `app.py`, `.streamlit/config.toml` | - Clean, responsive theme in `.streamlit/config.toml` (nature/agri palette, light background, legible typography).<br>- Cached loading (`@st.cache_data` for data/summaries, `@st.cache_resource` for `models/yield_model.joblib`).<br>- Sidebar controls with plain-English labels & help tooltips: State, Season (with plain-English hint), Planning Year, Land Size (hectares, with quick acre/football-field analogy), Fertilizer Budget, Rainfall Scenario (**Dry / Normal / Wet Year**), Preset Mode, optional Coconut toggle, and collapsible Advanced Controls (min/max crop share, per-crop fertilizer overrides).<br>- **5 Top-Level Tabs** using interactive Plotly charts:<br>  1. **Overview & Data Health** — Quick-start guide for beginners, dataset summary cards, data-quirk notes (`Coconut` units, year-constant fertilizer, zero-yield rows, `Production/Area` discrepancy), and top crops/states chart.<br>  2. **Yield Explorer** — Historical yield trends, rainfall vs. yield scatter, crop comparisons, and interactive prediction preview for the chosen state/season/year.<br>  3. **Resource Optimizer** — Plain-English recommendation summary, allocation bar/donut chart, crop-by-crop table with provenance badges (**From Data / AI Estimate / Your Input / Project Assumption**), budget usage gauges, and collapsible *"How the math works"* expander.<br>  4. **Historical Comparison** — Side-by-side Plotly comparison of **Recommended Plan vs. Historical State/Season Mix** (estimated output, land share, fertilizer use, diversity).<br>  5. **Model & Limitations** — Time-aware validation metrics (Baseline vs. Random Forest vs. HistGradientBoosting) for all crops and non-Coconut crops, feature transparency, and clear scope limits (no irrigation supply, groundwater, soil NPK, or prices/profits).<br>- Graceful empty/sparse state handling (never crashes if a state/season combination has few crops or an infeasible budget). |

### Phase 2 Exit Gate
- `streamlit run app.py --server.headless true` starts cleanly without exceptions, warnings, or missing assets.
- All 5 tabs render cleanly across multiple states, seasons, preset modes, Coconut toggle on/off, and Dry/Normal/Wet rainfall selections.

---

## Phase 3: Testing, Deployment Packaging & Verification

**Objective:** Verify correctness with automated tests, package cleanly for Streamlit Community Cloud, document everything clearly for beginners, and leave the repo committed locally ready to push to `origin/main`.

### Swarm Execution

| Worker | Owns | Deliverables |
|---|---|---|
| `qa-deploy` | `tests/test_data.py`, `tests/test_model.py`, `tests/test_optimizer.py`, `requirements.txt`, `runtime.txt`, `.gitignore`, `README.md` | - Pytest suite covering:<br>  - Whitespace cleaning, derived columns, zero-yield & Coconut flags, rainfall tier computation, time-aware split integrity.<br>  - Leakage guard (confirm `Production` & `Area` are absent from ML features), model load & prediction sanity, metrics JSON completeness.<br>  - LP budget constraints (`land <= L_max`, `fertilizer <= F_max`, non-negativity), diversification caps, Coconut default exclusion & toggle, per-crop fertilizer overrides, infeasible-budget handling, Dry-Year mode.<br>- `requirements.txt` with Streamlit Cloud-compatible versions (`streamlit`, `pandas`, `numpy`, `scikit-learn`, `pulp`, `plotly`, `joblib`).<br>- `runtime.txt` (`python-3.12`) and `.gitignore` (ignore `__pycache__/`, `.venv/`, `.pytest_cache/`, temporary files; keep `models/` and `artifacts/` tracked).<br>- Beginner-friendly `README.md` with project summary, data limitations, local run steps, and a step-by-step **Streamlit Community Cloud deployment checklist**.<br>- Run `pytest` + verify model size `< 20 MB` + verify headless Streamlit startup + commit the final tests/packaging changes locally on `main` (building on the incremental per-feature commits from Phases 1–2), and **pause to ask the user before pushing to `origin/main`**. |

### Phase 3 Exit Gate
- All `pytest` tests pass.
- `git status` is clean on `main` with all deliverables committed locally.
- Headless Streamlit health check succeeds and user receives the exact push command & Streamlit Community Cloud setup steps (repo: `Pretty-Yadav/Agri-Decisions`, branch: `main`, main file: `app.py`).

---

## Proposed Target Repository Structure

```text
Agri-Decisions/
├── .streamlit/
│   └── config.toml
├── artifacts/
│   └── data_summary.json
├── data/
│   └── Crop_Data/
│       └── crop_yield.csv
├── docs/
│   └── agricultural_crop_planning_resource_optimization.md
├── models/
│   ├── metrics.json
│   └── yield_model.joblib
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── model.py
│   ├── optimizer.py
│   └── train.py
├── tests/
│   ├── test_data.py
│   ├── test_model.py
│   └── test_optimizer.py
├── .gitignore
├── app.py
├── implementation_plan.md
├── README.md
├── requirements.txt
└── runtime.txt
```
