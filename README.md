# 🌾 Agri-Decisions

**Agri-Decisions** is a friendly, beginner-ready web app that helps you explore Indian crop yields (1997–2020) and plan how to split farmland and fertilizer across crops.

You do **not** need a background in agriculture or coding to use it. Every screen uses plain English, simple choices (**Dry Year / Normal Year / Wet Year**), clear hover explanations, and small **data-trust badges** so you always know whether a number comes from historical data, an AI estimate, your own input, or a project assumption.

---

## 🚀 Quick Start (3 Simple Steps)

1. **Install the required packages** (one time):
   ```bash
   python -m pip install -r requirements.txt
   ```
2. **Start the web app**:
   ```bash
   python -m streamlit run app.py
   ```
3. **Explore in your browser**: pick a **State**, **Season**, **Rainfall Scenario**, **Land Size**, and **Fertilizer Budget** in the sidebar — the charts and crop plan update automatically.

> **Tip:** The trained AI model (`models/yield_model.joblib`, ~3.1 MB) and data summary (`artifacts/data_summary.json`) are already included in this repository, so you can launch the app right away without retraining anything.

---

## 🧭 What the 5 Dashboard Tabs Do

| Tab | What You Can Do There |
| --- | --- |
| **🏠 Overview & Data Health** | See a quick welcome guide, dataset size (19,689 records across 30 states, 6 seasons, and 55 crops), and honest notes about unusual records (zero yields, yield mismatches, Coconut units, and yearly fertilizer averages). |
| **📈 Yield Explorer** | Compare historical crop yields vs. AI-predicted yields for your chosen state, season, and rainfall tier (Dry / Normal / Wet Year). Check how many years of history each crop has before trusting an average. |
| **🧮 Resource Optimizer** | Choose a planning style (**Balanced Portfolio**, **Max Production**, or **Dry-Year Safe**) to find how many hectares to plant for each crop within your land and fertilizer limits. Optionally enter custom per-crop fertilizer rates or download the plan as a CSV. |
| **⚖️ Historical Comparison** | Compare the optimizer's suggested crop mix side by side against a **Historical Baseline Plan** (how farmers actually split land in past records) with a plain-English takeaway. |
| **🤖 Model & Limitations** | Inspect the 3 models tested (**Median Yield Baseline**, **Random Forest Regressor**, **HistGradientBoosting Regressor**), see why **Random Forest Regressor** was selected, confirm target-leakage checks (`Production` and `Area` excluded), and review real-world limits. |

---

## ℹ️ Honest Data Notes & Limitations

Agri-Decisions is designed to be transparent about what the data **does** and **does not** know:

- **Coconut uses different units:** In the dataset, Coconut yield is recorded in **individual nuts per hectare**, while other crops are recorded in **tonnes per hectare**. Coconut is **excluded by default** so totals stay fair. You can turn it on with the sidebar toggle, and the app will show a clear mixed-unit warning.
- **Fertilizer per hectare is constant within each year:** In this historical file, every crop and state in the same year shares practically the same fertilizer-per-hectare number (for example, `193.61 kg/ha` in 2020). It acts like a yearly national average rather than a farm-by-farm fertilizer test. You can add custom per-crop fertilizer overrides in the optimizer to test more realistic trade-offs.
- **What is *not* in the dataset:** This project does **not** include **irrigation water volumes**, **groundwater levels**, **soil NPK nutrients**, **local market prices**, **crop-specific water requirements**, or **farming costs**.
- **Dry-Year Safe mode is a risk-spreading assumption:** Because crop-specific water needs are unavailable, **Dry-Year Safe** mode lowers the maximum land share per crop (30% by default, or 25% in a Dry Year) to avoid putting too much land into one crop.
- **No target leakage:** The AI model predicts yield strictly from `Crop`, `Crop_Year`, `Season`, `State`, `Annual_Rainfall`, and `fert_per_ha`. `Production` and `Area` are blocked because `Yield = Production / Area`.
- **Historical scope:** Models are trained on older years (**1997–2016**, 16,440 rows) and tested on newer years (**2017–2020**, 3,249 rows) to mimic real future forecasting. The winning **Random Forest Regressor** achieved a non-Coconut test **RMSE of 8.49** and **R² of 0.65** (MAE: 1.41).

---

## 📁 Project Folder Map

```text
Agri-Decisions/
├── app.py                        # Main 5-tab Streamlit web application
├── requirements.txt              # Python packages needed to run and deploy
├── runtime.txt                   # Python version for Streamlit Community Cloud (python-3.12)
├── .streamlit/config.toml        # Clean, warm agriculture theme settings
├── data/Crop_Data/crop_yield.csv # Historical Indian crop records (1997–2020)
├── artifacts/data_summary.json   # Precomputed dataset health summary
├── models/
│   ├── yield_model.joblib        # Saved winning Random Forest model (~3.1 MB)
│   └── metrics.json              # Model comparison metrics & plain-English notes
├── src/
│   ├── config.py                 # Shared paths, feature names, glossary, badges
│   ├── data.py                   # Data cleaning, quality flags, rainfall tiers, baseline plan
│   ├── model.py                  # Leakage guard, model loader, safe prediction helpers
│   ├── optimizer.py              # Linear-programming crop planner (PuLP + SciPy HiGHS fallback)
│   └── train.py                  # Re-runnable model training & comparison script
└── tests/
    ├── test_data.py              # Checks data cleaning, flags, splits, rainfall, baseline
    ├── test_model.py             # Checks leakage guard, model size, metrics, predictions
    └── test_optimizer.py         # Checks budgets, presets, overrides, edge cases, comparisons
```

---

## 🛠️ Helpful Local Commands

| Task | Command |
| --- | --- |
| Run the web app | `python -m streamlit run app.py` |
| Run all automated tests | `python -m pytest -v` |
| Rebuild `artifacts/data_summary.json` | `python -m src.data` |
| Retrain & re-evaluate the 3 models | `python -m src.train` |
| Run quick optimizer smoke checks | `python -m src.optimizer` |

> **Installing pytest (if needed):** `requirements.txt` stays lean for deployment. If you want to run tests locally and don't have pytest yet, run `python -m pip install pytest`.

---

## ☁️ Deploy to Streamlit Community Cloud (Free & Fast)

1. Push your code (including `models/`, `artifacts/`, and `data/`) to GitHub repository **`Pretty-Yadav/Agri-Decisions`** on branch **`main`**.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Click **Create app** (or **New app**).
4. Fill in these exact settings:
   - **Repository:** `Pretty-Yadav/Agri-Decisions`
   - **Branch:** `main`
   - **Main file path:** `app.py`
5. Click **Deploy!** — Streamlit Community Cloud reads `runtime.txt` (`python-3.12`) and `requirements.txt` automatically, and your live link will be ready in a couple of minutes.

---

## ✅ Quick Troubleshooting

- **`streamlit` is not recognized:** Run `python -m streamlit run app.py` instead of `streamlit run app.py`.
- **`pytest` is not recognized:** Install it with `python -m pip install pytest` and run `python -m pytest -v`.
- **No external PuLP solver installed:** No problem! The planner automatically solves the exact same linear program using SciPy's built-in **HiGHS** solver.
- **No plan found / infeasible warning:** Lower the **minimum land share per crop**, raise the **maximum land share per crop**, or increase your **fertilizer budget** using the plain-English suggestion shown in the app.
