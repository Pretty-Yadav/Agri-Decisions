# Agricultural Crop Planning & Resource Optimization
## Project Overview and Implementation Plan

## 1. Project Title

**Decision Intelligence for Agricultural Crop Planning & Resource Optimization**

## 2. Project Overview

Agricultural crop planning involves selecting suitable crops and distributing limited farming resources across them. Farmers must make decisions about how much land to allocate to each crop, how to manage fertilizer usage, and how rainfall conditions affect crop choices and expected production.

This project will develop a data-driven decision-support prototype for agricultural planning across India. It will use one dataset, **Crop Yield Data India (Mendeley Data, Version 2)**, to analyse historical crop production and resource-use patterns, predict crop yield, and formulate resource-allocation scenarios.

The project will focus on three resources:

1. **Land:** plan how a user-defined area can be distributed among selected crops.
2. **Fertilizer:** estimate and constrain fertilizer use using historical fertilizer intensity in the dataset.
3. **Water:** use annual rainfall as a rainfall-related planning indicator and construct transparent rainfall-budget scenarios.

The system will combine data analysis, a machine-learning model and an optimization model to produce an explainable crop-planning recommendation.

> **Scope note:** The selected dataset contains annual rainfall, but it does not provide crop-specific irrigation-water requirements, groundwater availability, or actual irrigation supply. Therefore, this project can support rainfall-aware planning and illustrative water-budget constraints; it cannot claim to calculate precise irrigation allocations or optimize groundwater extraction.

## 3. Dataset Selected

**Dataset name:** Crop Yield Data India – Stacked Ensemble Model for Accurate Crop Yield Prediction  
**Repository:** Mendeley Data, Version 2  
**Dataset link:** https://data.mendeley.com/datasets/ncw2vbcgnk/2  
**DOI:** https://doi.org/10.17632/ncw2vbcgnk.2  
**License:** CC BY 4.0 (confirm the terms shown on the downloaded version before redistribution).

The dataset is a historical, India-focused crop-yield dataset. Its documented coverage is 1997–2020 and includes 19,689 records, 10 columns, and 55 crop types. The published description reports coverage of 27 states and 3 Union Territories. Coverage should be checked in the downloaded file; the project must not claim that every current Indian state and Union Territory is represented unless verified.

### 3.1 Dataset columns and their use

| Column | Meaning | Use in this project |
|---|---|---|
| `Crop` | Crop name | Identify candidate crops and group historical observations |
| `Crop_Year` | Year of cultivation | Analyse trends and support time-aware validation |
| `Season` | Agricultural season | Restrict planning to the selected season |
| `State` | State or Union Territory | Filter and compare regional observations |
| `Area` | Cultivated area, reported in hectares | Analyse historical land use and derive land-allocation baselines |
| `Production` | Crop production | Evaluate historical output |
| `Annual_Rainfall` | Annual rainfall, reported in mm | Analyse rainfall conditions and build rainfall-aware scenarios |
| `Fertilizer` | Fertilizer usage, reported in kg in the dataset description | Estimate historical fertilizer intensity, subject to unit and aggregation checks |
| `Pesticide` | Pesticide usage | Optional descriptive analysis; outside the core optimization scope |
| `Yield` | Crop yield | Target variable for yield prediction and productivity comparison |

Before modelling, inspect the actual CSV headers, data types, units, missing values, duplicate rows, and whether fertilizer and production values are recorded at comparable row-level scales. Do not assume that the dataset's units or aggregation are consistent without checking its documentation.

## 4. Project Aim

To develop a decision-support system that uses historical Indian crop data to predict crop yield and explore land and fertilizer allocation plans, while accounting for rainfall conditions, so that users can compare alternative crop-planning decisions.

## 5. Project Objectives

- Analyse historical crop, state, season, area, production, rainfall, fertilizer and yield information.
- Identify crop-production and resource-use patterns across the states and seasons represented in the dataset.
- Estimate historical yield and fertilizer use per hectare where the underlying units and records permit valid calculations.
- Train a machine-learning model to predict crop yield from appropriate historical and environmental features.
- Formulate a resource-allocation optimization model for land and fertilizer, using user-provided resource limits.
- Include rainfall as a planning indicator and, if desired, as a clearly labelled scenario constraint.
- Present recommendations and comparisons through a simple dashboard.
- Clearly communicate data limitations and assumptions so that recommendations are not mistaken for verified agronomic prescriptions.

## 6. Proposed System Workflow

### Step 1: Dataset acquisition and inspection

- Download the Version 2 dataset from Mendeley Data.
- Identify the CSV file and inspect all ten columns.
- Verify column names, units, geographic coverage, crop names, seasons and year range.
- Check missing values, invalid values, duplicates and unusual observations.
- Record the dataset citation and license information.

### Step 2: Data preprocessing

- Handle missing values using documented, appropriate methods.
- Standardize state, crop and season labels.
- Convert numerical columns to suitable numeric types.
- Check that area is positive before calculating per-hectare measures.
- Investigate zero or implausible values in production, yield, rainfall and fertilizer.
- Avoid combining records with incompatible units or aggregation levels.
- Split training and test data in a way that avoids leakage, preferably using later years for testing where the data supports it.

### Step 3: Exploratory data analysis

Produce descriptive analysis such as:

- Crop-wise and season-wise historical area and production.
- State-wise crop distribution.
- Yield trends over time.
- Rainfall patterns by state, season and year.
- Fertilizer-use patterns by crop and region.
- Relationships between rainfall, fertilizer intensity and yield.

These analyses describe historical associations; they do not by themselves prove that a resource caused a change in yield.

### Step 4: Feature engineering

Where valid from the data, derive:

**Historical fertilizer intensity**

\[
F_i = \frac{\text{Fertilizer usage}_i}{\text{Area}_i}
\]

This represents historical fertilizer use per hectare, not necessarily the recommended or optimal dose.

**Historical yield check**

\[
Y_i = \frac{\text{Production}_i}{\text{Area}_i}
\]

Compare this calculated value with the provided `Yield` column. Investigate differences in units or definitions before deciding which value to use.

**Rainfall indicator**

Use `Annual_Rainfall` to classify or compare historical rainfall conditions. Do not treat total rainfall as fully available irrigation water.

### Step 5: Crop-yield prediction

- Train a Random Forest Regressor as an initial model.
- Potential input features: `Crop`, `Crop_Year`, `Season`, `State`, `Annual_Rainfall`, and fertilizer intensity, if validly derived.
- Target: `Yield`.
- Do **not** use `Production` or `Area` as predictors when predicting yield if yield is calculated from production divided by area. This would cause target leakage.
- Evaluate the model using MAE, RMSE and R-squared.
- Compare performance against a simple baseline.
- Use a time-aware or grouped validation strategy where possible, and document limitations caused by sparse state/crop combinations.

The model estimates yield under patterns represented in historical data. It should not be presented as a guarantee of future yield.

### Step 6: Resource optimization

Use a linear programming model, for example with Python PuLP.

Let:

- \(A_i\) = hectares allocated to crop \(i\)
- \(L_{\max}\) = total land budget entered by the user
- \(f_i\) = historical fertilizer intensity for crop \(i\), in compatible units per hectare
- \(F_{\max}\) = fertilizer budget entered by the user
- \(\hat{Y}_i\) = predicted yield per hectare for crop \(i\)

**Land constraint**

\[
\sum_i A_i \leq L_{\max}
\]

**Fertilizer constraint**

\[
\sum_i A_i f_i \leq F_{\max}
\]

**Non-negativity**

\[
A_i \geq 0
\]

A simple initial objective can maximize estimated total production:

\[
\max \sum_i A_i \hat{Y}_i
\]

This objective should be used only with explicit crop eligibility and any required diversification or minimum/maximum allocation constraints. Otherwise, the optimizer may allocate all land to one crop.

#### Water and rainfall treatment

The dataset's `Annual_Rainfall` field can be used to:

- Compare historical rainfall conditions for a selected state and season.
- Flag unusually low-rainfall planning scenarios using thresholds derived from the training data.
- Show rainfall context beside crop recommendations.
- Run sensitivity scenarios in which candidate crops are restricted or penalized under lower-rainfall conditions, provided the rule is clearly identified as a project assumption.

The dataset does not supply crop-specific water demand or usable water supply. Consequently, a defensible physical water constraint cannot be calculated from this dataset alone. If the project includes a user-entered water budget, it must be labelled as a scenario input and must not be presented as measured district water availability. The project should report water planning as rainfall-aware decision support, not precise irrigation optimization.

### Step 7: Decision-support dashboard

Build a basic dashboard using Streamlit.

Possible user inputs:

- State (chosen from the states present in the dataset)
- Season
- Planning year or historical reference period
- Total land budget (hectares)
- Fertilizer budget (with units matching the derived intensity)
- Rainfall scenario or rainfall category

Possible outputs:

- Candidate crops represented in the selected state/season data.
- Predicted yield estimates.
- Suggested land allocation by crop.
- Estimated fertilizer allocation by crop.
- Total land and fertilizer used versus their budgets.
- Historical rainfall context and scenario warnings.
- Comparison of the proposed plan with historical patterns.

The dashboard should identify which values come from the dataset, which are model predictions, and which are user-supplied assumptions.

## 7. Optimization Model: Proposed Formulation

For the initial prototype, maximize estimated total production subject to land and fertilizer budgets:

\[
\max Z = \sum_{i=1}^{n} A_i \hat{Y}_i
\]

Subject to:

\[
\sum_{i=1}^{n} A_i \leq L_{\max}
\]

\[
\sum_{i=1}^{n} A_i f_i \leq F_{\max}
\]

\[
A_i \geq 0
\]

Optional constraints may include:

- Minimum area for selected crops.
- Maximum area for a crop.
- A minimum number of crops to encourage diversification.
- Crop eligibility based on historical presence in the selected state and season.
- A rainfall-scenario eligibility rule, clearly labelled as an assumption rather than a learned water requirement.

**Important:** With only land and fertilizer constraints, maximizing production may favour one crop. Add reasonable diversification or crop-share constraints if the goal is to produce a practical mixed-crop plan. Do not claim profit maximization because the selected dataset does not provide crop prices or cultivation costs.

## 8. Tools and Technologies

| Task | Suggested tool |
|---|---|
| Data handling | Python, Pandas, NumPy |
| Data visualization | Matplotlib, Seaborn |
| Machine learning | Scikit-learn |
| Yield prediction | Random Forest Regressor |
| Optimization | PuLP |
| Dashboard | Streamlit |
| Development environment | Jupyter Notebook or VS Code |

## 9. Expected Project Outcomes

At completion, the project is expected to provide:

1. A cleaned and documented version of the selected dataset.
2. Exploratory analysis of crop production, land use, rainfall and fertilizer patterns.
3. A crop-yield prediction model with documented evaluation metrics.
4. A land-allocation optimization prototype.
5. A fertilizer-allocation optimization prototype based on historical fertilizer intensity.
6. Rainfall-aware crop-planning scenarios and clearly communicated water-data limitations.
7. A dashboard that displays candidate crops, predicted yield and resource-allocation scenarios.
8. A comparison between a historical/reference plan and the optimized plan.

## 10. Project Scope and Limitations

### Included

- India-wide analysis for the states and Union Territories represented in the selected dataset.
- Crop and season filtering.
- Historical land-use analysis.
- Crop-yield prediction.
- Land allocation under a user-defined land budget.
- Fertilizer allocation under a user-defined fertilizer budget.
- Rainfall-aware crop-planning scenarios.
- A simple decision-support dashboard.

### Not supported directly by the selected dataset

- Actual groundwater availability or extraction limits.
- Crop-specific irrigation-water requirements.
- Effective rainfall, runoff, evaporation or soil-water balance.
- Actual available fertilizer stock at a farm or district.
- Soil-specific N, P and K recommendations.
- Crop market prices, cultivation costs or profit maximization.
- Guaranteed agronomic recommendations for an individual farm.

These may be discussed as future enhancements, but they should not be represented as implemented dataset-backed capabilities.

## 11. Suggested Project Deliverables

- Original dataset and its citation.
- Data dictionary and preprocessing notebook.
- Exploratory data analysis notebook.
- Trained yield-prediction model and evaluation report.
- PuLP optimization code and sample scenarios.
- Streamlit dashboard.
- Final project report documenting assumptions, limitations and results.

## 12. Dataset Reference

Ramesh, V. and Kumaresan, P., **Crop Yield Data India – Stacked Ensemble Model for Accurate Crop Yield Prediction**, Mendeley Data, Version 2.

- Dataset page: https://data.mendeley.com/datasets/ncw2vbcgnk/2
- DOI: https://doi.org/10.17632/ncw2vbcgnk.2

## 13. Project Summary

This project proposes a single-dataset Decision Intelligence prototype for agricultural crop planning and resource optimization in India. Using historical crop, state, season, area, production, rainfall, fertilizer and yield data, the system will analyse agricultural patterns, predict crop yield, and explore how land and fertilizer budgets can be allocated across candidate crops.

Rainfall will be incorporated as a planning indicator to make recommendations sensitive to historical rainfall conditions. Because the selected dataset does not contain crop-specific irrigation requirements or measured available irrigation supply, the project will not claim precise water allocation. Instead, it will provide rainfall-aware planning scenarios and transparently identify the additional data required for full irrigation optimization.

The intended result is an understandable, manageable decision-support prototype that turns historical agricultural data into crop-planning and resource-allocation scenarios.
