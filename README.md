# AEGIS

### Cybersecurity Financial Impact Intelligence

**An explainable machine learning research system for cybersecurity financial loss estimation.**

![Python](https://img.shields.io/badge/Python-3.12-C5A36A?style=flat-square)
![R](https://img.shields.io/badge/R-Data%20Analytics-C5A36A?style=flat-square)
![Tests](https://img.shields.io/badge/Tests-49%20Passed-success?style=flat-square)
![R2](https://img.shields.io/badge/Holdout%20R%C2%B2-0.8722-C5A36A?style=flat-square)
![Version](https://img.shields.io/badge/Version-1.0-C5A36A?style=flat-square)

---

## Overview

AEGIS is an end-to-end cybersecurity financial impact research system integrating large-scale statistical data analysis, comparative machine learning, explainable regression modelling, empirical uncertainty estimation and interactive financial impact analysis.

The project investigates whether cybersecurity financial losses can be predicted using incident metadata alone, compared with situations where ransom and operational downtime are already known.

Built upon a separate R-based cybersecurity data analytics pipeline, AEGIS transforms processed incident records into a controlled machine learning research environment and an interactive seven-module intelligence dashboard.

## System Highlights

| Component | Result |
|---|---:|
| Original dataset records | 592,765 |
| Cleaned integrated records | 592,258 |
| Matched ML observations | 361,837 |
| Machine learning algorithms | 7 |
| Comparative benchmark pipelines | 14 |
| Feature ablation configurations | 5 |
| Saved model artifacts | 17 |
| Analytical visualisations | 23 |
| Analytical reports | 22 |
| Dashboard modules | 7 |
| Automated tests passed | 49 |
| Final holdout R² | 0.872172 |
| Holdout RMSE reduction | 64.25% |
| Holdout MAE reduction | 55.97% |

## Research Question

How accurately can reported cybersecurity financial losses be estimated from incident metadata alone, compared with situations where ransom and downtime are known?

AEGIS investigates two controlled experimental scenarios.

### Experiment A — Early Prediction

Uses nine incident metadata and temporal predictors:

- Country
- Web server family
- Character encoding
- Day of week
- Year
- Month
- Quarter
- Day
- Weekend indicator

### Experiment B — Post-Incident Estimation

Uses the same nine predictors with two additional numerical variables:

- Reported ransom amount
- Operational downtime

Both experiments use identical matched observations and financial loss targets.

## System Architecture

```mermaid
flowchart TD
    A[Multi-source Cybersecurity Data] --> B[R Data Engineering Pipeline]
    B --> C[Data Cleaning and Integration]
    C --> D[Statistical Analysis]
    C --> E[Matched ML Cohort]
    E --> F[Chronological Data Splitting]
    F --> G[Training-only Preprocessing]
    G --> H[Early Prediction]
    G --> I[Post-Incident Estimation]
    H --> J[Comparative Model Benchmarking]
    I --> J
    J --> K[Feature Ablation]
    K --> L[Explainability and Residual Analysis]
    L --> M[Uncertainty Calibration]
    M --> N[Final Holdout Evaluation]
    N --> O[Inference Engine]
    D --> P[AEGIS Dashboard]
    O --> P
```

## Dataset and Experimental Design

The integrated dataset contains records from three supplied cybersecurity datasets.

The machine learning experiments focus on comparable modern records from 2020 to 2025.

| Partition | Period | Records |
|---|---|---:|
| Training | 2020–2023 | 247,905 |
| Validation | 2024 | 62,063 |
| Holdout testing | 2025 | 51,869 |
| Total | 2020–2025 | 361,837 |

Chronological splitting prevents future observations from influencing model training.

Dataset validation confirms record preservation, incident identifier separation, chronological separation and matched experimental cohorts.

Preprocessing parameters are fitted exclusively using training observations. Incident identifiers, source labels, raw dates and financial loss targets are excluded from model input features.

## Machine Learning Benchmark

Seven regression algorithms were evaluated across both experimental scenarios:

- Dummy Regressor
- Linear Regression
- Ridge Regression
- Decision Tree
- Random Forest
- Histogram Gradient Boosting
- XGBoost

### Post-Incident Validation Results

| Model | RMSE | R² |
|---|---:|---:|
| Linear Regression | 6,037.63 | 0.878199 |
| Ridge Regression | 6,037.63 | 0.878199 |
| Decision Tree | 6,179.62 | 0.872403 |
| Random Forest | 6,194.11 | 0.871804 |
| Histogram Gradient Boosting | 7,232.07 | 0.825240 |
| XGBoost | 7,265.24 | 0.823634 |
| Dummy Mean | 17,299.93 | -0.000010 |

Linear Regression outperformed the tested nonlinear algorithms under their initial benchmark configurations.

![Post-Incident Benchmark](visualizations/ml_analytics/01_post_incident_benchmark.png)

## Early Prediction Findings

None of the tested learned models outperformed the historical mean baseline on validation RMSE using incident metadata alone.

This indicates that the available metadata provides limited predictive information about reported financial losses within the supplied datasets.

AEGIS therefore retains a historical mean reference rather than presenting unsupported personalised early-stage predictions.

![Early Prediction Benchmark](visualizations/ml_analytics/01_early_benchmark.png)

## Feature Ablation Study

| Feature configuration | Predictors | Validation R² |
|---|---:|---:|
| Ransom and downtime | 2 | 0.878223 |
| Full model | 11 | 0.878199 |
| Ransom only | 1 | 0.833441 |
| Downtime only | 1 | 0.039964 |
| Metadata only | 9 | -0.000142 |

The numerical-only model matched the performance of the complete eleven-feature model while reducing the number of required input predictors by 81.82%.

The simpler model was selected for final evaluation because of its interpretability and comparable predictive performance.

![Feature Ablation](visualizations/ml_analytics/03_feature_ablation.png)

## Learned Regression Equation

The selected regression model learned the following approximate relationship:

```text
Estimated Loss = 669.046627
               + 990.219926 × Ransom
               + 1683.466681 × DownTime
```

Ransom is expressed in reported thousands, while downtime is measured in days.

Financial currency and the precise loss scale remain unconfirmed.

These coefficients describe learned statistical relationships and should not be interpreted as causal economic costs.

## Explainable Machine Learning

AEGIS includes:

- Permutation feature importance
- Feature ablation experiments
- Source-specific coefficient comparisons
- Actual-versus-predicted analysis
- Residual distributions
- Residual error structure
- Computational efficiency benchmarking

![Feature Importance](visualizations/ml_analytics/07_feature_importance.png)

![Actual versus Predicted](visualizations/ml_analytics/04_actual_vs_predicted.png)

![Residual Distribution](visualizations/ml_analytics/05_residual_distribution.png)

## Final Holdout Evaluation

The selected models were evaluated on 51,869 reserved observations from 2025 without retraining or hyperparameter selection using the test cohort.

| Metric | Early Reference | Post-Incident Model |
|---|---:|---:|
| MAE | 10,895.61 | 4,796.98 |
| RMSE | 16,808.41 | 6,009.46 |
| R² | -0.000018 | 0.872172 |

The selected post-incident model achieved:

- 64.25% lower RMSE
- 55.97% lower MAE
- Zero negative predictions on the holdout cohort

### Temporal Stability

| Metric | Validation 2024 | Holdout 2025 |
|---|---:|---:|
| MAE | 4,810.67 | 4,796.98 |
| RMSE | 6,037.04 | 6,009.46 |
| R² | 0.878223 | 0.872172 |

The results demonstrate consistent temporal performance within the supplied datasets.

## Empirical Uncertainty Estimation

Prediction ranges are calibrated using absolute residual quantiles from the 2024 validation cohort.

| Nominal coverage | Error threshold | Observed 2025 coverage |
|---|---:|---:|
| 90% | ±9,898.92 | 90.0731% |
| 95% | ±11,842.24 | 95.1397% |

Both ranges achieved approximately their intended coverage on the chronological holdout dataset.

Future coverage is not guaranteed.

## Interactive Dashboard

AEGIS provides a black-and-gold Streamlit interface with seven dedicated modules.

| Module | Functionality |
|---|---|
| Command Centre | System overview and research metrics |
| Statistical Intelligence | Fourteen R analytical visualisations |
| Model Benchmark | Interactive algorithm and metric comparison |
| Model Explainability | Feature ablation, importance and residual analysis |
| Financial Impact Estimator | Live model inference and uncertainty ranges |
| Holdout Evaluation | Final test performance and calibration verification |
| Research Findings | Methodology, scientific conclusions and limitations |

The dashboard supports analytical chart downloads, benchmark exports and JSON estimation reports.

## Statistical Analytics

AEGIS incorporates the original R-based analytical research, including historical incident records, web server distributions, missing-value intelligence, data quality assessment, downtime analysis and financial loss relationships.

![Statistical Dashboard](visualizations/r_analytics/09_analytical_dashboard.png)

The original data engineering and statistical analysis project is available separately:

[Cybersecurity Data Analytics](https://github.com/husainn-7/cybersecurity-data-analytics)

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Machine learning and application development |
| R | Data engineering and statistical analytics |
| Pandas | Dataset manipulation |
| NumPy | Numerical computation |
| Scikit-learn | Regression, preprocessing and evaluation |
| XGBoost | Gradient boosting benchmark |
| Matplotlib | Statistical and ML visualisation |
| Seaborn | Statistical visualisation support |
| Plotly | Interactive charts |
| Streamlit | Application interface |
| Joblib | Model persistence |
| Pytest | Automated testing |
| HTML, CSS and SVG | Custom application branding |

## Project Structure

```text
aegis/
├── .streamlit/
│   └── config.toml
├── dashboard/
│   ├── app.py
│   └── assets/
│       ├── aegis.svg
│       └── style.css
├── reports/
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── data_split.py
│   ├── preprocessing.py
│   ├── evaluation.py
│   ├── train_baselines.py
│   ├── train_advanced.py
│   ├── ablation_study.py
│   ├── model_analysis.py
│   ├── final_evaluation.py
│   └── inference.py
├── tests/
├── visualizations/
│   ├── r_analytics/
│   └── ml_analytics/
├── .gitignore
├── requirements.txt
└── README.md
```

Local processed datasets and trained model artifacts are excluded from version control.

## Installation

```bash
git clone https://github.com/husainn-7/aegis.git
cd aegis
python -m venv .venv
```

Activate the virtual environment on Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Data Requirements

The original datasets are not distributed because their redistribution rights and provenance have not been confirmed.

To reproduce model training, obtain authorised access to the original data and execute the associated R data processing pipeline.

Place the following generated datasets inside `data/processed/`:

```text
ml_early_prediction.csv
ml_post_incident.csv
ml_comparison_cohort.csv
```

## Reproducing the Research Pipeline

```bash
python -m src.data_loader
python -m src.data_split
python -m src.preprocessing
python -m src.train_baselines
python -m src.train_advanced
python -m src.ablation_study
python -m src.model_analysis
python -m src.final_evaluation
```

## Running the Inference Engine

After generating the required model artifacts:

```bash
python -m src.inference
```

## Launching the Dashboard

```bash
python -m streamlit run dashboard/app.py
```

Open:

```text
http://127.0.0.1:8501
```

The application is configured for local operation.

The analytical sections use the included aggregate reports and visualisations. Live inference requires the locally trained model artifacts.

## Automated Testing

```bash
python -m pytest tests -v
```

Recorded development result:

```text
49 passed in 3.06s
```

The test suite covers:

- Model loading and inference
- Invalid input rejection
- Prediction reproducibility
- Regression metric correctness
- Empirical interval calculations
- Chronological dataset separation
- Matched-cohort alignment
- Missing categorical values
- Unseen category handling
- Predictive feature exclusion

Inference tests require locally trained model artifacts.

## Scientific Limitations

AEGIS is an experimental research system, not a commercially validated cybersecurity financial risk assessment platform.

- Original dataset provenance remains unverified.
- Financial currency and loss scale are unconfirmed.
- Similar source-specific regression coefficients may indicate a shared data generation mechanism.
- Synthetic data generation remains a hypothesis.
- Learned coefficients do not establish causal relationships.
- Ransom and downtime are post-incident information.
- Matched-cohort construction excludes incomplete numerical records.
- Hyperparameters were not exhaustively optimised.
- Temporal holdout evaluation does not establish external validity.
- Empirical uncertainty coverage is not guaranteed for future observations.
- Out-of-distribution inputs may produce unreliable estimates.

## Future Development

Potential extensions include external dataset validation, distribution shift monitoring, input distribution checks, conditional uncertainty estimation, API-based inference and organisation-specific financial risk modelling.

---

**AEGIS v1.0 — Cybersecurity Financial Impact Intelligence**

Developed as an independent machine learning and data intelligence research project.