"""
AEGIS - Cybersecurity Financial Impact Intelligence

Model explainability, benchmarking visualisations
and residual analysis.
"""

import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.inspection import permutation_importance

from src.config import (
    POST_INCIDENT_DATASET,
    MODEL_DIR,
    REPORT_DIR,
    VISUALIZATION_DIR,
    RANDOM_STATE,
)

from src.data_loader import load_dataset
from src.data_split import chronological_split
from src.evaluation import evaluate_regression


# ================= VISUAL CONFIGURATION =================

GOLD = "#C5A36A"
BLUE = "#6899CC"
GREEN = "#729C85"
RED = "#B34D3D"

BACKGROUND = "#090909"
PANEL = "#111111"
TEXT = "#EEEEEE"
MUTED = "#AAAAAA"

OUTPUT_DIR = VISUALIZATION_DIR / "ml_analytics"


def configure_theme():

    plt.rcParams.update({

        "figure.facecolor": BACKGROUND,
        "axes.facecolor": PANEL,
        "axes.edgecolor": "#333333",
        "axes.labelcolor": MUTED,
        "axes.titlecolor": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": TEXT,
        "grid.color": "#292929",
        "grid.alpha": 0.5,
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "axes.axisbelow": True,
        "savefig.facecolor": BACKGROUND,
    })


def save_chart(fig, filename):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Generated: {filename}")


# ================= MODEL BENCHMARK =================

def plot_model_benchmark():

    benchmark = pd.read_csv(
        REPORT_DIR / "combined_benchmark.csv"
    )

    for experiment in ["early", "post_incident"]:

        subset = benchmark.loc[
            benchmark["Experiment"].eq(experiment)
        ].sort_values("RMSE", ascending=False)

        fig, ax = plt.subplots(
            figsize=(12, 6)
        )

        colors = [

            GOLD if rank == 1 else "#626262"

            for rank in subset["Rank"]
        ]

        bars = ax.barh(

            subset["Model"].str.replace("_", " "),

            subset["RMSE"],

            color=colors
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=6,
            color=TEXT
        )

        ax.set_xlim(
            0,
            subset["RMSE"].max() * 1.18
        )

        ax.set_xlabel("Validation RMSE")

        ax.set_title(

            f"AEGIS | {experiment.upper()} MODEL BENCHMARK",

            loc="left",
            pad=20
        )

        save_chart(
            fig,
            f"01_{experiment}_benchmark.png"
        )


# ================= TRAINING EFFICIENCY =================

def plot_training_efficiency():

    benchmark = pd.read_csv(
        REPORT_DIR / "combined_benchmark.csv"
    )

    subset = benchmark.loc[
        benchmark["Experiment"].eq("post_incident")
    ].sort_values("Training_Seconds")

    fig, ax = plt.subplots(figsize=(11, 6))

    bars = ax.barh(

        subset["Model"].str.replace("_", " "),

        subset["Training_Seconds"],

        color=[

            GOLD if name == "Linear_Regression"

            else "#626262"

            for name in subset["Model"]
        ]
    )

    ax.bar_label(
        bars,
        fmt="%.2fs",
        padding=5
    )

    ax.set_xlim(
        0,
        subset["Training_Seconds"].max() * 1.2
    )

    ax.set_xlabel("Training duration (seconds)")

    ax.set_title(
        "AEGIS | COMPUTATIONAL EFFICIENCY",
        loc="left",
        pad=20
    )

    save_chart(
        fig,
        "02_training_efficiency.png"
    )


# ================= ABLATION VISUALISATION =================

def plot_ablation():

    results = pd.read_csv(
        REPORT_DIR / "ablation_results.csv"
    ).sort_values("R2")

    fig, ax = plt.subplots(figsize=(11, 6))

    bars = ax.barh(

        results["Experiment"].str.replace("_", " "),

        results["R2"],

        color=[

            GOLD if name == "Numerical_Only"

            else "#626262"

            for name in results["Experiment"]
        ]
    )

    ax.bar_label(
        bars,
        fmt="%.6f",
        padding=6
    )

    ax.set_xlim(-0.05, 1.05)

    ax.set_xlabel("Validation R-squared")

    ax.set_title(
        "AEGIS | FEATURE ABLATION STUDY",
        loc="left",
        pad=20
    )

    save_chart(
        fig,
        "03_feature_ablation.png"
    )


# ================= ACTUAL VS PREDICTED =================

def plot_actual_predicted(actual, predicted):

    fig, ax = plt.subplots(figsize=(9, 8))

    density = ax.hexbin(

        actual,

        predicted,

        gridsize=65,

        mincnt=1,

        bins="log",

        cmap="cividis"
    )

    limit = max(
        actual.max(),
        predicted.max()
    )

    ax.plot(

        [0, limit],

        [0, limit],

        linestyle="--",

        color=GOLD,

        linewidth=1.5,

        label="Perfect prediction"
    )

    ax.set_xlabel("Actual reported loss")
    ax.set_ylabel("Estimated reported loss")

    ax.set_title(
        "AEGIS | ACTUAL VS PREDICTED",
        loc="left",
        pad=20
    )

    ax.legend(facecolor=PANEL)

    colorbar = fig.colorbar(
        density,
        ax=ax
    )

    colorbar.set_label("Observation density")

    save_chart(
        fig,
        "04_actual_vs_predicted.png"
    )


# ================= RESIDUAL ANALYSIS =================

def plot_residuals(actual, predicted):

    residuals = actual - predicted

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.hist(

        residuals,

        bins=80,

        color=GOLD,

        alpha=0.85,

        edgecolor=BACKGROUND
    )

    ax.axvline(
        0,
        color=TEXT,
        linestyle="--"
    )

    ax.axvline(
        residuals.mean(),
        color=RED,
        label=f"Mean residual: {residuals.mean():.2f}"
    )

    ax.set_xlabel("Residual (actual minus predicted)")
    ax.set_ylabel("Observations")

    ax.set_title(
        "AEGIS | RESIDUAL DISTRIBUTION",
        loc="left",
        pad=20
    )

    ax.legend(facecolor=PANEL)

    save_chart(
        fig,
        "05_residual_distribution.png"
    )

    fig, ax = plt.subplots(figsize=(11, 6))

    density = ax.hexbin(

        predicted,

        residuals,

        gridsize=65,

        mincnt=1,

        bins="log",

        cmap="cividis"
    )

    ax.axhline(
        0,
        color=GOLD,
        linestyle="--"
    )

    ax.set_xlabel("Estimated reported loss")
    ax.set_ylabel("Residual")

    ax.set_title(
        "AEGIS | RESIDUAL ERROR STRUCTURE",
        loc="left",
        pad=20
    )

    fig.colorbar(density, ax=ax)

    save_chart(
        fig,
        "06_residual_error_structure.png"
    )


# ================= PERMUTATION IMPORTANCE =================

def analyze_importance(model, validation):

    features = ["Ransom", "DownTime"]

    X = validation[features]

    y = validation["Loss"]

    result = permutation_importance(

        model,

        X,

        y,

        scoring="r2",

        n_repeats=10,

        random_state=RANDOM_STATE,

        n_jobs=2
    )

    importance = pd.DataFrame({

        "Feature": features,

        "Importance_Mean": result.importances_mean,

        "Importance_SD": result.importances_std,

    }).sort_values(
        "Importance_Mean"
    )

    importance.to_csv(

        REPORT_DIR / "permutation_importance.csv",

        index=False
    )

    print("\nPERMUTATION FEATURE IMPORTANCE")

    print(
        importance.to_string(index=False)
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.barh(

        importance["Feature"],

        importance["Importance_Mean"],

        xerr=importance["Importance_SD"],

        color=[BLUE, GOLD],

        capsize=5
    )

    ax.set_xlabel(
        "Decrease in R-squared after feature permutation"
    )

    ax.set_title(

        "AEGIS | PERMUTATION FEATURE IMPORTANCE",

        loc="left",

        pad=20
    )

    save_chart(
        fig,
        "07_feature_importance.png"
    )


# ================= SOURCE-SPECIFIC ERRORS =================

def analyze_source_errors(validation, predicted):

    evaluation_data = validation.copy()

    evaluation_data["Prediction"] = predicted

    reports = []

    for source, subset in evaluation_data.groupby("Source"):

        metrics = evaluate_regression(

            subset["Loss"],

            subset["Prediction"]
        )

        reports.append({

            "Source": source,

            **metrics
        })

    report = pd.DataFrame(reports)

    report.to_csv(

        REPORT_DIR / "validation_source_performance.csv",

        index=False
    )

    print("\nSOURCE-SPECIFIC PERFORMANCE")

    print(
        report[
            ["Source", "MAE", "RMSE", "R2"]
        ].to_string(index=False)
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(

        report["Source"],

        report["RMSE"],

        color=[GOLD, BLUE],

        width=0.45
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=5
    )

    ax.set_ylim(
        0,
        report["RMSE"].max() * 1.2
    )

    ax.set_ylabel("Validation RMSE")

    ax.set_title(
        "AEGIS | SOURCE-SPECIFIC MODEL PERFORMANCE",
        loc="left",
        pad=20
    )

    save_chart(
        fig,
        "08_source_performance.png"
    )


# ================= EMPIRICAL UNCERTAINTY =================

def analyze_uncertainty(actual, predicted):

    absolute_errors = np.abs(
        actual - predicted
    )

    quantile_90 = float(
        np.quantile(absolute_errors, 0.90)
    )

    quantile_95 = float(
        np.quantile(absolute_errors, 0.95)
    )

    report = {

        "calibration_period": 2024,

        "absolute_error_p90": quantile_90,

        "absolute_error_p95": quantile_95,

        "observations": len(actual),

        "method": "Empirical validation residual quantiles",

        "test_coverage_verified": False,
    }

    with open(

        REPORT_DIR / "uncertainty_calibration.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(report, file, indent=4)

    print("\nEMPIRICAL UNCERTAINTY")

    print(
        f"90% absolute-error quantile: "
        f"{quantile_90:,.2f}"
    )

    print(
        f"95% absolute-error quantile: "
        f"{quantile_95:,.2f}"
    )

    return report


# ================= MAIN ENGINE =================

def main():

    print("=" * 60)
    print("AEGIS - MODEL ANALYSIS ENGINE")
    print("=" * 60)

    configure_theme()

    df = load_dataset(
        POST_INCIDENT_DATASET
    )

    splits = chronological_split(df)

    validation = splits["validation"]

    model = joblib.load(

        MODEL_DIR / "ablation_numerical_only.joblib"
    )

    features = ["Ransom", "DownTime"]

    actual = validation["Loss"].to_numpy()

    predicted = model.predict(
        validation[features]
    )

    print(
        f"Validation observations: "
        f"{len(validation):,}"
    )

    plot_model_benchmark()

    plot_training_efficiency()

    plot_ablation()

    plot_actual_predicted(
        actual,
        predicted
    )

    plot_residuals(
        actual,
        predicted
    )

    analyze_importance(
        model,
        validation
    )

    analyze_source_errors(
        validation,
        predicted
    )

    analyze_uncertainty(
        actual,
        predicted
    )

    print("\n" + "=" * 60)
    print("MODEL ANALYSIS COMPLETE")
    print("=" * 60)

    print(
        "ML visualisations generated:",
        len(list(OUTPUT_DIR.glob("*.png")))
    )

    print("Evaluation period: 2024")

    print("2025 test evaluation: NOT PERFORMED")

    print("System status: READY FOR FINAL EVALUATION")


if __name__ == "__main__":

    main()