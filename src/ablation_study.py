"""
AEGIS - Cybersecurity Financial Impact Intelligence

Feature ablation and mathematical relationship analysis.
"""

import json
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression

from src.config import (
    POST_INCIDENT_DATASET,
    REPORT_DIR,
    MODEL_DIR,
)

from src.data_loader import load_dataset
from src.data_split import chronological_split
from src.preprocessing import extract_features_target
from src.evaluation import evaluate_regression


# ================= FEATURE ABLATION =================

def run_ablation(train, validation):

    X_train, y_train = extract_features_target(
        train,
        "post_incident"
    )

    X_val, y_val = extract_features_target(
        validation,
        "post_incident"
    )

    experiments = {

        "Ransom_Only": ["Ransom"],

        "DownTime_Only": ["DownTime"],

        "Numerical_Only": [
            "Ransom",
            "DownTime"
        ],
    }

    results = []
    equations = {}

    for name, features in experiments.items():

        print("\n" + "-" * 60)
        print(f"ABLATION: {name.upper()}")
        print("-" * 60)

        model = LinearRegression()

        start = time.perf_counter()

        model.fit(
            X_train[features],
            y_train
        )

        training_time = time.perf_counter() - start

        predictions = model.predict(
            X_val[features]
        )

        metrics = evaluate_regression(
            y_val,
            predictions
        )

        result = {

            "Experiment": name,

            "Features": len(features),

            **metrics,

            "Training_Seconds": training_time,
        }

        results.append(result)

        coefficients = {

            feature: float(coefficient)

            for feature, coefficient in zip(
                features,
                model.coef_
            )
        }

        equations[name] = {

            "Intercept": float(model.intercept_),

            "Coefficients": coefficients,
        }

        print("Predictors:", features)

        print(f"MAE:  {metrics['MAE']:,.4f}")

        print(f"RMSE: {metrics['RMSE']:,.4f}")

        print(f"R2:   {metrics['R2']:.6f}")

        print("\nLearned coefficients:")

        print(
            f"Intercept: {model.intercept_:,.6f}"
        )

        for feature, coefficient in coefficients.items():

            print(
                f"{feature}: {coefficient:,.6f}"
            )

        joblib.dump(

            model,

            MODEL_DIR / (
                f"ablation_{name.lower()}.joblib"
            ),

            compress=3
        )

    return results, equations


# ================= EXISTING MODEL COMPARISON =================

def evaluate_existing_models(validation):

    results = []

    configurations = [

        (
            "Metadata_Only",
            "early",
            "early_linear_regression.joblib"
        ),

        (
            "Full_Model",
            "post_incident",
            "post_incident_linear_regression.joblib"
        ),
    ]

    for name, experiment, filename in configurations:

        pipeline = joblib.load(
            MODEL_DIR / filename
        )

        X_val, y_val = extract_features_target(
            validation,
            experiment
        )

        predictions = pipeline.predict(X_val)

        metrics = evaluate_regression(
            y_val,
            predictions
        )

        results.append({

            "Experiment": name,

            "Features": X_val.shape[1],

            **metrics,
        })

    return results


# ================= SOURCE-SPECIFIC RELATIONSHIPS =================

def investigate_sources(train, validation):

    results = []

    features = ["Ransom", "DownTime"]

    for source in ["part2", "part3"]:

        train_source = train.loc[
            train["Source"].eq(source)
        ]

        val_source = validation.loc[
            validation["Source"].eq(source)
        ]

        model = LinearRegression()

        model.fit(

            train_source[features],

            train_source["Loss"]
        )

        predictions = model.predict(
            val_source[features]
        )

        metrics = evaluate_regression(

            val_source["Loss"],

            predictions
        )

        result = {

            "Source": source,

            "Training_Records": len(train_source),

            "Validation_Records": len(val_source),

            "Intercept": float(model.intercept_),

            "Ransom_Coefficient": float(
                model.coef_[0]
            ),

            "DownTime_Coefficient": float(
                model.coef_[1]
            ),

            **metrics,
        }

        results.append(result)

        print("\n" + "-" * 60)
        print(f"SOURCE ANALYSIS: {source.upper()}")
        print("-" * 60)

        print(
            f"Intercept: "
            f"{model.intercept_:,.6f}"
        )

        print(
            f"Ransom coefficient: "
            f"{model.coef_[0]:,.6f}"
        )

        print(
            f"Downtime coefficient: "
            f"{model.coef_[1]:,.6f}"
        )

        print(f"R2: {metrics['R2']:.6f}")

        print(f"RMSE: {metrics['RMSE']:,.4f}")

    return pd.DataFrame(results)


# ================= RESIDUAL INVESTIGATION =================

def investigate_residuals(validation):

    model = joblib.load(
        MODEL_DIR / "ablation_numerical_only.joblib"
    )

    features = ["Ransom", "DownTime"]

    predictions = model.predict(
        validation[features]
    )

    residuals = (
        validation["Loss"].to_numpy()
        - predictions
    )

    report = {

        "Mean": float(np.mean(residuals)),

        "Median": float(np.median(residuals)),

        "Standard_Deviation": float(
            np.std(residuals)
        ),

        "Minimum": float(np.min(residuals)),

        "Maximum": float(np.max(residuals)),

        "P01": float(
            np.quantile(residuals, 0.01)
        ),

        "P05": float(
            np.quantile(residuals, 0.05)
        ),

        "P25": float(
            np.quantile(residuals, 0.25)
        ),

        "P75": float(
            np.quantile(residuals, 0.75)
        ),

        "P95": float(
            np.quantile(residuals, 0.95)
        ),

        "P99": float(
            np.quantile(residuals, 0.99)
        ),
    }

    print("\nRESIDUAL STATISTICS")

    for name, value in report.items():

        print(f"{name}: {value:,.4f}")

    return report


# ================= MAIN ENGINE =================

def main():

    print("=" * 60)
    print("AEGIS - FEATURE ABLATION ENGINE")
    print("=" * 60)

    df = load_dataset(POST_INCIDENT_DATASET)

    splits = chronological_split(df)

    train = splits["train"]

    validation = splits["validation"]

    results, equations = run_ablation(
        train,
        validation
    )

    results.extend(
        evaluate_existing_models(validation)
    )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "RMSE"
    ).reset_index(drop=True)

    print("\n" + "=" * 80)
    print("AEGIS - FEATURE ABLATION RESULTS")
    print("=" * 80)

    print(

        results_df[

            [
                "Experiment",
                "Features",
                "MAE",
                "RMSE",
                "R2"
            ]

        ].to_string(

            index=False,

            float_format=lambda x: f"{x:,.6f}"
        )
    )

    # ================= METADATA CONTRIBUTION =================

    numerical_rmse = results_df.loc[

        results_df["Experiment"].eq(
            "Numerical_Only"
        ),

        "RMSE"

    ].iloc[0]

    full_rmse = results_df.loc[

        results_df["Experiment"].eq(
            "Full_Model"
        ),

        "RMSE"

    ].iloc[0]

    metadata_improvement = (

        100 * (
            1 - full_rmse / numerical_rmse
        )

        if numerical_rmse > 0

        else 0.0
    )

    print("\nMETADATA CONTRIBUTION")

    print(
        f"Numerical-only RMSE: "
        f"{numerical_rmse:,.6f}"
    )

    print(
        f"Full-model RMSE: "
        f"{full_rmse:,.6f}"
    )

    print(
        f"Additional RMSE improvement "
        f"from metadata: "
        f"{metadata_improvement:.6f}%"
    )

    # ================= LEARNED EQUATION =================

    equation = equations["Numerical_Only"]

    intercept = equation["Intercept"]

    ransom_coef = equation[
        "Coefficients"
    ]["Ransom"]

    downtime_coef = equation[
        "Coefficients"
    ]["DownTime"]

    print("\nLEARNED FINANCIAL LOSS EQUATION")

    print(

        f"Loss = {intercept:.6f} "

        f"+ ({ransom_coef:.6f} * Ransom) "

        f"+ ({downtime_coef:.6f} * DownTime)"
    )

    # ================= SOURCE ANALYSIS =================

    source_report = investigate_sources(
        train,
        validation
    )

    # ================= RESIDUAL ANALYSIS =================

    residual_report = investigate_residuals(
        validation
    )

    # ================= EXPORT =================

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results_df.to_csv(

        REPORT_DIR / "ablation_results.csv",

        index=False
    )

    source_report.to_csv(

        REPORT_DIR / "source_relationships.csv",

        index=False
    )

    with open(

        REPORT_DIR / "learned_equations.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(
            equations,
            file,
            indent=4
        )

    with open(

        REPORT_DIR / "residual_statistics.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(
            residual_report,
            file,
            indent=4
        )

    print("\n" + "=" * 60)
    print("FEATURE ABLATION COMPLETE")
    print("=" * 60)

    print("Feature configurations evaluated: 5")

    print("Evaluation period: 2024")

    print("2025 test evaluation: NOT PERFORMED")

    print("System status: READY FOR MODEL EXPLAINABILITY")


if __name__ == "__main__":
    main()