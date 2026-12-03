"""
AEGIS - Cybersecurity Financial Impact Intelligence

Final chronological holdout evaluation.
"""

import json
import time

import joblib
import numpy as np
import pandas as pd

from src.config import (
    COMPARISON_DATASET,
    POST_INCIDENT_DATASET,
    MODEL_DIR,
    REPORT_DIR,
    TEST_YEAR,
)

from src.data_loader import load_dataset
from src.data_split import chronological_split

from src.preprocessing import extract_features_target
from src.evaluation import evaluate_regression


# ================= MODEL SELECTION =================

SELECTED_MODELS = {

    "early": {
        "model": "Dummy_Mean",
        "filename": "early_dummy_mean.joblib",
        "features": 9,
        "dataset": COMPARISON_DATASET,
    },

    "post_incident": {
        "model": "Numerical_Linear_Regression",
        "filename": "ablation_numerical_only.joblib",
        "features": 2,
        "dataset": POST_INCIDENT_DATASET,
    },
}


# ================= LOCK MODEL SELECTION =================

def lock_model_selection():

    selection = {

        "selection_period": 2024,

        "evaluation_period": TEST_YEAR,

        "selection_metric": "Validation RMSE",

        "models": {

            name: {
                "model": config["model"],
                "filename": config["filename"],
                "features": config["features"],
            }

            for name, config in SELECTED_MODELS.items()
        },

        "refitted_on_test_data": False,
    }

    path = REPORT_DIR / "final_model_selection.json"

    with open(path, "w", encoding="utf-8") as file:

        json.dump(selection, file, indent=4)

    print("Model selection locked.")


# ================= TEST EVALUATION =================

def evaluate_model(experiment, config):

    print("\n" + "=" * 60)
    print(f"FINAL EVALUATION: {experiment.upper()}")
    print("=" * 60)

    df = load_dataset(config["dataset"])

    splits = chronological_split(df)

    test = splits["test"]

    if not test["Year"].eq(TEST_YEAR).all():

        raise ValueError("Invalid test period.")

    model = joblib.load(
        MODEL_DIR / config["filename"]
    )

    if experiment == "early":

        X, y = extract_features_target(
            test,
            "early"
        )

    else:

        X = test[["Ransom", "DownTime"]].copy()

        y = test["Loss"].copy()

    start = time.perf_counter()

    predictions = model.predict(X)

    prediction_seconds = (
        time.perf_counter() - start
    )

    metrics = evaluate_regression(
        y,
        predictions
    )

    result = {

        "Experiment": experiment,

        "Model": config["model"],

        "Features": config["features"],

        **metrics,

        "Evaluation_Year": TEST_YEAR,

        "Prediction_Seconds": prediction_seconds,

        "Prediction_MS_Per_Record":
            prediction_seconds / len(test) * 1000,

        "Model_Size_Bytes": (
            MODEL_DIR / config["filename"]
        ).stat().st_size,
    }

    print(f"Test records: {len(test):,}")

    print(f"Selected model: {config['model']}")

    print(f"MAE:  {metrics['MAE']:,.6f}")

    print(f"RMSE: {metrics['RMSE']:,.6f}")

    print(f"R2:   {metrics['R2']:.6f}")

    print(
        f"Mean residual: "
        f"{metrics['Mean_Residual']:,.6f}"
    )

    print(
        f"Negative predictions: "
        f"{metrics['Negative_Predictions']}"
    )

    print(
        f"Prediction time: "
        f"{prediction_seconds:.6f}s"
    )

    evaluation_data = pd.DataFrame({

        "Incident_ID": test["Incident_ID"],

        "Source": test["Source"],

        "Actual": y,

        "Predicted": predictions,
    })

    evaluation_data["Residual"] = (

        evaluation_data["Actual"]
        - evaluation_data["Predicted"]
    )

    return result, evaluation_data


# ================= UNCERTAINTY COVERAGE =================

def evaluate_uncertainty(evaluation_data):

    path = (
        REPORT_DIR / "uncertainty_calibration.json"
    )

    with open(path, encoding="utf-8") as file:

        calibration = json.load(file)

    actual = evaluation_data["Actual"].to_numpy()

    predicted = evaluation_data[
        "Predicted"
    ].to_numpy()

    results = []

    for level in [90, 95]:

        threshold = calibration[
            f"absolute_error_p{level}"
        ]

        lower = np.maximum(
            0,
            predicted - threshold
        )

        upper = predicted + threshold

        covered = (

            (actual >= lower)
            & (actual <= upper)
        )

        coverage = float(
            np.mean(covered) * 100
        )

        result = {

            "Nominal_Coverage_Percent": level,

            "Observed_Coverage_Percent": coverage,

            "Absolute_Error_Threshold": threshold,

            "Mean_Interval_Width": float(
                np.mean(upper - lower)
            ),

            "Covered_Observations": int(
                covered.sum()
            ),

            "Total_Observations": len(actual),
        }

        results.append(result)

        print(
            f"\nNominal coverage: {level}%"
        )

        print(
            f"Observed test coverage: "
            f"{coverage:.4f}%"
        )

        print(
            f"Error threshold: "
            f"{threshold:,.2f}"
        )

    return pd.DataFrame(results)


# ================= SOURCE-SPECIFIC EVALUATION =================

def evaluate_sources(evaluation_data):

    results = []

    for source, subset in (
        evaluation_data.groupby("Source")
    ):

        metrics = evaluate_regression(

            subset["Actual"],

            subset["Predicted"]
        )

        results.append({

            "Source": source,

            **metrics,
        })

    return pd.DataFrame(results)


# ================= MODEL COMPARISON =================

def compare_performance(results):

    early = results.loc[
        results["Experiment"].eq("early")
    ].iloc[0]

    post = results.loc[
        results["Experiment"].eq("post_incident")
    ].iloc[0]

    comparison = {

        "RMSE_Reduction_Percent": float(

            100 * (
                1 - post["RMSE"] / early["RMSE"]
            )
        ),

        "MAE_Reduction_Percent": float(

            100 * (
                1 - post["MAE"] / early["MAE"]
            )
        ),

        "R2_Improvement": float(

            post["R2"] - early["R2"]
        ),

        "Matched_Test_Observations": int(
            post["Observations"]
        ),
    }

    print("\nFINAL PERFORMANCE IMPROVEMENT")

    for name, value in comparison.items():

        print(f"{name}: {value:,.6f}")

    return comparison


# ================= MAIN ENGINE =================

def main():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)
    print("AEGIS - FINAL HOLDOUT EVALUATION")
    print("=" * 60)

    lock_model_selection()

    results = []

    evaluations = {}

    for experiment, config in (
        SELECTED_MODELS.items()
    ):

        result, evaluation_data = evaluate_model(

            experiment,

            config
        )

        results.append(result)

        evaluations[experiment] = (
            evaluation_data
        )

    # Confirm the same observations and targets
    # were used in both experiments.

    pd.testing.assert_series_equal(

        evaluations["early"]["Incident_ID"],

        evaluations["post_incident"]["Incident_ID"]
    )

    pd.testing.assert_series_equal(

        evaluations["early"]["Actual"],

        evaluations["post_incident"]["Actual"]
    )

    print("\nMatched test cohort: VERIFIED")

    results_df = pd.DataFrame(results)

    # ================= UNCERTAINTY =================

    print("\n" + "=" * 60)
    print("TEST UNCERTAINTY COVERAGE")
    print("=" * 60)

    uncertainty = evaluate_uncertainty(
        evaluations["post_incident"]
    )

    # ================= SOURCE ANALYSIS =================

    sources = evaluate_sources(
        evaluations["post_incident"]
    )

    print("\nSOURCE-SPECIFIC TEST PERFORMANCE")

    print(

        sources[
            ["Source", "MAE", "RMSE", "R2"]
        ].to_string(index=False)
    )

    comparison = compare_performance(
        results_df
    )

    # ================= VALIDATION VS TEST =================

    ablation = pd.read_csv(
        REPORT_DIR / "ablation_results.csv"
    )

    validation_model = ablation.loc[
        ablation["Experiment"].eq(
            "Numerical_Only"
        )
    ].iloc[0]

    test_model = results_df.loc[
        results_df["Experiment"].eq(
            "post_incident"
        )
    ].iloc[0]

    stability = pd.DataFrame([{

        "Metric": metric,

        "Validation_2024": float(
            validation_model[metric]
        ),

        "Test_2025": float(
            test_model[metric]
        ),

        "Difference": float(

            test_model[metric]
            - validation_model[metric]
        ),

    } for metric in ["MAE", "RMSE", "R2"]])

    print("\nVALIDATION VS TEST STABILITY")

    print(
        stability.to_string(index=False)
    )

    # ================= EXPORT =================

    results_df.to_csv(

        REPORT_DIR / "final_test_results.csv",

        index=False
    )

    uncertainty.to_csv(

        REPORT_DIR / "test_uncertainty_coverage.csv",

        index=False
    )

    sources.to_csv(

        REPORT_DIR / "test_source_performance.csv",

        index=False
    )

    stability.to_csv(

        REPORT_DIR / "model_stability.csv",

        index=False
    )

    with open(

        REPORT_DIR / "final_performance_summary.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            comparison,

            file,

            indent=4
        )

    # ================= FINAL REPORT =================

    print("\n" + "=" * 80)
    print("AEGIS - FINAL TEST LEADERBOARD")
    print("=" * 80)

    print(

        results_df[

            [
                "Experiment",
                "Model",
                "MAE",
                "RMSE",
                "R2",
                "Observations"
            ]

        ].to_string(

            index=False,

            float_format=lambda x: f"{x:,.6f}"
        )
    )

    print("\n" + "=" * 60)
    print("FINAL HOLDOUT EVALUATION COMPLETE")
    print("=" * 60)

    print("Evaluation period: 2025")

    print("Model retraining on test data: NONE")

    print("Matched test observations: VERIFIED")

    print("Uncertainty coverage: MEASURED")

    print("System status: READY FOR DEPLOYMENT ENGINE")


if __name__ == "__main__":

    main()