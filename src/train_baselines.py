"""
AEGIS - Cybersecurity Financial Impact Intelligence

Statistical baseline and linear regression training.
"""

import json
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.dummy import DummyRegressor

from sklearn.linear_model import (
    LinearRegression,
    Ridge,
)

from sklearn.pipeline import Pipeline

from src.config import (
    COMPARISON_DATASET,
    POST_INCIDENT_DATASET,
    MODEL_DIR,
    REPORT_DIR,
)

from src.data_loader import load_dataset

from src.data_split import (
    chronological_split,
    validate_experiment_alignment,
)

from src.preprocessing import (
    build_preprocessor,
    extract_features_target,
)

from src.evaluation import evaluate_regression


# ================= MODEL REGISTRY =================

def get_models():

    return {

        "Dummy_Mean": DummyRegressor(
            strategy="mean"
        ),

        "Linear_Regression": LinearRegression(),

        "Ridge_Regression": Ridge(
            alpha=1.0
        ),
    }


# ================= TRAIN SINGLE MODEL =================

def train_model(
    experiment,
    model_name,
    estimator,
    X_train,
    y_train,
    X_validation,
    y_validation,
):

    print("\n" + "-" * 60)
    print(f"MODEL: {model_name}")
    print(f"EXPERIMENT: {experiment.upper()}")
    print("-" * 60)

    # Each model receives its own fitted preprocessor.

    pipeline = Pipeline([

        (
            "preprocessor",
            build_preprocessor(experiment)
        ),

        (
            "regressor",
            estimator
        ),
    ])

    # ================= TRAINING =================

    start_time = time.perf_counter()

    pipeline.fit(
        X_train,
        y_train
    )

    training_time = (
        time.perf_counter() - start_time
    )

    # ================= VALIDATION =================

    start_time = time.perf_counter()

    predictions = pipeline.predict(
        X_validation
    )

    prediction_time = (
        time.perf_counter() - start_time
    )

    metrics = evaluate_regression(
        y_validation,
        predictions
    )

    # ================= PERFORMANCE REPORT =================

    result = {

        "Experiment": experiment,

        "Model": model_name,

        **metrics,

        "Training_Seconds": float(
            training_time
        ),

        "Prediction_Seconds": float(
            prediction_time
        ),

        "Prediction_MS_Per_Record": float(
            prediction_time
            / len(X_validation)
            * 1000
        ),

        "Training_Records": len(X_train),

        "Validation_Records": len(
            X_validation
        ),
    }

    # ================= SAVE COMPLETE PIPELINE =================

    model_path = MODEL_DIR / (
        f"{experiment}_{model_name.lower()}.joblib"
    )

    joblib.dump(
        pipeline,
        model_path,
        compress=3
    )

    result["Model_Size_MB"] = (
        model_path.stat().st_size / 1_000_000
    )

    print(f"MAE:              {metrics['MAE']:,.4f}")

    print(f"RMSE:             {metrics['RMSE']:,.4f}")

    print(f"R2:               {metrics['R2']:.6f}")

    print(
        f"Median AE:        "
        f"{metrics['Median_AE']:,.4f}"
    )

    print(
        f"Mean residual:    "
        f"{metrics['Mean_Residual']:,.4f}"
    )

    print(
        f"Negative predictions: "
        f"{metrics['Negative_Predictions']:,}"
    )

    print(
        f"Training time:    "
        f"{training_time:.4f} seconds"
    )

    print(
        f"Prediction time:  "
        f"{prediction_time:.4f} seconds"
    )

    print(f"Saved: {model_path.name}")

    return result


# ================= EXPERIMENT ENGINE =================

def run_experiment(experiment, splits):

    print("\n" + "=" * 60)

    print(
        f"RUNNING EXPERIMENT: "
        f"{experiment.upper()}"
    )

    print("=" * 60)

    X_train, y_train = extract_features_target(
        splits["train"],
        experiment
    )

    X_validation, y_validation = (
        extract_features_target(
            splits["validation"],
            experiment
        )
    )

    print(f"Training records: {len(X_train):,}")

    print(
        f"Validation records: "
        f"{len(X_validation):,}"
    )

    print(
        f"Predictive features: "
        f"{X_train.shape[1]}"
    )

    print("\nTraining-set target statistics:")

    print(f"Mean:   {y_train.mean():,.4f}")

    print(f"Median: {y_train.median():,.4f}")

    print(f"SD:     {y_train.std():,.4f}")

    results = []

    for model_name, estimator in get_models().items():

        result = train_model(

            experiment=experiment,

            model_name=model_name,

            estimator=estimator,

            X_train=X_train,

            y_train=y_train,

            X_validation=X_validation,

            y_validation=y_validation,
        )

        results.append(result)

    return results


# ================= MAIN TRAINING ENGINE =================

def main():

    print("=" * 60)
    print("AEGIS - BASELINE REGRESSION ENGINE")
    print("=" * 60)

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    early = load_dataset(
        COMPARISON_DATASET
    )

    post = load_dataset(
        POST_INCIDENT_DATASET
    )

    early_splits = chronological_split(early)

    post_splits = chronological_split(post)

    validate_experiment_alignment(
        early_splits,
        post_splits
    )

    # The reserved test set is not used
    # for fitting or performance evaluation.

    results = []

    results.extend(
        run_experiment(
            "early",
            early_splits
        )
    )

    results.extend(
        run_experiment(
            "post_incident",
            post_splits
        )
    )

    # ================= COMPARATIVE RESULTS =================

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(

        ["Experiment", "RMSE"],

        ascending=[True, True]

    ).reset_index(drop=True)

    # Improvement relative to each experiment's
    # mean-based Dummy Regressor.

    for experiment in results_df[
        "Experiment"
    ].unique():

        mask = (
            results_df["Experiment"]
            == experiment
        )

        baseline_rmse = results_df.loc[

            mask
            & results_df["Model"].eq("Dummy_Mean"),

            "RMSE"

        ].iloc[0]

        results_df.loc[
            mask,
            "RMSE_Improvement_Percent"
        ] = (

            100 * (
                1
                - results_df.loc[mask, "RMSE"]
                / baseline_rmse
            )

            if baseline_rmse > 0

            else np.nan
        )

    # ================= EXPORT RESULTS =================

    results_df.to_csv(

        REPORT_DIR / "baseline_benchmark.csv",

        index=False

    )

    results_df.to_json(

        REPORT_DIR / "baseline_benchmark.json",

        orient="records",

        indent=4

    )

    # ================= PRINT LEADERBOARD =================

    display_columns = [

        "Experiment",

        "Model",

        "MAE",

        "RMSE",

        "R2",

        "RMSE_Improvement_Percent",

        "Training_Seconds",

        "Negative_Predictions",
    ]

    print("\n" + "=" * 80)

    print("AEGIS - BASELINE MODEL LEADERBOARD")

    print("=" * 80)

    print(

        results_df[display_columns].to_string(

            index=False,

            float_format=lambda x: f"{x:,.4f}"

        )
    )

    print("\nBEST VALIDATION MODEL PER EXPERIMENT")

    best_models = (

        results_df

        .sort_values("RMSE")

        .groupby("Experiment")

        .head(1)
    )

    print(

        best_models[

            ["Experiment", "Model", "RMSE", "R2"]

        ].to_string(index=False)
    )

    print("\n" + "=" * 60)

    print("BASELINE TRAINING COMPLETE")

    print("=" * 60)

    print("Models trained:", len(results_df))

    print("Evaluation period: 2024")

    print("Reserved 2025 test evaluation: NOT PERFORMED")

    print("System status: READY FOR ADVANCED MODELS")


if __name__ == "__main__":

    main()