"""
AEGIS - Cybersecurity Financial Impact Intelligence

Advanced nonlinear regression and ensemble benchmarking.
"""

import os

import numpy as np
import pandas as pd

from sklearn.tree import DecisionTreeRegressor

from sklearn.ensemble import (
    RandomForestRegressor,
    HistGradientBoostingRegressor,
)

from xgboost import XGBRegressor

from src.config import (
    COMPARISON_DATASET,
    POST_INCIDENT_DATASET,
    MODEL_DIR,
    REPORT_DIR,
    RANDOM_STATE,
)

from src.data_loader import load_dataset

from src.data_split import (
    chronological_split,
    validate_experiment_alignment,
)

from src.preprocessing import extract_features_target

from src.train_baselines import train_model


# ================= CPU CONFIGURATION =================

CPU_THREADS = min(
    4,
    os.cpu_count() or 1
)


# ================= ADVANCED MODEL REGISTRY =================

def get_advanced_models():

    return {

        "Decision_Tree": DecisionTreeRegressor(

            max_depth=10,

            min_samples_split=40,

            min_samples_leaf=20,

            random_state=RANDOM_STATE,
        ),

        "Random_Forest": RandomForestRegressor(

            n_estimators=60,

            max_depth=12,

            min_samples_leaf=10,

            max_features=0.8,

            max_samples=0.7,

            n_jobs=CPU_THREADS,

            random_state=RANDOM_STATE,
        ),

        "Hist_Gradient_Boosting":
            HistGradientBoostingRegressor(

                max_iter=200,

                learning_rate=0.05,

                max_leaf_nodes=31,

                min_samples_leaf=30,

                l2_regularization=1.0,

                early_stopping=False,

                random_state=RANDOM_STATE,
            ),

        "XGBoost": XGBRegressor(

            objective="reg:squarederror",

            n_estimators=200,

            max_depth=6,

            learning_rate=0.05,

            subsample=0.8,

            colsample_bytree=0.8,

            reg_alpha=0.1,

            reg_lambda=1.0,

            tree_method="hist",

            n_jobs=CPU_THREADS,

            random_state=RANDOM_STATE,

            verbosity=0,
        ),
    }


# ================= EXPERIMENT ENGINE =================

def run_advanced_experiment(
    experiment,
    splits
):

    print("\n" + "=" * 60)
    print(
        f"ADVANCED EXPERIMENT: "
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

    print(
        f"Training records: {len(X_train):,}"
    )

    print(
        f"Validation records: "
        f"{len(X_validation):,}"
    )

    print(
        f"Predictive features: "
        f"{X_train.shape[1]}"
    )

    results = []

    for model_name, estimator in (
        get_advanced_models().items()
    ):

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


# ================= COMBINED BENCHMARK =================

def create_combined_benchmark(
    advanced_results
):

    baseline_path = (
        REPORT_DIR / "baseline_benchmark.csv"
    )

    if not baseline_path.exists():

        raise FileNotFoundError(
            "Run baseline training first."
        )

    baseline = pd.read_csv(
        baseline_path
    )

    advanced = pd.DataFrame(
        advanced_results
    )

    combined = pd.concat(

        [baseline, advanced],

        ignore_index=True
    )

    for experiment in combined[
        "Experiment"
    ].unique():

        mask = combined[
            "Experiment"
        ].eq(experiment)

        baseline_rmse = combined.loc[

            mask
            & combined["Model"].eq("Dummy_Mean"),

            "RMSE"

        ].iloc[0]

        combined.loc[

            mask,

            "RMSE_Improvement_Percent"

        ] = (

            100 * (

                1
                - combined.loc[mask, "RMSE"]
                / baseline_rmse

            )

            if baseline_rmse > 0

            else np.nan
        )

    combined = combined.sort_values(

        ["Experiment", "RMSE"],

        ascending=[True, True]

    ).reset_index(drop=True)

    combined["Rank"] = (

        combined.groupby("Experiment")

        .cumcount() + 1
    )

    return advanced, combined


# ================= MAIN TRAINING ENGINE =================

def main():

    print("=" * 60)
    print("AEGIS - ADVANCED REGRESSION ENGINE")
    print("=" * 60)

    print(
        f"Configured estimator threads: "
        f"{CPU_THREADS}"
    )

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

    early_splits = chronological_split(
        early
    )

    post_splits = chronological_split(
        post
    )

    validate_experiment_alignment(

        early_splits,

        post_splits
    )

    results = []

    results.extend(

        run_advanced_experiment(

            "early",

            early_splits
        )
    )

    results.extend(

        run_advanced_experiment(

            "post_incident",

            post_splits
        )
    )

    advanced, combined = (
        create_combined_benchmark(results)
    )

    # ================= EXPORT =================

    advanced.to_csv(

        REPORT_DIR / "advanced_benchmark.csv",

        index=False
    )

    combined.to_csv(

        REPORT_DIR / "combined_benchmark.csv",

        index=False
    )

    combined.to_json(

        REPORT_DIR / "combined_benchmark.json",

        orient="records",

        indent=4
    )

    # ================= LEADERBOARD =================

    columns = [

        "Experiment",

        "Rank",

        "Model",

        "MAE",

        "RMSE",

        "R2",

        "RMSE_Improvement_Percent",

        "Training_Seconds",

        "Negative_Predictions",
    ]

    print("\n" + "=" * 100)

    print("AEGIS - COMPLETE MODEL LEADERBOARD")

    print("=" * 100)

    print(

        combined[columns].to_string(

            index=False,

            float_format=lambda x: f"{x:,.4f}"
        )
    )

    best_models = combined.loc[
        combined["Rank"].eq(1)
    ]

    print("\nBEST MODEL PER EXPERIMENT")

    print(

        best_models[

            [
                "Experiment",
                "Model",
                "MAE",
                "RMSE",
                "R2"
            ]

        ].to_string(index=False)
    )

    print("\n" + "=" * 60)

    print("ADVANCED TRAINING COMPLETE")

    print("=" * 60)

    print(
        "Advanced models trained:",
        len(advanced)
    )

    print(
        "Total trained pipelines:",
        len(combined)
    )

    print("Evaluation period: 2024")

    print(
        "Reserved 2025 test evaluation: "
        "NOT PERFORMED"
    )

    print(
        "System status: "
        "READY FOR MODEL ANALYSIS"
    )


if __name__ == "__main__":

    main()