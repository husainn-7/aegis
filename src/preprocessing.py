"""
AEGIS - Cybersecurity Financial Impact Intelligence

Feature preprocessing and transformation engine.
"""

import json
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)

from src.config import (
    CATEGORICAL_FEATURES,
    EARLY_FEATURES,
    POST_INCIDENT_FEATURES,
    COMPARISON_DATASET,
    POST_INCIDENT_DATASET,
    REPORT_DIR,
    TARGET,
)

from src.data_loader import load_dataset
from src.data_split import chronological_split


# ================= FEATURE SELECTION =================

def get_features(experiment):

    if experiment == "early":
        return EARLY_FEATURES.copy()

    if experiment == "post_incident":
        return POST_INCIDENT_FEATURES.copy()

    raise ValueError(
        f"Unknown experiment: {experiment}"
    )


# ================= PREPROCESSOR =================

def build_preprocessor(experiment):

    features = get_features(experiment)

    categorical_features = [
        column for column in features
        if column in CATEGORICAL_FEATURES
    ]

    numerical_features = [
        column for column in features
        if column not in categorical_features
    ]

    categorical_pipeline = Pipeline([

        (
            "imputer",
            SimpleImputer(
                strategy="constant",
                fill_value="__MISSING__"
            )
        ),

        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        ),
    ])

    numerical_pipeline = Pipeline([

        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        ),

        (
            "scaler",
            StandardScaler()
        ),
    ])

    return ColumnTransformer(

        transformers=[

            (
                "categorical",
                categorical_pipeline,
                categorical_features
            ),

            (
                "numerical",
                numerical_pipeline,
                numerical_features
            ),
        ],

        remainder="drop"
    )


# ================= FEATURE EXTRACTION =================

def extract_features_target(df, experiment):

    features = get_features(experiment)

    X = df[features].copy()

    for column in CATEGORICAL_FEATURES:

        if column in X.columns:

            X[column] = (
                X[column]
                .astype(object)
                .where(X[column].notna(), np.nan)
            )

    X["Weekend"] = (
        X["Weekend"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({
            "true": 1,
            "false": 0,
            "1": 1,
            "0": 0
        })
    )

    if X["Weekend"].isna().any():

        raise ValueError(
            "Invalid Weekend feature."
        )

    y = df[TARGET].copy()

    forbidden_features = {
        "Loss",
        "Incident_ID",
        "Source",
        "Date",
    }

    if forbidden_features.intersection(X.columns):

        raise ValueError(
            "Forbidden predictive features detected."
        )

    return X, y


# ================= MAIN ENGINE =================

def main():

    print("=" * 60)
    print("AEGIS - FEATURE PREPROCESSING ENGINE")
    print("=" * 60)

    experiments = {
        "early": COMPARISON_DATASET,
        "post_incident": POST_INCIDENT_DATASET,
    }

    reports = []

    for experiment, dataset_path in experiments.items():

        print("\n" + "-" * 60)
        print(f"EXPERIMENT: {experiment.upper()}")
        print("-" * 60)

        df = load_dataset(dataset_path)

        splits = chronological_split(df)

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

        preprocessor = build_preprocessor(
            experiment
        )

        # Fit exclusively on training data.

        train_transformed = (
            preprocessor.fit_transform(X_train)
        )

        # Transform validation using training parameters.

        validation_transformed = (
            preprocessor.transform(X_validation)
        )

        # Verify transformed matrices.

        if not np.isfinite(train_transformed).all():

            raise ValueError(
                "Invalid training matrix."
            )

        if not np.isfinite(validation_transformed).all():

            raise ValueError(
                "Invalid validation matrix."
            )

        feature_names = (
            preprocessor
            .get_feature_names_out()
            .tolist()
        )

        print(
            f"Original features: "
            f"{X_train.shape[1]}"
        )

        print(
            f"Transformed features: "
            f"{train_transformed.shape[1]}"
        )

        print(
            f"Training matrix: "
            f"{train_transformed.shape}"
        )

        print(
            f"Validation matrix: "
            f"{validation_transformed.shape}"
        )

        print("\nEngineered feature names:")

        for feature in feature_names:
            print(f"  {feature}")

        reports.append({

            "experiment": experiment,

            "original_features":
                X_train.shape[1],

            "transformed_features":
                train_transformed.shape[1],

            "training_shape":
                list(train_transformed.shape),

            "validation_shape":
                list(validation_transformed.shape),

            "feature_names": feature_names,

            "fit_on_training_only": True,

            "status": "PASSED",
        })

        print("\nFinite value verification: PASSED")
        print("Preprocessing: PASSED")

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = (
        REPORT_DIR / "preprocessing_report.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            reports,
            file,
            indent=4
        )

    print("\n" + "=" * 60)
    print("FEATURE PREPROCESSING COMPLETE")
    print("=" * 60)

    print(f"Report saved: {report_path}")
    print("System status: READY FOR MODEL TRAINING")


if __name__ == "__main__":
    main()