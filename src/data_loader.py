"""
AEGIS - Cybersecurity Financial Impact Intelligence

Dataset loading and structural validation.
"""

import json

import numpy as np
import pandas as pd

from src.config import (
    EARLY_DATASET,
    POST_INCIDENT_DATASET,
    COMPARISON_DATASET,
    REPORT_DIR,
    TARGET,
    IDENTIFIER_COLUMNS,
    EARLY_FEATURES,
    POST_INCIDENT_FEATURES,
    EXPECTED_RECORDS,
)


def load_dataset(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    df = pd.read_csv(path)

    df["Date"] = pd.to_datetime(
        df["Date"],
        format="%Y-%m-%d",
        errors="raise"
    )

    return df


def validate_dataset(df, name, features):

    print("\n" + "=" * 60)
    print(f"VALIDATING: {name.upper()}")
    print("=" * 60)

    required_columns = set(
        IDENTIFIER_COLUMNS
        + features
        + [TARGET]
    )

    missing_columns = (
        required_columns - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    unexpected_columns = (
        set(df.columns) - required_columns
    )

    if unexpected_columns:
        raise ValueError(
            f"Unexpected columns: {unexpected_columns}"
        )

    # ================= RECORD COUNT =================

    expected = EXPECTED_RECORDS[name]

    if len(df) != expected:
        raise ValueError(
            f"Expected {expected:,} records, "
            f"received {len(df):,}"
        )

    # ================= IDENTIFIER VALIDATION =================

    if df["Incident_ID"].isna().any():
        raise ValueError("Missing incident identifiers.")

    duplicate_ids = int(
        df["Incident_ID"].duplicated().sum()
    )

    if duplicate_ids:
        raise ValueError(
            f"Duplicate incident IDs: {duplicate_ids}"
        )

    # ================= TARGET VALIDATION =================

    if df[TARGET].isna().any():
        raise ValueError(
            "Missing regression target values."
        )

    if not np.isfinite(
        df[TARGET].to_numpy()
    ).all():
        raise ValueError(
            "Non-finite target values."
        )

    if (df[TARGET] < 0).any():
        raise ValueError(
            "Negative target values."
        )

    # ================= DATE VALIDATION =================

    if df["Date"].isna().any():
        raise ValueError("Invalid dates.")

    if not df["Year"].eq(
        df["Date"].dt.year
    ).all():
        raise ValueError(
            "Year and Date mismatch."
        )

    if not df["Month"].eq(
        df["Date"].dt.month
    ).all():
        raise ValueError(
            "Month and Date mismatch."
        )

    if not df["Day"].eq(
        df["Date"].dt.day
    ).all():
        raise ValueError(
            "Day and Date mismatch."
        )

    if not df["Quarter"].eq(
        df["Date"].dt.quarter
    ).all():
        raise ValueError(
            "Quarter and Date mismatch."
        )

    # ================= SOURCE VALIDATION =================

    valid_sources = {"part2", "part3"}

    if not df["Source"].isin(
        valid_sources
    ).all():
        raise ValueError(
            "Unexpected or missing data source."
        )

    if not df["Year"].between(
        2020, 2025
    ).all():
        raise ValueError(
            "Unexpected observation year."
        )

    # ================= NUMERICAL FEATURES =================

    for column in ["Ransom", "DownTime"]:

        if column not in df.columns:
            continue

        if df[column].isna().any():
            raise ValueError(
                f"Missing values in {column}"
            )

        if not np.isfinite(
            df[column].to_numpy()
        ).all():
            raise ValueError(
                f"Non-finite values in {column}"
            )

        if (df[column] < 0).any():
            raise ValueError(
                f"Negative values in {column}"
            )

    # ================= DATA QUALITY SUMMARY =================

    missing_values = {
        column: int(count)
        for column, count
        in df.isna().sum().items()
        if count > 0
    }

    report = {
        "dataset": name,
        "records": len(df),
        "columns": len(df.columns),
        "duplicate_ids": duplicate_ids,
        "earliest_date": str(
            df["Date"].min().date()
        ),
        "latest_date": str(
            df["Date"].max().date()
        ),
        "missing_values": missing_values,
        "source_distribution": {
            str(key): int(value)
            for key, value
            in df["Source"].value_counts().items()
        },
        "status": "PASSED",
    }

    print(f"Records: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print(f"Duplicate IDs: {duplicate_ids}")
    print("Target validation: PASSED")
    print("Temporal validation: PASSED")
    print("Source validation: PASSED")
    print("Numerical validation: PASSED")

    print("\nMissing predictor values:")

    if missing_values:
        for column, count in missing_values.items():
            print(f"  {column}: {count:,}")
    else:
        print("  None")

    print("\nSource distribution:")
    print(df["Source"].value_counts())

    print("\nDataset validation: PASSED")

    return report


def validate_matched_cohort(
    early,
    post_incident,
    comparison
):

    print("\n" + "=" * 60)
    print("MATCHED COHORT VALIDATION")
    print("=" * 60)

    shared_columns = list(comparison.columns)

    post_sorted = (
        post_incident[shared_columns]
        .sort_values("Incident_ID")
        .reset_index(drop=True)
    )

    comparison_sorted = (
        comparison
        .sort_values("Incident_ID")
        .reset_index(drop=True)
    )

    pd.testing.assert_frame_equal(
        post_sorted,
        comparison_sorted,
        check_dtype=False,
        check_exact=True
    )

    early_subset = (
        early[
            early["Incident_ID"].isin(
                comparison["Incident_ID"]
            )
        ][shared_columns]
        .sort_values("Incident_ID")
        .reset_index(drop=True)
    )

    pd.testing.assert_frame_equal(
        early_subset,
        comparison_sorted,
        check_dtype=False,
        check_exact=True
    )

    print("Incident identifiers: MATCH")
    print("Shared feature values: MATCH")
    print("Regression targets: MATCH")
    print("Early dataset membership: VERIFIED")

    print(
        f"Matched observations: "
        f"{len(comparison):,}"
    )

    print("Matched cohort validation: PASSED")


def main():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)
    print("AEGIS - DATA INTELLIGENCE ENGINE")
    print("=" * 60)

    early = load_dataset(EARLY_DATASET)

    post_incident = load_dataset(
        POST_INCIDENT_DATASET
    )

    comparison = load_dataset(
        COMPARISON_DATASET
    )

    reports = []

    reports.append(
        validate_dataset(
            early,
            "early",
            EARLY_FEATURES
        )
    )

    reports.append(
        validate_dataset(
            post_incident,
            "post_incident",
            POST_INCIDENT_FEATURES
        )
    )

    reports.append(
        validate_dataset(
            comparison,
            "comparison",
            EARLY_FEATURES
        )
    )

    validate_matched_cohort(
        early,
        post_incident,
        comparison
    )

    output = {
        "datasets": reports,
        "matched_cohort_status": "PASSED",
    }

    report_path = (
        REPORT_DIR / "dataset_validation.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            output,
            file,
            indent=4
        )

    print("\n" + "=" * 60)
    print("AEGIS DATA VALIDATION COMPLETE")
    print("=" * 60)

    print(f"Report saved: {report_path}")
    print("System status: READY")


if __name__ == "__main__":
    main()