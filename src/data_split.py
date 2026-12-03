"""
AEGIS - Cybersecurity Financial Impact Intelligence

Chronological dataset splitting and leakage prevention.
"""

import json

import pandas as pd

from src.config import (
    COMPARISON_DATASET,
    POST_INCIDENT_DATASET,
    REPORT_DIR,
    TRAIN_END_YEAR,
    VALIDATION_YEAR,
    TEST_YEAR,
)

from src.data_loader import load_dataset


def chronological_split(df):

    train = df.loc[
        df["Year"] <= TRAIN_END_YEAR
    ].copy()

    validation = df.loc[
        df["Year"] == VALIDATION_YEAR
    ].copy()

    test = df.loc[
        df["Year"] == TEST_YEAR
    ].copy()

    splits = {
        "train": train,
        "validation": validation,
        "test": test,
    }

    for name, subset in splits.items():

        if subset.empty:
            raise ValueError(
                f"Empty dataset split: {name}"
            )

        splits[name] = (
            subset
            .sort_values(["Date", "Incident_ID"])
            .reset_index(drop=True)
        )

    validate_splits(df, splits)

    return splits


def validate_splits(df, splits):

    train = splits["train"]
    validation = splits["validation"]
    test = splits["test"]

    # Verify that every observation is accounted for.

    total_records = sum(
        len(subset)
        for subset in splits.values()
    )

    if total_records != len(df):

        raise ValueError(
            "Records lost during splitting."
        )

    # Verify that no incident appears in multiple splits.

    train_ids = set(train["Incident_ID"])

    validation_ids = set(
        validation["Incident_ID"]
    )

    test_ids = set(test["Incident_ID"])

    if train_ids & validation_ids:
        raise ValueError("Train-validation overlap.")

    if train_ids & test_ids:
        raise ValueError("Train-test overlap.")

    if validation_ids & test_ids:
        raise ValueError("Validation-test overlap.")

    # Verify chronological separation.

    if train["Date"].max() >= validation["Date"].min():

        raise ValueError(
            "Training and validation dates overlap."
        )

    if validation["Date"].max() >= test["Date"].min():

        raise ValueError(
            "Validation and testing dates overlap."
        )

    print("Record preservation: PASSED")
    print("Incident overlap verification: PASSED")
    print("Chronological separation: PASSED")


def validate_experiment_alignment(
    early_splits,
    post_splits
):

    for split_name in early_splits:

        early = early_splits[split_name]

        post = post_splits[split_name]

        pd.testing.assert_series_equal(
            early["Incident_ID"],
            post["Incident_ID"],
            check_dtype=False
        )

        pd.testing.assert_series_equal(
            early["Loss"],
            post["Loss"],
            check_dtype=False,
            check_exact=True
        )

        print(
            f"{split_name.upper()} alignment: PASSED"
        )


def summarize_splits(splits):

    summary = []

    total = sum(
        len(subset)
        for subset in splits.values()
    )

    for name, subset in splits.items():

        summary.append({

            "Split": name,

            "Records": len(subset),

            "Percentage": round(
                len(subset) / total * 100,
                2
            ),

            "Start_Date": str(
                subset["Date"].min().date()
            ),

            "End_Date": str(
                subset["Date"].max().date()
            ),

            "Part2_Records": int(
                subset["Source"].eq("part2").sum()
            ),

            "Part3_Records": int(
                subset["Source"].eq("part3").sum()
            ),
        })

    return summary


def main():

    print("=" * 60)
    print("AEGIS - CHRONOLOGICAL SPLITTING ENGINE")
    print("=" * 60)

    early = load_dataset(COMPARISON_DATASET)

    post = load_dataset(POST_INCIDENT_DATASET)

    print("\nEXPERIMENT A - EARLY PREDICTION")

    early_splits = chronological_split(early)

    print("\nEXPERIMENT B - POST-INCIDENT ESTIMATION")

    post_splits = chronological_split(post)

    print("\nEXPERIMENT ALIGNMENT")

    validate_experiment_alignment(
        early_splits,
        post_splits
    )

    summary = summarize_splits(post_splits)

    summary_df = pd.DataFrame(summary)

    print("\nCHRONOLOGICAL SPLIT SUMMARY")

    print(
        summary_df.to_string(index=False)
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    summary_df.to_csv(
        REPORT_DIR / "temporal_split_summary.csv",
        index=False
    )

    with open(
        REPORT_DIR / "temporal_split_report.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            {
                "splits": summary,
                "incident_id_overlap": False,
                "chronological_overlap": False,
                "experiment_alignment": "PASSED"
            },
            file,
            indent=4
        )

    print("\n" + "=" * 60)
    print("CHRONOLOGICAL SPLITTING COMPLETE")
    print("=" * 60)

    print("System status: READY FOR PREPROCESSING")


if __name__ == "__main__":
    main()