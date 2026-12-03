import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    get_features,
    build_preprocessor,
    extract_features_target,
)


@pytest.fixture
def sample_data():

    return pd.DataFrame({

        "Incident_ID": [1, 2, 3],

        "Source": ["part2", "part2", "part3"],

        "Date": pd.to_datetime([
            "2023-01-01",
            "2023-01-02",
            "2023-01-03"
        ]),

        "Country": [
            "Malaysia",
            "Germany",
            None
        ],

        "Server_Family": [
            "Apache",
            "Nginx",
            "Apache"
        ],

        "Encoding": [
            "UTF-8",
            "ASCII",
            None
        ],

        "DayOfWeek": [
            "Sunday",
            "Monday",
            "Tuesday"
        ],

        "Year": [2023, 2023, 2023],

        "Month": [1, 1, 1],

        "Quarter": [1, 1, 1],

        "Day": [1, 2, 3],

        "Weekend": [True, False, False],

        "Ransom": [5.0, 10.0, 20.0],

        "DownTime": [2, 4, 6],

        "Loss": [8000, 15000, 30000],
    })


def test_early_feature_count():
    assert len(get_features("early")) == 9


def test_post_incident_feature_count():
    assert len(get_features("post_incident")) == 11


def test_invalid_experiment():

    with pytest.raises(ValueError):
        get_features("invalid")


def test_early_excludes_post_incident_features(
    sample_data
):

    X, y = extract_features_target(
        sample_data,
        "early"
    )

    assert "Ransom" not in X.columns
    assert "DownTime" not in X.columns


def test_no_forbidden_features(sample_data):

    X, y = extract_features_target(
        sample_data,
        "post_incident"
    )

    forbidden = {
        "Incident_ID",
        "Source",
        "Date",
        "Loss",
    }

    assert not forbidden.intersection(X.columns)


def test_missing_categories(sample_data):

    X, y = extract_features_target(
        sample_data,
        "early"
    )

    preprocessor = build_preprocessor("early")

    matrix = preprocessor.fit_transform(X)

    assert np.isfinite(matrix).all()
    assert matrix.shape[0] == 3


def test_unseen_category(sample_data):

    X, y = extract_features_target(
        sample_data,
        "early"
    )

    preprocessor = build_preprocessor("early")

    preprocessor.fit(X)

    modified = X.copy()

    modified.loc[0, "Country"] = "Japan"

    matrix = preprocessor.transform(modified)

    assert np.isfinite(matrix).all()


def test_weekend_conversion(sample_data):

    X, y = extract_features_target(
        sample_data,
        "early"
    )

    assert X["Weekend"].tolist() == [1, 0, 0]


def test_target_preservation(sample_data):

    X, y = extract_features_target(
        sample_data,
        "post_incident"
    )

    assert y.tolist() == [8000, 15000, 30000]