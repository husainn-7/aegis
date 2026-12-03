"""
AEGIS - Cybersecurity Financial Impact Intelligence

Production-style inference and uncertainty engine
for experimental financial loss estimation.
"""

import json
import math

import joblib
import pandas as pd

from src.config import MODEL_DIR, REPORT_DIR


class AegisInference:

    def __init__(self):

        self.model = joblib.load(
            MODEL_DIR / "ablation_numerical_only.joblib"
        )

        self.early_model = joblib.load(
            MODEL_DIR / "early_dummy_mean.joblib"
        )

        with open(
            REPORT_DIR / "uncertainty_calibration.json",
            encoding="utf-8"
        ) as file:

            self.calibration = json.load(file)

        self.intercept = float(
            self.model.intercept_
        )

        self.ransom_coefficient = float(
            self.model.coef_[0]
        )

        self.downtime_coefficient = float(
            self.model.coef_[1]
        )

    # ================= INPUT VALIDATION =================

    @staticmethod
    def validate_input(value, name):

        if isinstance(value, bool):

            raise ValueError(
                f"{name} must be numerical."
            )

        try:

            value = float(value)

        except (TypeError, ValueError):

            raise ValueError(
                f"{name} must be numerical."
            )

        if not math.isfinite(value):

            raise ValueError(
                f"{name} must be finite."
            )

        if value < 0:

            raise ValueError(
                f"{name} cannot be negative."
            )

        return value

    # ================= EARLY ESTIMATION =================

    def predict_early(self):

        regressor = (
            self.early_model
            .named_steps["regressor"]
        )

        estimate = float(
            regressor.constant_.ravel()[0]
        )

        return {

            "model": "Dummy Mean",

            "estimated_loss": estimate,

            "warning": (
                "Incident metadata did not outperform "
                "the mean baseline. This is a historical "
                "reference, not a personalised prediction."
            ),
        }

    # ================= POST-INCIDENT ESTIMATION =================

    def predict(self, ransom, downtime):

        ransom = self.validate_input(
            ransom,
            "Ransom"
        )

        downtime = self.validate_input(
            downtime,
            "Downtime"
        )

        features = pd.DataFrame([{

            "Ransom": ransom,

            "DownTime": downtime,
        }])

        prediction = float(
            self.model.predict(features)[0]
        )

        if not math.isfinite(prediction):

            raise ValueError(
                "Prediction exceeds numerical limits."
            )

        intervals = {}

        for level in [90, 95]:

            threshold = self.calibration[
                f"absolute_error_p{level}"
            ]

            intervals[str(level)] = {

                "lower": max(
                    0.0,
                    prediction - threshold
                ),

                "upper": prediction + threshold,

                "threshold": threshold,
            }

        contributions = {

            "Intercept": self.intercept,

            "Ransom": (
                ransom * self.ransom_coefficient
            ),

            "Downtime": (
                downtime * self.downtime_coefficient
            ),
        }

        return {

            "model": "Numerical Linear Regression",

            "ransom": ransom,

            "downtime": downtime,

            "estimated_loss": prediction,

            "intervals": intervals,

            "contributions": contributions,

            "currency": "Unconfirmed",

            "warning": (
                "Experimental estimate based on supplied "
                "datasets. Real-world validity is unverified. "
                "Inputs outside the training distribution "
                "may produce unreliable estimates."
            ),
        }


# ================= CLI DEMONSTRATION =================

def main():

    engine = AegisInference()

    print("=" * 60)
    print("AEGIS - FINANCIAL IMPACT INFERENCE ENGINE")
    print("=" * 60)

    early = engine.predict_early()

    print("\nEARLY INCIDENT REFERENCE")

    print(
        f"Historical mean: "
        f"{early['estimated_loss']:,.2f}"
    )

    print(early["warning"])

    scenarios = [

        (5, 2),

        (10, 5),

        (25, 7),

        (50, 10),

        (100, 14),
    ]

    for ransom, downtime in scenarios:

        result = engine.predict(
            ransom,
            downtime
        )

        print("\n" + "-" * 60)

        print(
            f"Ransom: {ransom} thousand "
            f"| Downtime: {downtime} days"
        )

        print(
            f"Estimated loss: "
            f"{result['estimated_loss']:,.2f}"
        )

        for level, interval in (
            result["intervals"].items()
        ):

            print(

                f"{level}% empirical range: "

                f"{interval['lower']:,.2f} - "

                f"{interval['upper']:,.2f}"
            )

    print("\n" + "=" * 60)
    print("INFERENCE ENGINE READY")
    print("=" * 60)


if __name__ == "__main__":
    main()