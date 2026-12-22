"""Predict the median house value of one district.

Usage: python -m housing.predict --income 4.5 --latitude 37.8 --longitude -122.2
"""
import argparse

import joblib
import pandas as pd

from .train import MODEL_PATH

PROXIMITY = ["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"]


def predict(**district):
    """Take the dataset's column names as keywords and return US dollars."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError("No trained model yet. Run: python -m housing.train")
    return float(joblib.load(MODEL_PATH).predict(pd.DataFrame([district]))[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--income", type=float, required=True, help="median income in $10,000s")
    parser.add_argument("--latitude", type=float, required=True)
    parser.add_argument("--longitude", type=float, required=True)
    parser.add_argument("--age", type=float, default=29, help="median house age in years")
    parser.add_argument("--rooms", type=float, default=2100, help="total rooms in the district")
    parser.add_argument("--bedrooms", type=float, default=430)
    parser.add_argument("--population", type=float, default=1170)
    parser.add_argument("--households", type=float, default=410)
    parser.add_argument("--proximity", choices=PROXIMITY, default="NEAR BAY")
    args = parser.parse_args()
    try:
        value = predict(
            longitude=args.longitude,
            latitude=args.latitude,
            housing_median_age=args.age,
            total_rooms=args.rooms,
            total_bedrooms=args.bedrooms,
            population=args.population,
            households=args.households,
            median_income=args.income,
            ocean_proximity=args.proximity,
        )
    except FileNotFoundError as error:
        raise SystemExit(str(error))
    print(f"Predicted median house value: ${value:,.0f}")


if __name__ == "__main__":
    main()
