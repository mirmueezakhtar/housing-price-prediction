"""Load, clean and extend the California housing data."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "housing.csv"
TARGET = "median_house_value"
PRICE_CAP = 500_001


def add_features(frame):
    """Add per-household ratios.

    Raw totals mostly say how big a district is. Rooms per household or
    people per household say more about the homes themselves.
    """
    frame = frame.copy()
    frame["rooms_per_household"] = frame["total_rooms"] / frame["households"]
    frame["bedrooms_per_room"] = frame["total_bedrooms"] / frame["total_rooms"]
    frame["people_per_household"] = frame["population"] / frame["households"]
    return frame


def load_housing(path=DATA_PATH):
    """Return the cleaned frame.

    Prices above $500,000 were recorded as 500,001 in the census, so the
    real value of those districts is unknown. They are removed.
    """
    frame = pd.read_csv(path).drop_duplicates()
    return frame[frame[TARGET] < PRICE_CAP].reset_index(drop=True)
