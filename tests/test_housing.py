import numpy as np
from sklearn.linear_model import LinearRegression

from housing.data import PRICE_CAP, TARGET, add_features, load_housing
from housing.train import build


def test_capped_prices_are_removed():
    frame = load_housing()
    assert len(frame) > 19_000
    assert frame[TARGET].max() < PRICE_CAP


def test_ratios():
    row = add_features(load_housing().head(1)).iloc[0]
    assert row["rooms_per_household"] == row["total_rooms"] / row["households"]
    assert row["people_per_household"] == row["population"] / row["households"]


def test_pipeline_handles_missing_bedrooms_and_beats_the_mean():
    frame = load_housing()
    assert frame["total_bedrooms"].isna().any()
    x, y = frame.drop(columns=TARGET), frame[TARGET]
    pipeline = build(LinearRegression()).fit(x[:15000], y[:15000])
    assert np.isfinite(pipeline.predict(x[15000:])).all()
    assert pipeline.score(x[:15000], y[:15000]) > 0.5


def test_unknown_location_type_does_not_crash():
    frame = load_housing()
    x, y = frame.drop(columns=TARGET), frame[TARGET]
    pipeline = build(LinearRegression()).fit(x, y)
    row = x.head(1).assign(ocean_proximity="LAKE")
    assert np.isfinite(pipeline.predict(row)[0])
