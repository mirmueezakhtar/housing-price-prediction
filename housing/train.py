"""Compare three regressors, save the best one and draw the plots.

Usage: python -m housing.train
"""
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from .data import ROOT, TARGET, add_features, load_housing

MODEL_PATH = ROOT / "models" / "housing.joblib"
REPORT_DIR = ROOT / "results"
SEED = 42


def build(model):
    """Features, imputing, scaling and the model in one pipeline.

    Everything is fitted on training rows only, so nothing leaks from the
    test set.
    """
    prepare = ColumnTransformer(
        [
            (
                "numbers",
                make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                make_column_selector(dtype_include="number"),
            ),
            (
                "category",
                OneHotEncoder(handle_unknown="ignore"),
                ["ocean_proximity"],
            ),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline(
        [
            ("features", FunctionTransformer(add_features)),
            ("prepare", prepare),
            ("model", model),
        ]
    )


def candidates():
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(min_samples_leaf=10, random_state=SEED),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, min_samples_leaf=2, max_features=0.5, n_jobs=-1, random_state=SEED
        ),
    }


def plot_exploration(frame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].hist(frame[TARGET] / 1000, bins=50, color="#2f6f8f")
    axes[0].set(title="House values", xlabel="Median value ($1000s)", ylabel="Districts")
    points = axes[1].scatter(
        frame["longitude"], frame["latitude"], c=frame[TARGET] / 1000, s=4, cmap="viridis"
    )
    axes[1].set(title="Prices are highest near the coast", xlabel="Longitude", ylabel="Latitude")
    fig.colorbar(points, ax=axes[1], label="Median value ($1000s)")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "exploration.png", dpi=130)
    plt.close(fig)


def plot_results(name, pipeline, actual, predicted):
    fig, axis = plt.subplots(figsize=(5.6, 5.4))
    axis.scatter(actual / 1000, predicted / 1000, s=5, alpha=0.3, color="#2f6f8f")
    axis.plot([0, 500], [0, 500], color="#c0392b", linewidth=1.5, label="Perfect prediction")
    axis.set(title=f"{name}: test set", xlabel="Actual ($1000s)", ylabel="Predicted ($1000s)")
    axis.legend()
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "predicted_vs_actual.png", dpi=130)
    plt.close(fig)

    model = pipeline.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        names = pipeline.named_steps["prepare"].get_feature_names_out()
        top = pd.Series(model.feature_importances_, index=names).nlargest(10)[::-1]
        fig, axis = plt.subplots(figsize=(7, 4.6))
        axis.barh(top.index, top.values, color="#2f6f8f")
        axis.set(title="Most important features", xlabel="Importance")
        fig.tight_layout()
        fig.savefig(REPORT_DIR / "feature_importance.png", dpi=130)
        plt.close(fig)


def main():
    REPORT_DIR.mkdir(exist_ok=True)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    frame = load_housing()
    plot_exploration(frame)

    features, target = frame.drop(columns=TARGET), frame[TARGET]
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=SEED
    )

    results, fitted = {}, {}
    print(f"{'Model':<20}{'CV R2':>8}{'R2':>8}{'MAE':>10}{'RMSE':>10}")
    for name, model in candidates().items():
        pipeline = build(model)
        cv_r2 = cross_val_score(pipeline, x_train, y_train, cv=5, scoring="r2").mean()
        pipeline.fit(x_train, y_train)
        predicted = pipeline.predict(x_test)
        fitted[name] = (pipeline, predicted)
        row = {
            "cv_r2": round(float(cv_r2), 4),
            "r2": round(r2_score(y_test, predicted), 4),
            "mae": round(float(mean_absolute_error(y_test, predicted))),
            "rmse": round(float(root_mean_squared_error(y_test, predicted))),
        }
        results[name] = row
        print(f"{name:<20}{row['cv_r2']:>8.4f}{row['r2']:>8.4f}{row['mae']:>10,}{row['rmse']:>10,}")

    # Chosen on cross-validation, not on the test score.
    best = max(results, key=lambda name: results[name]["cv_r2"])
    pipeline, predicted = fitted[best]
    plot_results(best, pipeline, y_test, predicted)
    joblib.dump(pipeline, MODEL_PATH, compress=3)
    report = {"rows": len(frame), "test_rows": len(x_test), "best_model": best, "results": results}
    (REPORT_DIR / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved {best} to {MODEL_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
