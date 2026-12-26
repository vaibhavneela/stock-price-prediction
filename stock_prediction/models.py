"""Model definitions, training and evaluation."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import COLUMNS
from .features import TECHNICAL, build_dataset

NAIVE = "Naive (tomorrow = today)"


@dataclass
class Spec:
    features: list[str]
    target: str
    ridge_alphas: np.ndarray
    lasso_alphas: np.ndarray


# "Price": the original setup, raw OHLCV in and tomorrow's price out.
# "Return": the improved setup, technical indicators in and tomorrow's log return out.
# The Lasso grids differ because its useful alpha range depends on the scale of the target.
SPECS = {
    "Price": Spec(COLUMNS, "Next_Close", np.logspace(-3, 3, 13), np.logspace(-2, 1, 10)),
    "Return": Spec(TECHNICAL, "Next_Return", np.logspace(0, 5, 11), np.logspace(-5, -2, 13)),
}


@dataclass
class Result:
    metrics: pd.DataFrame  # one row per model, on the test set
    predictions: pd.DataFrame  # test-set prices: Actual, the naive baseline and every model
    coefficients: dict[str, pd.DataFrame]  # per setup, standardised coefficients
    alphas: dict[str, float]  # chosen regularisation strengths
    forecast: pd.Series  # predicted close for the next trading day
    last_date: pd.Timestamp
    last_close: float
    split_date: pd.Timestamp
    n_train: int


def make_models(spec: Spec, cv_splits: int = 5) -> dict:
    """Scaling sits inside the pipeline, so each CV fold is scaled on its own past only."""
    cv = TimeSeriesSplit(n_splits=cv_splits)

    def tuned(model, name, alphas):
        return GridSearchCV(make_pipeline(StandardScaler(), model), {f"{name}__alpha": alphas},
                            scoring="neg_mean_squared_error", cv=cv)

    return {
        "Linear": make_pipeline(StandardScaler(), LinearRegression()),
        "Ridge": tuned(Ridge(), "ridge", spec.ridge_alphas),
        "Lasso": tuned(Lasso(max_iter=100_000), "lasso", spec.lasso_alphas),
    }


def to_price(prediction: np.ndarray, spec: Spec, close: pd.Series) -> np.ndarray:
    """Convert a model's raw output to a price, so every model is scored in the same units."""
    if spec.target == "Next_Return":
        return close.to_numpy() * np.exp(prediction)
    return np.asarray(prediction)


def score(actual: pd.Series, predicted: pd.Series, today: pd.Series) -> dict[str, float]:
    """Price errors, plus how often the predicted direction (up or down) was right."""
    move = np.sign(predicted - today)
    direction = np.nan if (move == 0).all() else (move == np.sign(actual - today)).mean()
    return {
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "MAE": float(mean_absolute_error(actual, predicted)),
        "R2": float(r2_score(actual, predicted)),
        "Direction_Accuracy": float(direction),
    }


def run_experiment(prices: pd.DataFrame, test_size: float = 0.2) -> Result:
    """Train on the oldest data, test on the newest, and compare against the naive baseline."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    data = build_dataset(prices)
    latest = data.iloc[[-1]]
    labelled = data.dropna()
    if len(labelled) < 200:
        raise ValueError(f"Only {len(labelled)} usable rows; at least 200 are needed (about 1 year"
                         " of prices, after the 50-day average has warmed up).")

    split = int(len(labelled) * (1 - test_size))
    train, test = labelled.iloc[:split], labelled.iloc[split:]

    predictions = pd.DataFrame({"Actual": test["Next_Close"], NAIVE: test["Close"]})
    coefficients, alphas, forecast = {}, {}, {}
    for setup, spec in SPECS.items():
        coefs = {}
        for name, model in make_models(spec).items():
            label = f"{name} ({setup.lower()})"
            model.fit(train[spec.features], train[spec.target])
            predictions[label] = to_price(model.predict(test[spec.features]), spec, test["Close"])
            forecast[label] = to_price(model.predict(latest[spec.features]), spec,
                                       latest["Close"])[0]
            best = getattr(model, "best_estimator_", model)
            coefs[name] = best[-1].coef_
            if hasattr(model, "best_params_"):
                alphas[label] = float(next(iter(model.best_params_.values())))
        coefficients[setup] = pd.DataFrame(coefs, index=spec.features)

    metrics = pd.DataFrame({
        name: score(predictions["Actual"], predictions[name], test["Close"])
        for name in predictions.columns.drop("Actual")
    }).T
    metrics["RMSE_vs_Naive_%"] = 100 * (metrics["RMSE"] / metrics.loc[NAIVE, "RMSE"] - 1)
    # Always guessing "up" is the bar that direction accuracy has to clear.
    metrics.attrs["up_days"] = float((test["Next_Close"] > test["Close"]).mean())

    return Result(metrics, predictions, coefficients, alphas, pd.Series(forecast),
                  latest.index[0], float(latest["Close"].iloc[0]), test.index[0], len(train))
