import numpy as np
import pandas as pd
import pytest

from stock_prediction.data import clean, load_csv, synthetic
from stock_prediction.features import TECHNICAL, build_dataset, rsi, technical_features
from stock_prediction.models import NAIVE, run_experiment, score


@pytest.fixture(scope="module")
def prices():
    return synthetic(600)


@pytest.fixture(scope="module")
def result(prices):
    return run_experiment(prices)


def test_target_is_the_next_days_close(prices):
    data = build_dataset(prices)
    assert data["Next_Close"].iloc[0] == prices["Close"].shift(-1).loc[data.index[0]]
    assert np.isnan(data["Next_Close"].iloc[-1])
    assert data.index[-1] == prices.index[-1]


def test_features_do_not_look_ahead(prices):
    """Changing the future must not change features already computed."""
    changed = prices.copy()
    changed.iloc[400:] *= 3
    pd.testing.assert_frame_equal(technical_features(prices).iloc[:400],
                                  technical_features(changed).iloc[:400])


def test_technical_features_ignore_price_level(prices):
    scaled = prices.copy()
    scaled[["Open", "High", "Low", "Close"]] *= 10
    pd.testing.assert_frame_equal(technical_features(prices), technical_features(scaled))


def test_rsi_limits():
    rising = pd.Series(np.arange(1.0, 40.0))
    assert rsi(rising).iloc[-1] == 100
    assert rsi(rising[::-1].reset_index(drop=True)).iloc[-1] == 0
    assert rsi(pd.Series(np.ones(40))).iloc[-1] == 50


def test_split_is_chronological(result, prices):
    data = build_dataset(prices).dropna()
    assert result.split_date == data.index[result.n_train]
    assert len(result.predictions) + result.n_train == len(data)


def test_test_prices_do_not_affect_training(prices, result):
    """Models and tuned alphas must come from the training period only."""
    changed = prices.copy()
    changed.loc[changed.index > result.split_date] *= 2
    other = run_experiment(changed)
    assert other.alphas == result.alphas
    for setup, coefs in result.coefficients.items():
        pd.testing.assert_frame_equal(coefs, other.coefficients[setup])


def test_result_contents(result):
    assert len(result.metrics) == 7
    assert result.metrics.loc[NAIVE, "RMSE_vs_Naive_%"] == 0
    assert list(result.coefficients["Return"].index) == TECHNICAL
    assert (result.forecast > 0).all()


def test_no_real_edge_on_a_random_walk(result):
    """A large gain over the baseline on random data would mean information is leaking."""
    assert result.metrics["RMSE_vs_Naive_%"].min() > -5


def test_score_direction():
    today = pd.Series([10.0, 10.0])
    actual = pd.Series([11.0, 9.0])
    assert score(actual, pd.Series([12.0, 12.0]), today)["Direction_Accuracy"] == 0.5
    assert np.isnan(score(actual, today, today)["Direction_Accuracy"])


def test_clean_handles_yfinance_columns_and_bad_rows(prices):
    raw = pd.concat([prices, prices.iloc[[5]]])
    raw.iloc[3, 0] = np.nan
    raw.columns = pd.MultiIndex.from_product([raw.columns, ["GOOGL"]])
    assert len(clean(raw)) == len(prices) - 1


def test_clean_reports_missing_columns(prices):
    with pytest.raises(ValueError, match="Volume"):
        clean(prices.drop(columns="Volume"))


def test_too_little_data_is_rejected():
    with pytest.raises(ValueError, match="at least 200"):
        run_experiment(synthetic(150))


def test_csv_round_trip(prices, tmp_path):
    prices.to_csv(tmp_path / "p.csv")
    pd.testing.assert_frame_equal(load_csv(tmp_path / "p.csv"), prices, check_freq=False)
