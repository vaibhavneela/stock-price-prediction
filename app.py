"""Web app: streamlit run app.py"""

import datetime as dt

import matplotlib.pyplot as plt
import streamlit as st

from stock_prediction import data, plots
from stock_prediction.models import NAIVE, run_experiment

st.set_page_config(page_title="Stock price prediction", layout="wide")
st.title("Next-day stock price prediction")
st.caption("Linear, Ridge and Lasso regression, compared with assuming the price won't change. "
           "A learning project, not financial advice.")


@st.cache_data(ttl=3600, show_spinner="Downloading prices…")
def get_prices(ticker, start):
    return data.download(ticker, start)


@st.cache_data(show_spinner="Training models…")
def get_result(prices, test_size):
    return run_experiment(prices, test_size)


with st.sidebar:
    demo = st.toggle("Use synthetic data (offline)")
    ticker = st.text_input("Yahoo Finance ticker", "GOOGL", disabled=demo).strip().upper()
    start = st.date_input("Start date", dt.date(2020, 1, 1), disabled=demo)
    test_size = st.slider("Test share", 0.1, 0.4, 0.2, 0.05)

try:
    prices = data.synthetic() if demo else get_prices(ticker, start.isoformat())
    result = get_result(prices, test_size)
except ValueError as error:
    st.error(str(error))
    st.stop()

models = list(result.forecast.index)
model = st.selectbox("Model", models, index=models.index("Ridge (return)"))
row, naive = result.metrics.loc[model], result.metrics.loc[NAIVE]
forecast = result.forecast[model]

a, b, c = st.columns(3)
a.metric("Forecast for next trading day", f"{forecast:,.2f}",
         f"{100 * (forecast / result.last_close - 1):+.2f}% vs last close")
b.metric("Test RMSE", f"{row['RMSE']:.3f}", f"{row['RMSE_vs_Naive_%']:+.2f}% vs naive",
         delta_color="inverse")
c.metric("Direction accuracy", f"{row['Direction_Accuracy']:.1%}")
st.caption(f"Last close {result.last_close:,.2f} on {result.last_date:%d %b %Y}. "
           f"{result.metrics.attrs['up_days']:.1%} of test days were up days, so direction "
           f"accuracy should be compared with that. Naive RMSE: {naive['RMSE']:.3f}.")


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


predictions_tab, comparison_tab, coefficients_tab = st.tabs(
    ["Predictions", "Model comparison", "Coefficients"])
with predictions_tab:
    show(plots.plot_predictions(result.predictions, model))
    st.dataframe(result.predictions[["Actual", model]].iloc[::-1])
with comparison_tab:
    show(plots.plot_errors(result.metrics))
    st.dataframe(result.metrics.round(4))
with coefficients_tab:
    setup = "Return" if "(return)" in model else "Price"
    show(plots.plot_coefficients(result.coefficients[setup], setup))
    st.dataframe(result.coefficients[setup].round(5))
