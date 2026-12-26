# Stock Price Prediction with Linear, Ridge and Lasso Regression

Predicts a stock's next-day closing price from its daily history, and checks whether the
predictions are better than simply assuming the price won't change.

It started as a coursework project for *Foundations of Artificial Intelligence and Optimization*.
This is a rebuilt and improved version. The original script is in
[`original/`](original/original_project.py).

![Web app, showing synthetic data](results/app.png)

## Results

GOOGL, 2 January 2020 to 10 October 2025. Models were trained on the first 80% of days and tested
on the last 281 (from 27 August 2024).

| Model | RMSE ($) | R² | Direction accuracy | RMSE vs naive |
|---|---:|---:|---:|---:|
| **Naive (tomorrow = today)** | 3.536 | 0.9808 | – | – |
| Linear (price) | 3.544 | 0.9807 | 49.1% | +0.22% |
| Ridge (price) | 3.547 | 0.9806 | 50.2% | +0.32% |
| Lasso (price) | 3.556 | 0.9805 | 49.8% | +0.56% |
| Linear (return) | 3.546 | 0.9807 | 53.0% | +0.29% |
| Ridge (return) | 3.527 | 0.9809 | 55.2% | −0.26% |
| Lasso (return) | 3.528 | 0.9808 | 53.7% | −0.22% |

*Price* models use raw Open, High, Low, Close and Volume to predict tomorrow's price, as in the
original project. *Return* models use technical indicators to predict tomorrow's percentage move.

![Test error of each model](results/errors.png)

### What this shows

- **A high R² is misleading here.** Every model scores about 0.98, but so does assuming no change.
  Prices move little from one day to the next, so today's price explains most of tomorrow's.
- **No model clearly beats the baseline.** Ridge (return) is 0.26% better, but the 95% bootstrap
  interval for the difference includes zero. Its 55.2% direction accuracy compares with 53.7% for
  always guessing "up", a gap that is well within chance on 281 days.
- **Regularisation behaves as the theory says.** On the return models, Ridge shrinks every
  coefficient towards zero, and Lasso removes all 11 features. It found no signal worth keeping.
- **Scaling matters.** In the original unscaled script, plain Linear Regression looked worse than
  Ridge and Lasso (MSE 13.90 vs 12.30 and 12.72). With recent scikit-learn versions, Volume's huge
  scale makes the solver discard most of the price information. After scaling, Linear scores 12.30
  too, so the apparent benefit of regularisation disappears.

The predictions mostly follow the actual price one day late, which is what a model with little real
foresight looks like:

![Predicted vs actual price](results/predictions.png)

![Coefficients of the return models](results/coefficients_return.png)

## What changed from the original

| Original | This version |
|---|---|
| Models compared only with each other | Compared with a naive baseline |
| Fixed alphas (1.0 and 0.01) | Tuned with time-series cross-validation on training data only |
| Unscaled features | Standardised inside each cross-validation fold |
| 5 raw price features | Also 11 scale-free indicators: returns, moving averages, RSI, volatility, volume |
| MSE and R² | Also RMSE, MAE and direction accuracy |
| One script | Package, command line, web app, tests and CI |

## Run it

```bash
git clone https://github.com/vaibhavneela/stock-price-prediction.git
cd stock-price-prediction
pip install -r requirements.txt
```

Web app:

```bash
streamlit run app.py
```

Command line (any [Yahoo Finance](https://finance.yahoo.com) ticker, such as `AAPL` or `RELIANCE.NS`):

```bash
python -m stock_prediction --ticker GOOGL
```

To reproduce the table above, add `--end 2025-10-12`. Yahoo sometimes revises its adjusted prices,
so the last digits can differ. Use `--demo` to run offline on synthetic prices, or `--csv FILE` for
your own data. Tables and charts are saved to `outputs/`.

Tests:

```bash
pip install -r requirements-dev.txt
pytest
```

## Project structure

```
stock_prediction/
  data.py        download, clean, or generate prices
  features.py    technical indicators and targets
  models.py      training, tuning and evaluation
  plots.py       charts
  __main__.py    command line
app.py           Streamlit web app
tests/           includes checks that no future data leaks into features or training
results/         the results shown above
original/        the original coursework script
```

## Limitations

- One stock and one test period. Other stocks or years may give different results.
- Prices alone leave out news, earnings and the wider market.
- Trading costs are not modelled, so none of this shows a profitable strategy.

This is a learning project, not financial advice.

## References

- N. Nithyananda, *Stock Price Prediction and Analysis*, SSRN (2025). DOI: 10.2139/ssrn.5283752
- P. Mishra and R. Pandey, *Comparative Analysis of Multiple Linear Regression with L1 and L2
  Regularization for Stock Price Prediction*, Aadim Journal of Multidisciplinary Research (2025).

## License

[MIT](LICENSE)
