"""The original coursework script, recovered from the screenshots in the project report.

Kept for reference. One change: yfinance now returns two-level column names, so they
are flattened after the download; without that the script no longer runs.
The improved version is in the stock_prediction/ package.
"""
import pandas as pd
import yfinance as yf
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score

TICKER = 'GOOGL'
data = yf.download(TICKER, start='2020-01-01', end=pd.to_datetime('today').strftime('%Y-%m-%d'))
data.columns = data.columns.get_level_values(0)

print(f"\nData for {TICKER} loaded: {len(data)} rows.")
print(data.head())

data['Next_Day_Close'] = data['Close'].shift(-1)
data.dropna(inplace=True)

features = ['Open', 'High', 'Low', 'Close', 'Volume']
X = data[features]
y = data['Next_Day_Close']

split_point = int(0.8 * len(X))
X_train, X_test = X[:split_point], X[split_point:]
y_train, y_test = y[:split_point], y[split_point:]
print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")


def evaluate_model(model, name):
    """Fits the model, makes predictions, and prints performance metrics."""
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"\n--- Results for {name} ---")
    print(f"Mean Squared Error (MSE): {mse:.2f}")
    print(f"R-squared (R2 Score): {r2:.6f}")
    coefficients = pd.Series(model.coef_, index=X.columns).sort_values(ascending=False).round(6)
    print(coefficients.to_string())
    return coefficients, r2


coef_linear, r2_linear = evaluate_model(LinearRegression(), "Standard Linear Regression")
coef_ridge, r2_ridge = evaluate_model(Ridge(alpha=1.0), "Ridge Regression (L2, alpha=1.0)")
coef_lasso, r2_lasso = evaluate_model(Lasso(alpha=0.01), "Lasso Regression (L1, alpha=0.01)")

comparison_df = pd.DataFrame({
    'Linear_Coef': coef_linear,
    'Ridge_Coef': coef_ridge,
    'Lasso_Coef': coef_lasso,
})
print("\n--- Model Coefficient Comparison (Rounded) ---")
print(comparison_df.round(4))

print("\n--- Conclusion ---")
print("R2 Score Summary (Closer to 1.0 is better):")
print(f"1. Linear (Baseline): {r2_linear:.6f}")
print(f"2. Ridge (L2): {r2_ridge:.6f}")
print(f"3. Lasso (L1): {r2_lasso:.6f}")
