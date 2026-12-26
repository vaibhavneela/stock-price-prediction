"""Command line interface: python -m stock_prediction --ticker GOOGL"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from . import data, plots  # noqa: E402
from .models import run_experiment  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(prog="stock_prediction", description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--ticker", default="GOOGL", help="Yahoo Finance symbol (default: GOOGL)")
    source.add_argument("--csv", help="use a local CSV instead of downloading")
    source.add_argument("--demo", action="store_true", help="use synthetic prices, no internet")
    parser.add_argument("--start", default="2020-01-01", help="first date (default: 2020-01-01)")
    parser.add_argument("--end", help="last date, exclusive (default: today)")
    parser.add_argument("--test-size", type=float, default=0.2, help="test share (default: 0.2)")
    parser.add_argument("--output", type=Path, default=Path("outputs"), help="results folder")
    args = parser.parse_args()

    try:
        if args.demo:
            name, prices = "Synthetic data", data.synthetic()
        elif args.csv:
            name, prices = Path(args.csv).stem, data.load_csv(args.csv).loc[args.start:args.end]
        else:
            name, prices = args.ticker, data.download(args.ticker, args.start, args.end)
        result = run_experiment(prices, args.test_size)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")

    print(f"\n{name}: {prices.index[0]:%Y-%m-%d} to {prices.index[-1]:%Y-%m-%d}")
    print(f"Train: {result.n_train} days | Test: {len(result.predictions)} days,"
          f" from {result.split_date:%Y-%m-%d}\n")
    print(result.metrics.round(4).to_string(na_rep="-"))
    print(f"\nShare of up days in the test period: {result.metrics.attrs['up_days']:.4f}")
    print("Chosen alphas:", {k: float(f"{v:.3g}") for k, v in result.alphas.items()})
    print(f"\nForecast for the next trading day (last close {result.last_close:.2f}"
          f" on {result.last_date:%Y-%m-%d}):")
    print(result.forecast.round(2).to_string())

    args.output.mkdir(parents=True, exist_ok=True)
    result.metrics.to_csv(args.output / "metrics.csv", float_format="%.6f")
    result.predictions.to_csv(args.output / "predictions.csv", float_format="%.4f")
    figures = {
        "predictions": plots.plot_predictions(result.predictions, "Ridge (return)"),
        "errors": plots.plot_errors(result.metrics),
    }
    for setup, coefs in result.coefficients.items():
        coefs.to_csv(args.output / f"coefficients_{setup.lower()}.csv", float_format="%.6f")
        figures[f"coefficients_{setup.lower()}"] = plots.plot_coefficients(coefs, setup)
    for filename, fig in figures.items():
        fig.savefig(args.output / f"{filename}.png", dpi=150)
    print(f"\nSaved tables and charts to {args.output}/")


if __name__ == "__main__":
    main()
