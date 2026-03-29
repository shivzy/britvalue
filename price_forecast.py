"""
price_forecast.py — Time-series price trend model using Holt's double exponential smoothing.

For each (lsoa_code, property_type) group with >= 5 years of data:
  1. Hold out the final year for evaluation.
  2. Apply Holt's double exponential smoothing (alpha=0.3, beta=0.1) on training years.
  3. Predict price for max_year + 1; compute price_trend_pct.
  4. Evaluate MAE and MAPE on the held-out final year.
  5. Refit on all data for the final forecast.

Holt's was chosen over log-linear after grid search (validation/holt_grid_search.py)
showed ~10% median MAPE vs ~21% for log-linear on the same evaluation set.

Output: data/price_forecast.csv
Schema: lsoa_code, property_type, predicted_price, price_trend_pct, model, mae, mape
"""

import logging
import sys
import numpy as np
import pandas as pd

logging.basicConfig(
    stream=sys.stdout,
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
)
logger = logging.getLogger("price_forecast")

INPUT_PATH = "data/annual_medians.csv"
OUTPUT_PATH = "data/price_forecast.csv"
MIN_YEARS = 5

# Holt's parameters — validated via grid search in validation/holt_grid_search.py
HOLT_ALPHA = 0.3   # level smoothing: weight on most recent observation
HOLT_BETA = 0.1    # trend smoothing: weight on most recent trend estimate


def holt_forecast(prices: np.ndarray, alpha: float = HOLT_ALPHA, beta: float = HOLT_BETA) -> float:
    """
    Holt's double exponential smoothing (additive trend).

    Initialises level at prices[0] and trend at prices[1] - prices[0].
    Iterates through all prices, then returns one-step-ahead forecast: l + b.

    Args:
        prices: 1-D array of prices in chronological order (at least 2 values).
        alpha:  Level smoothing parameter in (0, 1). Higher = more weight on recent level.
        beta:   Trend smoothing parameter in (0, 1). Higher = more weight on recent trend.

    Returns:
        Predicted price for the next period.
    """
    l = float(prices[0])
    b = float(prices[1] - prices[0])
    for price in prices[1:]:
        l_prev, b_prev = l, b
        l = alpha * price + (1 - alpha) * (l_prev + b_prev)
        b = beta * (l - l_prev) + (1 - beta) * b_prev
    return l + b


def process_group(group_df: pd.DataFrame):
    """
    Process one (lsoa_code, property_type) group.
    Returns dict with forecast fields, or None if < MIN_YEARS data.
    """
    df = group_df.sort_values("calendar_year").dropna(subset=["annual_median_price"])
    df = df[df["annual_median_price"] > 0]

    if len(df) < MIN_YEARS:
        return None

    prices = df["annual_median_price"].values.astype(float)
    current_price = prices[-1]

    # Hold out final year for evaluation — need at least MIN_YEARS-1 training points
    train_prices = prices[:-1]
    held_out_price = prices[-1]

    if len(train_prices) < MIN_YEARS - 1:
        return None

    # Evaluate on held-out year
    pred_held_out = holt_forecast(train_prices)
    mae = abs(pred_held_out - held_out_price)
    mape = abs(pred_held_out - held_out_price) / held_out_price * 100

    # Refit on all data for the final one-step-ahead prediction
    predicted_price = holt_forecast(prices)
    price_trend_pct = (predicted_price - current_price) / current_price * 100.0

    return {
        "predicted_price": round(predicted_price, 2),
        "price_trend_pct": round(price_trend_pct, 4),
        "model": "holt",
        "mae": round(mae, 2),
        "mape": round(mape, 4),
    }


def run(input_path: str = INPUT_PATH, output_path: str = OUTPUT_PATH) -> pd.DataFrame:
    logger.info("Loading %s", input_path)
    df = pd.read_csv(input_path)

    logger.info("Loaded %d rows. Processing groups...", len(df))

    results = []
    groups = df.groupby(["lsoa_code", "property_type"])
    total = len(groups)

    for i, ((lsoa_code, property_type), group_df) in enumerate(groups):
        if i % 20000 == 0:
            logger.info("  %d / %d groups processed", i, total)

        result = process_group(group_df)
        if result is None:
            continue

        results.append({
            "lsoa_code": lsoa_code,
            "property_type": property_type,
            **result,
        })

    out_df = pd.DataFrame(results, columns=[
        "lsoa_code", "property_type", "predicted_price",
        "price_trend_pct", "model", "mae", "mape",
    ])

    out_df.to_csv(output_path, index=False)
    logger.info("Wrote %d rows to %s", len(out_df), output_path)

    logger.info("Summary:")
    logger.info("  Total groups processed (>= %d years): %d", MIN_YEARS, len(out_df))
    logger.info("  Median MAE:  £%.2f", out_df["mae"].median())
    logger.info("  Mean MAE:    £%.2f", out_df["mae"].mean())
    logger.info("  Median MAPE: %.2f%%", out_df["mape"].median())
    logger.info("  Mean MAPE:   %.2f%%", out_df["mape"].mean())
    logger.info("  Mean price_trend_pct:   %.2f%%", out_df["price_trend_pct"].mean())
    logger.info("  Median price_trend_pct: %.2f%%", out_df["price_trend_pct"].median())

    return out_df


if __name__ == "__main__":
    run()
