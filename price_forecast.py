"""Holt's double exponential smoothing price trend model.

For each (lsoa_code, property_type) group with >= 5 years of data, fits Holt's model
(alpha=0.3, beta=0.1) and predicts price for max_year + 1.

Parameters were chosen via grid search in validation/holt_grid_search.py (~10% median MAPE).

Output: data/price_forecast.csv
"""

import logging
import sys
import numpy as np
import pandas as pd

logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger("price_forecast")

INPUT_PATH = "data/annual_medians.csv"
OUTPUT_PATH = "data/price_forecast.csv"
MIN_YEARS = 5

HOLT_ALPHA = 0.3
HOLT_BETA = 0.1


def holt_forecast(prices: np.ndarray, alpha: float = HOLT_ALPHA, beta: float = HOLT_BETA) -> float:
    """Holt's additive trend smoothing, one-step-ahead forecast.

    :param prices: chronological price array (at least 2 values)
    :param alpha: level smoothing parameter
    :param beta: trend smoothing parameter
    :return: predicted price for next period
    """
    l = float(prices[0])
    b = float(prices[1] - prices[0])
    for price in prices[1:]:
        l_prev, b_prev = l, b
        l = alpha * price + (1 - alpha) * (l_prev + b_prev)
        b = beta * (l - l_prev) + (1 - beta) * b_prev
    return l + b


def process_group(group_df: pd.DataFrame):
    """Process one (lsoa_code, property_type) group.

    :return: dict with forecast fields, or None if insufficient data
    """
    df = group_df.sort_values("calendar_year").dropna(subset=["annual_median_price"])
    df = df[df["annual_median_price"] > 0]

    if len(df) < MIN_YEARS:
        return None

    prices = df["annual_median_price"].values.astype(float)
    current_price = prices[-1]
    train_prices = prices[:-1]
    held_out_price = prices[-1]

    if len(train_prices) < MIN_YEARS - 1:
        return None

    pred_held_out = holt_forecast(train_prices)
    mae = abs(pred_held_out - held_out_price)
    mape = abs(pred_held_out - held_out_price) / held_out_price * 100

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

        results.append({"lsoa_code": lsoa_code, "property_type": property_type, **result})

    out_df = pd.DataFrame(results, columns=[
        "lsoa_code", "property_type", "predicted_price",
        "price_trend_pct", "model", "mae", "mape",
    ])

    out_df.to_csv(output_path, index=False)
    logger.info("Wrote %d rows to %s", len(out_df), output_path)
    logger.info("Median MAE: £%.2f | Median MAPE: %.2f%%", out_df["mae"].median(), out_df["mape"].median())

    return out_df


if __name__ == "__main__":
    run()
