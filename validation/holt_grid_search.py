"""
validation/holt_grid_search.py — Grid search over Holt's alpha/beta parameters.

Evaluates all combinations of:
  alpha in {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7}
  beta  in {0.01, 0.05, 0.1, 0.15, 0.2, 0.3}

Evaluation set: all (lsoa_code, property_type) groups with >= 15 years of data
and annual_median_price > 10,000 throughout (filters corrupted early-year entries).

Method: leave-last-out — train on all years except the final, predict final year.

Outputs:
  - Ranked table printed to stdout
  - validation/outputs/holt_grid_search.csv
"""

import os
import sys
import numpy as np
import pandas as pd

INPUT_PATH = "data/annual_medians.csv"
OUTPUT_PATH = "validation/outputs/holt_grid_search.csv"
MIN_YEARS_EVAL = 15       # minimum years required to be included in evaluation
MIN_PRICE = 10_000        # filter corrupted entries (e.g. £220 in 1995)

ALPHAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
BETAS  = [0.01, 0.05, 0.1, 0.15, 0.2, 0.3]


def holt_forecast(prices: np.ndarray, alpha: float, beta: float) -> float:
    """Holt's double exponential smoothing, one-step-ahead forecast."""
    l = float(prices[0])
    b = float(prices[1] - prices[0])
    for price in prices[1:]:
        l_prev, b_prev = l, b
        l = alpha * price + (1 - alpha) * (l_prev + b_prev)
        b = beta * (l - l_prev) + (1 - beta) * b_prev
    return l + b


def load_eval_groups(input_path: str):
    """
    Load annual medians and return list of price arrays for qualifying groups.
    Each entry is a 1-D numpy array of prices in chronological order.
    """
    print(f"Loading {input_path}...")
    df = pd.read_csv(input_path)

    # Filter corrupted prices
    df = df[df["annual_median_price"] > MIN_PRICE]

    groups = []
    for (lsoa, ptype), grp in df.groupby(["lsoa_code", "property_type"]):
        grp = grp.sort_values("calendar_year").dropna(subset=["annual_median_price"])
        prices = grp["annual_median_price"].values.astype(float)
        if len(prices) >= MIN_YEARS_EVAL:
            groups.append(prices)

    print(f"  Evaluation groups (>= {MIN_YEARS_EVAL} years, price > £{MIN_PRICE:,}): {len(groups):,}")
    return groups


def evaluate_params(groups: list, alpha: float, beta: float) -> dict:
    """Compute leave-last-out MAPE for all groups under given alpha/beta."""
    mapes = []
    for prices in groups:
        train, held_out = prices[:-1], prices[-1]
        pred = holt_forecast(train, alpha, beta)
        mape = abs(pred - held_out) / held_out * 100
        mapes.append(mape)
    mapes = np.array(mapes)
    return {
        "alpha": alpha,
        "beta": beta,
        "median_mape": round(float(np.median(mapes)), 4),
        "mean_mape": round(float(np.mean(mapes)), 4),
        "p25_mape": round(float(np.percentile(mapes, 25)), 4),
        "p75_mape": round(float(np.percentile(mapes, 75)), 4),
        "group_count": len(mapes),
    }


def main():
    groups = load_eval_groups(INPUT_PATH)

    total_combos = len(ALPHAS) * len(BETAS)
    print(f"\nRunning grid search: {len(ALPHAS)} alphas × {len(BETAS)} betas = {total_combos} combinations...")

    results = []
    for i, alpha in enumerate(ALPHAS):
        for beta in BETAS:
            row = evaluate_params(groups, alpha, beta)
            results.append(row)
            print(f"  α={alpha:.2f}  β={beta:.2f}  →  median MAPE={row['median_mape']:.2f}%  mean={row['mean_mape']:.2f}%")

    df = pd.DataFrame(results).sort_values("median_mape").reset_index(drop=True)

    # Write CSV
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nFull results written to {OUTPUT_PATH}")

    # Print ranked summary table
    sep = "-" * 72
    print(f"\n{sep}")
    print("HOLT'S GRID SEARCH — RANKED BY MEDIAN MAPE")
    print(f"Evaluation set: {groups[0].shape[0] if groups else 0}+ year groups, price > £{MIN_PRICE:,}")
    print(sep)
    print(f"  {'Rank':<5} {'Alpha':>6} {'Beta':>6} {'Median MAPE':>12} {'Mean MAPE':>10} {'P25':>8} {'P75':>8}")
    print(f"  {'-'*5} {'-'*6} {'-'*6} {'-'*12} {'-'*10} {'-'*8} {'-'*8}")

    best_row = df.iloc[0]
    for rank, (_, row) in enumerate(df.iterrows(), 1):
        marker = "  ◀ RECOMMENDED" if rank == 1 else ""
        print(
            f"  {rank:<5} {row['alpha']:>6.2f} {row['beta']:>6.2f} "
            f"{row['median_mape']:>11.2f}% {row['mean_mape']:>9.2f}% "
            f"{row['p25_mape']:>7.2f}% {row['p75_mape']:>7.2f}%{marker}"
        )

    print(sep)
    print(f"\nRECOMMENDED: alpha={best_row['alpha']:.2f}, beta={best_row['beta']:.2f}")
    print(f"  Median MAPE: {best_row['median_mape']:.2f}%")
    print(f"  Mean MAPE:   {best_row['mean_mape']:.2f}%")
    print(f"  P25/P75:     {best_row['p25_mape']:.2f}% / {best_row['p75_mape']:.2f}%")
    print(f"\nTo apply: set HOLT_ALPHA={best_row['alpha']} and HOLT_BETA={best_row['beta']} in price_forecast.py")


if __name__ == "__main__":
    main()
