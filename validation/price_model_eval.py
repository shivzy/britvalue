"""
validation/price_model_eval.py — Evaluate price prediction model and produce metrics report.

Loads data/price_forecast.csv and computes:
  - Overall MAE (mean and median) and MAPE (mean and median)
  - Breakdown by property_type (D/S/T/F/O)
  - Breakdown by region (joined from master_table.csv)
  - Coverage stats
  - Distribution stats for price_trend_pct

Writes results to validation/outputs/price_model_metrics.csv
Prints a human-readable summary to stdout.
"""

import os
import sys
import pandas as pd
import numpy as np

FORECAST_PATH = "data/price_forecast.csv"
MASTER_PATH = "data/master_table.csv"
OUTPUT_PATH = "validation/outputs/price_model_metrics.csv"


def load_data():
    forecast = pd.read_csv(FORECAST_PATH)
    master = pd.read_csv(MASTER_PATH, usecols=["lsoa_code", "region"])
    return forecast, master


def overall_metrics(df: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {"metric": "mae_mean",  "value": round(df["mae"].mean(), 2)},
        {"metric": "mae_median","value": round(df["mae"].median(), 2)},
        {"metric": "mape_mean", "value": round(df["mape"].mean(), 4)},
        {"metric": "mape_median","value": round(df["mape"].median(), 4)},
    ]
    return pd.DataFrame(rows)


def by_property_type(df: pd.DataFrame) -> pd.DataFrame:
    grp = df.groupby("property_type").agg(
        mae_mean=("mae", "mean"),
        mape_mean=("mape", "mean"),
        count=("mae", "count"),
    ).reset_index()
    grp["mae_mean"] = grp["mae_mean"].round(2)
    grp["mape_mean"] = grp["mape_mean"].round(4)
    return grp


def by_region(df: pd.DataFrame, master: pd.DataFrame) -> pd.DataFrame:
    # Join on lsoa_code to get region; take first region per lsoa_code
    lsoa_region = master.drop_duplicates("lsoa_code")
    merged = df.merge(lsoa_region, on="lsoa_code", how="left")
    grp = merged.groupby("region").agg(
        mae_mean=("mae", "mean"),
        mape_mean=("mape", "mean"),
        count=("mae", "count"),
    ).reset_index()
    grp["mae_mean"] = grp["mae_mean"].round(2)
    grp["mape_mean"] = grp["mape_mean"].round(4)
    return grp


def coverage_stats(df: pd.DataFrame, master: pd.DataFrame) -> pd.DataFrame:
    total_master_lsoas = master["lsoa_code"].nunique()
    evaluated_lsoas = df["lsoa_code"].nunique()
    total_groups = len(df)

    # Estimate skipped groups: groups in annual_medians with < 5 years
    # We can infer from master table: LSOAs in master but not in forecast
    covered_lsoas = set(df["lsoa_code"].unique())
    master_lsoas = set(master["lsoa_code"].unique())
    uncovered_lsoas = len(master_lsoas - covered_lsoas)
    coverage_pct = round(evaluated_lsoas / total_master_lsoas * 100, 2)

    rows = [
        {"metric": "total_groups_evaluated", "value": total_groups},
        {"metric": "evaluated_lsoas",        "value": evaluated_lsoas},
        {"metric": "master_table_lsoas",     "value": total_master_lsoas},
        {"metric": "uncovered_lsoas",        "value": uncovered_lsoas},
        {"metric": "coverage_pct",           "value": coverage_pct},
    ]
    return pd.DataFrame(rows)


def trend_distribution(df: pd.DataFrame) -> pd.DataFrame:
    pct = df["price_trend_pct"]
    rows = [
        {"metric": "mean",   "value": round(pct.mean(), 4)},
        {"metric": "median", "value": round(pct.median(), 4)},
        {"metric": "std",    "value": round(pct.std(), 4)},
        {"metric": "p5",     "value": round(np.percentile(pct.dropna(), 5), 4)},
        {"metric": "p95",    "value": round(np.percentile(pct.dropna(), 95), 4)},
    ]
    return pd.DataFrame(rows)


def write_csv(sections: list, output_path: str):
    """Write multiple sections to CSV separated by blank rows and header comments."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    lines = []
    for title, df in sections:
        lines.append(f"# {title}")
        lines.append(df.to_csv(index=False).rstrip())
        lines.append("")  # blank row separator
    with open(output_path, "w") as f:
        f.write("\n".join(lines))


def print_summary(overall, by_type, by_reg, coverage, trend):
    sep = "-" * 60
    print(sep)
    print("PRICE MODEL EVALUATION REPORT")
    print(sep)

    print("\n[1] OVERALL METRICS")
    print(f"  MAE  — mean: £{overall.loc[overall.metric=='mae_mean','value'].values[0]:,.2f}  "
          f"median: £{overall.loc[overall.metric=='mae_median','value'].values[0]:,.2f}")
    print(f"  MAPE — mean: {overall.loc[overall.metric=='mape_mean','value'].values[0]:.2f}%  "
          f"median: {overall.loc[overall.metric=='mape_median','value'].values[0]:.2f}%")

    print("\n[2] BY PROPERTY TYPE")
    print(f"  {'Type':<6} {'MAE Mean':>12} {'MAPE Mean':>10} {'Count':>8}")
    for _, row in by_type.iterrows():
        print(f"  {row['property_type']:<6} £{row['mae_mean']:>11,.2f} {row['mape_mean']:>9.2f}% {int(row['count']):>8,}")

    print("\n[3] BY REGION")
    print(f"  {'Region':<35} {'MAE Mean':>12} {'MAPE Mean':>10} {'Count':>8}")
    for _, row in by_reg.sort_values("region").iterrows():
        region = str(row["region"]) if pd.notna(row["region"]) else "Unknown"
        print(f"  {region:<35} £{row['mae_mean']:>11,.2f} {row['mape_mean']:>9.2f}% {int(row['count']):>8,}")

    print("\n[4] COVERAGE")
    cov = dict(zip(coverage["metric"], coverage["value"]))
    print(f"  Total groups evaluated:  {int(cov['total_groups_evaluated']):,}")
    print(f"  LSOAs with forecasts:    {int(cov['evaluated_lsoas']):,}")
    print(f"  Master table LSOAs:      {int(cov['master_table_lsoas']):,}")
    print(f"  LSOAs without forecast:  {int(cov['uncovered_lsoas']):,}")
    print(f"  Coverage:                {cov['coverage_pct']:.1f}%")

    print("\n[5] PRICE TREND DISTRIBUTION (price_trend_pct)")
    td = dict(zip(trend["metric"], trend["value"]))
    print(f"  Mean:   {td['mean']:.2f}%")
    print(f"  Median: {td['median']:.2f}%")
    print(f"  Std:    {td['std']:.2f}%")
    print(f"  5th pct:{td['p5']:.2f}%")
    print(f"  95th pct:{td['p95']:.2f}%")
    print(sep)


def main():
    print(f"Loading {FORECAST_PATH}...")
    forecast, master = load_data()
    print(f"  Forecast rows: {len(forecast):,}  |  Master LSOAs: {master['lsoa_code'].nunique():,}")

    overall = overall_metrics(forecast)
    by_type = by_property_type(forecast)
    by_reg  = by_region(forecast, master)
    coverage = coverage_stats(forecast, master)
    trend = trend_distribution(forecast)

    sections = [
        ("Overall MAE and MAPE", overall),
        ("Breakdown by property_type", by_type),
        ("Breakdown by region", by_reg),
        ("Coverage statistics", coverage),
        ("price_trend_pct distribution", trend),
    ]

    write_csv(sections, OUTPUT_PATH)
    print(f"\nMetrics written to {OUTPUT_PATH}")

    print_summary(overall, by_type, by_reg, coverage, trend)


if __name__ == "__main__":
    main()
