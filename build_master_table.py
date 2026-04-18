"""Join all processed datasets into a single master table.

Inputs: data/iod_domains.csv, data/travel_times.csv, data/greenspace.csv,
        data/schools_spatial.csv, data/current_medians.csv, data/price_forecast.csv,
        data/mapping/NSPL_FEB_2025_UK.csv

Output: data/master_table.csv — one row per LSOA (IoD base, 33,755 England LSOAs).
"""

import pandas as pd
import numpy as np

OUTPUT = "data/master_table.csv"

REGION_CODE_TO_NAME = {
    "E12000001": "North East",
    "E12000002": "North West",
    "E12000003": "Yorkshire and The Humber",
    "E12000004": "East Midlands",
    "E12000005": "West Midlands",
    "E12000006": "East of England",
    "E12000007": "London",
    "E12000008": "South East",
    "E12000009": "South West",
}

iod        = pd.read_csv("data/iod_domains.csv")
travel     = pd.read_csv("data/travel_times.csv")
greenspace = pd.read_csv("data/greenspace.csv")
schools    = pd.read_csv("data/schools_spatial.csv")
medians    = pd.read_csv("data/current_medians.csv")
forecast   = pd.read_csv("data/price_forecast.csv")

nspl = pd.read_csv("data/mapping/NSPL_FEB_2025_UK.csv", usecols=["lsoa21", "rgn"])
nspl = nspl.dropna(subset=["lsoa21", "rgn"])
nspl = nspl[nspl["lsoa21"].str.startswith("E")]
nspl = nspl[nspl["rgn"].str.startswith("E12")]
lsoa_region = nspl.groupby("lsoa21")["rgn"].agg(lambda x: x.mode()[0]).reset_index()
lsoa_region.columns = ["lsoa_code", "region_code"]
lsoa_region["region"] = lsoa_region["region_code"].map(REGION_CODE_TO_NAME)
lsoa_region = lsoa_region[["lsoa_code", "region"]]
print(f"NSPL region mapping: {len(lsoa_region)} LSOAs")

price_agg = (
    medians.groupby("lsoa_code")
    .agg(
        median_price            = ("median_price", "median"),
        price_transaction_count = ("transaction_count", "sum"),
    )
    .reset_index()
)
print(f"Price aggregated: {len(price_agg)} LSOAs")

weights = medians[["lsoa_code", "property_type", "transaction_count"]].copy()
forecast_w = forecast.merge(weights, on=["lsoa_code", "property_type"], how="left")
forecast_w["transaction_count"] = forecast_w["transaction_count"].fillna(1)

def _wavg(g):
    w = g["transaction_count"]
    return (g["price_trend_pct"] * w).sum() / w.sum()

trend_agg = (
    forecast_w.groupby("lsoa_code")
    .apply(_wavg, include_groups=False)
    .reset_index(name="price_trend_pct")
)
print(f"Price trend aggregated: {len(trend_agg)} LSOAs")

master = iod.copy()
master = master.merge(price_agg,   on="lsoa_code", how="left")
master = master.merge(trend_agg,   on="lsoa_code", how="left")
master = master.merge(travel,      on="lsoa_code", how="left")
master = master.merge(greenspace,  on="lsoa_code", how="left")
master = master.merge(schools,     on="lsoa_code", how="left")
master = master.merge(lsoa_region, on="lsoa_code", how="left")

print(f"\nMaster table shape: {master.shape}")

print("\nNull counts per column:")
nulls = master.isnull().sum()
nulls = nulls[nulls > 0]
for col, n in nulls.items():
    print(f"  {col}: {n} nulls ({n/len(master)*100:.1f}%)")

TOPSIS_COLS = {
    "median_price":        "cost",
    "price_trend_pct":     "benefit",
    "income_rank":         "benefit",
    "employment_rank":     "benefit",
    "education_rank":      "benefit",
    "health_rank":         "benefit",
    "crime_rank":          "benefit",
    "barriers_rank":       "benefit",
    "living_env_rank":     "benefit",
    "gp_pt_mins":          "cost",
    "gp_car_mins":         "cost",
    "hosp_pt_mins":        "cost",
    "hosp_car_mins":       "cost",
    "town_pt_mins":        "cost",
    "town_car_mins":       "cost",
    "greenspace_dist_m":   "cost",
    "greenspace_count_1km":"benefit",
}

print(f"\nTOPSIS input columns: {len(TOPSIS_COLS)}")
for col, direction in TOPSIS_COLS.items():
    null_count = master[col].isnull().sum() if col in master.columns else "MISSING"
    print(f"  [{direction}] {col}: {null_count} nulls")

region_nulls = master["region"].isnull().sum()
print(f"\nRegion coverage: {len(master) - region_nulls}/{len(master)} LSOAs have a region")
print("\nRegion distribution:")
print(master["region"].value_counts().to_string())

master.to_csv(OUTPUT, index=False)
print(f"\nSaved -> {OUTPUT} ({len(master)} rows x {len(master.columns)} cols)")
