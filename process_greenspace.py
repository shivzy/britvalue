"""
process_greenspace.py — Extract green space metrics to LSOA-level CSV.

Input:  data/travel_time/ospublicgreenspace.xlsx
Output: data/greenspace.csv

TOPSIS input columns:
  greenspace_dist_m       — avg distance to nearest park (lower = better)
  greenspace_count_1km    — avg number of parks within 1km (higher = better)

Display-only columns:
  greenspace_size_m2      — avg size of nearest park
  greenspace_combined_m2  — avg combined size of all parks within 1km
"""

import pandas as pd

INPUT  = "data/travel_time/ospublicgreenspace.xlsx"
OUTPUT = "data/greenspace.csv"

df = pd.read_excel(INPUT, sheet_name="LSOA Parks and Playing Fiel")

df = df.rename(columns={
    "LSOA code":                                                                              "lsoa_code",
    "Average distance to nearest Park, Public Garden, or Playing Field (m)":                 "greenspace_dist_m",
    "Average size of nearest Park, Public Garden, or Playing Field (m2)":                    "greenspace_size_m2",
    "Average number of  Parks, Public Gardens, or Playing Fields within 1,000 m radius":     "greenspace_count_1km",
    "Average combined size of  Parks, Public Gardens, or Playing Fields within 1,000 m radius (m2)": "greenspace_combined_m2",
})

KEEP = [
    "lsoa_code",
    "greenspace_dist_m",       # TOPSIS: lower = better
    "greenspace_count_1km",    # TOPSIS: higher = better
    "greenspace_size_m2",      # display only
    "greenspace_combined_m2",  # display only
]

df = df[KEEP]
# England only
df = df[df["lsoa_code"].str.startswith("E", na=False)]

print(f"Rows: {len(df)}")
print(f"Nulls:\n{df.isnull().sum()}")
print(df.head(3).to_string())

df.to_csv(OUTPUT, index=False)
print(f"\nSaved -> {OUTPUT}")
