"""
process_schools.py — Aggregate Ofsted school ratings to LSOA level.

Input:  data/Management_information_-_state-funded_schools_-_latest_inspections_as_at_31_Jan_2026.csv
        data/mapping/lookup_pc_lsoa.parquet  (postcode -> lsoa_code)
Output: data/schools.csv

Ofsted grades: 1=Outstanding, 2=Good, 3=Requires Improvement, 4=Inadequate
We invert so higher = better for TOPSIS.

TOPSIS input columns:
  school_avg_grade      — mean grade score per LSOA (higher = better after inversion)
  school_pct_good       — % of schools rated Good or Outstanding (higher = better)

Display-only columns:
  school_count          — total number of schools in LSOA
  school_pct_outstanding — % rated Outstanding
"""

import pandas as pd

SCHOOLS_PATH = "data/Management_information_-_state-funded_schools_-_latest_inspections_as_at_31_Jan_2026.csv"
LOOKUP_PATH  = "data/mapping/lookup_pc_lsoa.parquet"
OUTPUT       = "data/schools.csv"

# ---------------------------------------------------------------------------
# Load schools — keep postcode and overall effectiveness grade
# ---------------------------------------------------------------------------
schools = pd.read_csv(SCHOOLS_PATH, encoding="latin1", usecols=[
    "Postcode",
    "Latest OEIF overall effectiveness",
])
schools = schools.rename(columns={
    "Postcode":                          "postcode",
    "Latest OEIF overall effectiveness": "grade",
})

# Drop rows with no grade or no postcode
schools = schools.dropna(subset=["postcode", "grade"])
schools["grade"] = pd.to_numeric(schools["grade"], errors="coerce")
schools = schools.dropna(subset=["grade"])
schools["grade"] = schools["grade"].astype(int)
# Keep only valid Ofsted grades 1-4
schools = schools[schools["grade"].between(1, 4)]

print(f"Schools with valid grades: {len(schools)}")

# ---------------------------------------------------------------------------
# Join postcode -> LSOA
# ---------------------------------------------------------------------------
lookup = pd.read_parquet(LOOKUP_PATH)[["postcode", "lsoa_code"]]
lookup["postcode"] = lookup["postcode"].str.strip().str.upper()
schools["postcode"] = schools["postcode"].str.strip().str.upper()

schools = schools.merge(lookup, on="postcode", how="left")
unmatched = schools["lsoa_code"].isna().sum()
print(f"Unmatched postcodes: {unmatched} ({unmatched/len(schools)*100:.1f}%)")
schools = schools.dropna(subset=["lsoa_code"])

# ---------------------------------------------------------------------------
# Invert grade: 1=Outstanding becomes 4, 4=Inadequate becomes 1
# So higher inverted_grade = better school
# ---------------------------------------------------------------------------
schools["grade_inv"] = 5 - schools["grade"]

# ---------------------------------------------------------------------------
# Aggregate to LSOA level
# ---------------------------------------------------------------------------
agg = schools.groupby("lsoa_code").agg(
    school_count          = ("grade", "count"),
    school_avg_grade      = ("grade_inv", "mean"),       # higher = better
    school_pct_good       = ("grade", lambda x: (x <= 2).sum() / len(x) * 100),
    school_pct_outstanding= ("grade", lambda x: (x == 1).sum() / len(x) * 100),
).reset_index()

print(f"\nLSOAs with schools: {len(agg)}")
print(f"Nulls:\n{agg.isnull().sum()}")
print(agg.head(3).to_string())

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
agg.to_csv(OUTPUT, index=False)
print(f"\nSaved -> {OUTPUT}")
