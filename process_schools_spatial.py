"""
process_schools_spatial.py — Aggregate Ofsted school quality within 3km of each LSOA centroid.

Inputs:
  data/Management_information_-_state-funded_schools_-_latest_inspections_as_at_31_Jan_2026.csv
  data/mapping/NSPL_FEB_2025_UK.csv   (postcode -> lat/lon)
  data/Lower_layer_Super_Output_Areas_December_2021_Boundaries_EW_BSC_V4_6894679968818356315.geojson
    (LSOA centroids via LAT/LONG properties)

Output: data/schools_spatial.csv

Columns (display only — full LSOA coverage):
  lsoa_code
  schools_3km_count         — number of schools within 3km
  schools_3km_pct_good      — % rated Good or Outstanding within 3km
  schools_3km_avg_grade     — mean inverted grade within 3km (higher = better)
  schools_3km_pct_outstanding
"""

import json
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

SCHOOLS_PATH = "data/Management_information_-_state-funded_schools_-_latest_inspections_as_at_31_Jan_2026.csv"
NSPL_PATH    = "data/mapping/NSPL_FEB_2025_UK.csv"
GEOJSON_PATH = "data/Lower_layer_Super_Output_Areas_December_2021_Boundaries_EW_BSC_V4_6894679968818356315.geojson"
OUTPUT       = "data/schools_spatial.csv"

RADIUS_KM = 3.0

# ---------------------------------------------------------------------------
# 1. Load and geocode schools
# ---------------------------------------------------------------------------
print("Loading schools...")
schools = pd.read_csv(SCHOOLS_PATH, encoding="latin1", usecols=[
    "Postcode", "Latest OEIF overall effectiveness"
])
schools = schools.rename(columns={
    "Postcode": "postcode",
    "Latest OEIF overall effectiveness": "grade"
})
schools = schools.dropna(subset=["postcode", "grade"])
schools["grade"] = pd.to_numeric(schools["grade"], errors="coerce")
schools = schools.dropna(subset=["grade"])
schools = schools[schools["grade"].between(1, 4)].copy()
schools["postcode"] = schools["postcode"].str.strip().str.upper()
print(f"  Valid schools: {len(schools)}")

# Load NSPL for lat/lon
print("Loading NSPL...")
nspl = pd.read_csv(NSPL_PATH, usecols=["pcds", "lat", "long"], low_memory=False)
nspl = nspl.rename(columns={"pcds": "postcode"})
nspl["postcode"] = nspl["postcode"].str.strip().str.upper()
nspl = nspl.dropna(subset=["lat", "long"])
nspl = nspl[nspl["lat"] != 0]

schools = schools.merge(nspl, on="postcode", how="left")
schools = schools.dropna(subset=["lat", "long"])
print(f"  Schools geocoded: {len(schools)}")

# Invert grade: 1=Outstanding->4, 4=Inadequate->1
schools["grade_inv"] = 5 - schools["grade"]

# ---------------------------------------------------------------------------
# 2. Load LSOA centroids from GeoJSON
# ---------------------------------------------------------------------------
print("Loading LSOA centroids...")
with open(GEOJSON_PATH) as f:
    gj = json.load(f)

lsoa_centroids = pd.DataFrame([
    {
        "lsoa_code": feat["properties"]["LSOA21CD"],
        "lat": feat["properties"]["LAT"],
        "lon": feat["properties"]["LONG"],
    }
    for feat in gj["features"]
    if feat["properties"]["LSOA21CD"].startswith("E")
])
print(f"  LSOA centroids: {len(lsoa_centroids)}")

# ---------------------------------------------------------------------------
# 3. BallTree spatial query — find schools within RADIUS_KM of each LSOA
# ---------------------------------------------------------------------------
print(f"Building BallTree and querying {RADIUS_KM}km radius...")

# Convert to radians for haversine
school_coords = np.radians(schools[["lat", "long"]].values)
lsoa_coords   = np.radians(lsoa_centroids[["lat", "lon"]].values)

tree = BallTree(school_coords, metric="haversine")
EARTH_RADIUS_KM = 6371.0
radius_rad = RADIUS_KM / EARTH_RADIUS_KM

indices = tree.query_radius(lsoa_coords, r=radius_rad)

# ---------------------------------------------------------------------------
# 4. Aggregate per LSOA
# ---------------------------------------------------------------------------
print("Aggregating...")
records = []
grades = schools["grade"].values
grades_inv = schools["grade_inv"].values

for i, idx in enumerate(indices):
    lsoa_code = lsoa_centroids.iloc[i]["lsoa_code"]
    if len(idx) == 0:
        records.append({
            "lsoa_code": lsoa_code,
            "schools_3km_count": 0,
            "schools_3km_avg_grade": np.nan,
            "schools_3km_pct_good": np.nan,
            "schools_3km_pct_outstanding": np.nan,
        })
    else:
        g = grades[idx]
        gi = grades_inv[idx]
        records.append({
            "lsoa_code": lsoa_code,
            "schools_3km_count": len(idx),
            "schools_3km_avg_grade": float(np.mean(gi)),
            "schools_3km_pct_good": float(np.mean(g <= 2) * 100),
            "schools_3km_pct_outstanding": float(np.mean(g == 1) * 100),
        })

result = pd.DataFrame(records)

print(f"\nResults: {len(result)} LSOAs")
print(f"LSOAs with 0 schools within 3km: {(result['schools_3km_count'] == 0).sum()}")
print(f"Nulls:\n{result.isnull().sum()}")
print(result[result['schools_3km_count'] > 0].head(3).to_string())

result.to_csv(OUTPUT, index=False)
print(f"\nSaved -> {OUTPUT}")
