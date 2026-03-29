"""
process_iod.py — Extract IoD2025 domain ranks to a clean LSOA-level CSV.

Input:  data/File_2_IoD2025 Domains of Deprivation.xlsx
Output: data/iod_domains.csv

Columns kept (ranks only — higher rank = less deprived, better area):
  lsoa_code, imd_rank, income_rank, employment_rank, education_rank,
  health_rank, crime_rank, barriers_rank, living_env_rank
"""

import pandas as pd

INPUT  = "data/File_2_IoD2025 Domains of Deprivation.xlsx"
OUTPUT = "data/iod_domains.csv"

# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------
df = pd.read_excel(INPUT, sheet_name="IoD2025 Domains")

# ---------------------------------------------------------------------------
# Rename to short, usable column names
# ---------------------------------------------------------------------------
df = df.rename(columns={
    "LSOA code (2021)":                                                          "lsoa_code",
    "LSOA name (2021)":                                                          "lsoa_name",
    "Local Authority District code (2024)":                                      "la_code",
    "Local Authority District name (2024)":                                      "la_name",
    "Index of Multiple Deprivation (IMD) Rank (where 1 is most deprived)":      "imd_rank",
    "Income Rank (where 1 is most deprived)":                                    "income_rank",
    "Employment Rank (where 1 is most deprived)":                                "employment_rank",
    "Education, Skills and Training Rank (where 1 is most deprived)":           "education_rank",
    "Health Deprivation and Disability Rank (where 1 is most deprived)":        "health_rank",
    "Crime Rank (where 1 is most deprived)":                                     "crime_rank",
    "Barriers to Housing and Services Rank (where 1 is most deprived)":         "barriers_rank",
    "Living Environment Rank (where 1 is most deprived)":                        "living_env_rank",
})

# Keep ranks + name/LA columns (drop decile columns)
KEEP = [
    "lsoa_code",
    "lsoa_name",
    "la_code",
    "la_name",
    "imd_rank",
    "income_rank",
    "employment_rank",
    "education_rank",
    "health_rank",
    "crime_rank",
    "barriers_rank",
    "living_env_rank",
]
df = df[KEEP]

# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------
print(f"Rows: {len(df)}")
print(f"Nulls:\n{df.isnull().sum()}")
print(df.head(3).to_string())

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
df.to_csv(OUTPUT, index=False)
print(f"\nSaved -> {OUTPUT}")
