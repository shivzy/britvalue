"""Extract travel time columns from JTS files to LSOA-level CSV.

Inputs: data/travel_time/jts0505.xlsx (GPs), jts0506.xlsx (Hospitals), jts0508.xlsx (Town Centres)
Output: data/travel_times.csv
"""

import pandas as pd

FILES = {
    "gp":   ("data/travel_time/jts0505.xlsx", 6, {
        "GPPTt":    "gp_pt_mins",
        "GPCart":   "gp_car_mins",
        "GPWalkt":  "gp_walk_mins",
        "GPPT30n":  "gp_count_30min_pt",
    }),
    "hosp": ("data/travel_time/jts0506.xlsx", 7, {
        "HospPTt":    "hosp_pt_mins",
        "HospCart":   "hosp_car_mins",
        "HospWalkt":  "hosp_walk_mins",
        "HospPT30n":  "hosp_count_30min_pt",
    }),
    "town": ("data/travel_time/jts0508.xlsx", 6, {
        "TownPTt":    "town_pt_mins",
        "TownCart":   "town_car_mins",
        "TownWalkt":  "town_walk_mins",
        "TownPT30n":  "town_count_30min_pt",
    }),
}


def load_jts(path: str, header_row: int, col_map: dict) -> pd.DataFrame:
    """Load a JTS Excel file and return renamed LSOA-level DataFrame."""
    xl = pd.ExcelFile(path)
    sheet = xl.sheet_names[1]
    df = pd.read_excel(path, sheet_name=sheet, header=header_row)
    df = df.rename(columns={"LSOA_code": "lsoa_code"})
    keep = ["lsoa_code"] + list(col_map.keys())
    df = df[keep].rename(columns=col_map)
    df = df[df["lsoa_code"].str.startswith("E", na=False)]
    return df


dfs = []
for label, (path, header_row, col_map) in FILES.items():
    df = load_jts(path, header_row, col_map)
    print(f"{label}: {len(df)} rows, cols: {list(df.columns)}")
    dfs.append(df)

merged = dfs[0]
for df in dfs[1:]:
    merged = merged.merge(df, on="lsoa_code", how="outer")

print(f"\nMerged: {merged.shape}")
print(f"Nulls:\n{merged.isnull().sum()}")
print(merged.head(3).to_string())

OUTPUT = "data/travel_times.csv"
merged.to_csv(OUTPUT, index=False)
print(f"\nSaved -> {OUTPUT}")
