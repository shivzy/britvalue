from dataclasses import dataclass
from typing import Dict, List


# ---------------------------------------------------------------------------
# Criteria metadata — single source of truth
# Imported by sa_topsis.py, api.py, ahp.py, topsis_engine.py
# ---------------------------------------------------------------------------
# direction: 'benefit' = higher is better, 'cost' = lower is better
# label:     user-facing slider label
# tooltip:   explanation shown in the UI
# group:     pillar grouping for the UI

CRITERIA_META: Dict[str, dict] = {
    "median_price": {
        "direction": "cost",
        "label":     "Low Price",
        "tooltip":   "Median property price (£). Lower price = higher score. Score is relative — a score of 1.0 means cheapest area in England, 0.0 means most expensive. National median is ~£279,500.",
        "group":     "Housing Cost",
    },
    "price_trend_pct": {
        "direction": "benefit",
        "label":     "Price Trend",
        "tooltip":   "Predicted % price change next year. Higher = stronger growth expected. Based on log-linear trend model fitted to historical annual medians.",
        "group":     "Housing Cost",
    },
    "income_rank": {
        "direction": "benefit",
        "label":     "High Income Area",
        "tooltip":   "IoD Income rank — higher rank means less income deprivation",
        "group":     "Deprivation",
    },
    "employment_rank": {
        "direction": "benefit",
        "label":     "High Employment",
        "tooltip":   "IoD Employment rank — higher rank means less unemployment deprivation",
        "group":     "Deprivation",
    },
    "education_rank": {
        "direction": "benefit",
        "label":     "Good Education",
        "tooltip":   "IoD Education rank — higher rank means less education deprivation",
        "group":     "Deprivation",
    },
    "health_rank": {
        "direction": "benefit",
        "label":     "Good Health",
        "tooltip":   "IoD Health rank — higher rank means less health deprivation",
        "group":     "Deprivation",
    },
    "crime_rank": {
        "direction": "benefit",
        "label":     "Low Crime",
        "tooltip":   "IoD Crime rank — higher rank means less crime deprivation (safer area)",
        "group":     "Deprivation",
    },
    "barriers_rank": {
        "direction": "benefit",
        "label":     "Low Housing Barriers",
        "tooltip":   "IoD Barriers to Housing rank — higher rank means fewer barriers",
        "group":     "Deprivation",
    },
    "living_env_rank": {
        "direction": "benefit",
        "label":     "Good Living Environment",
        "tooltip":   "IoD Living Environment rank — higher rank means better environment",
        "group":     "Deprivation",
    },
    "gp_pt_mins": {
        "direction": "cost",
        "label":     "GP Access (Public Transport)",
        "tooltip":   "Average minutes to nearest GP by public transport — lower is better",
        "group":     "Healthcare Access",
    },
    "gp_car_mins": {
        "direction": "cost",
        "label":     "GP Access (Car)",
        "tooltip":   "Average minutes to nearest GP by car — lower is better",
        "group":     "Healthcare Access",
    },
    "hosp_pt_mins": {
        "direction": "cost",
        "label":     "Hospital Access (Public Transport)",
        "tooltip":   "Average minutes to nearest hospital by public transport — lower is better",
        "group":     "Healthcare Access",
    },
    "hosp_car_mins": {
        "direction": "cost",
        "label":     "Hospital Access (Car)",
        "tooltip":   "Average minutes to nearest hospital by car — lower is better",
        "group":     "Healthcare Access",
    },
    "town_pt_mins": {
        "direction": "cost",
        "label":     "Town Centre Access (Public Transport)",
        "tooltip":   "Average minutes to nearest town centre by public transport — lower is better",
        "group":     "Transport",
    },
    "town_car_mins": {
        "direction": "cost",
        "label":     "Town Centre Access (Car)",
        "tooltip":   "Average minutes to nearest town centre by car — lower is better",
        "group":     "Transport",
    },
    "greenspace_dist_m": {
        "direction": "cost",
        "label":     "Green Space Proximity",
        "tooltip":   "Average distance to nearest park in metres — lower is better",
        "group":     "Green Space",
    },
    "greenspace_count_1km": {
        "direction": "benefit",
        "label":     "Green Space Abundance",
        "tooltip":   "Average number of parks within 1km — higher is better",
        "group":     "Green Space",
    },
}

# ---------------------------------------------------------------------------
# Pillar definitions — order matters for AHP matrix row/column alignment
# ---------------------------------------------------------------------------

PILLARS: List[dict] = [
    {"key": "Housing Cost",      "label": "Housing Cost"},
    {"key": "Deprivation",       "label": "Deprivation"},
    {"key": "Healthcare Access", "label": "Healthcare"},
    {"key": "Transport",         "label": "Transport"},
    {"key": "Green Space",       "label": "Green Space"},
]

# ---------------------------------------------------------------------------
# SA-TOPSIS constants
# ---------------------------------------------------------------------------

ALPHA: float = 0.75               # spatial smoothing parameter (fixed)
SKEWNESS_THRESHOLD: float = 1.0   # threshold for adaptive normalisation
RIDGE_EPSILON: float = 1e-6       # ridge regularisation term
CONDITION_THRESHOLD: float = 1e10  # condition number threshold for ridge

# ---------------------------------------------------------------------------
# Saaty RI table for AHP consistency ratio calculation
# ---------------------------------------------------------------------------

SAATY_RI: Dict[int, float] = {
    1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12,
    6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49,
}


# ---------------------------------------------------------------------------
# Legacy pipeline config (retained for backward compatibility)
# ---------------------------------------------------------------------------

@dataclass
class PipelineConfig:
    bucket: str = "cse6242-standon60"
    raw_key: str = "pp-complete.csv"
    reference_key: str = "lookup_pc_lsoa.parquet"
    processed_prefix: str = "processed/transactions"
    output_prefix: str = "output/current_medians"
    annual_prefix: str = "output/annual_medians"
    dead_letter_prefix: str = "dead_letter"
    min_transactions: int = 10
    max_years: int = 10
    initial_window_years: int = 3
    database_name: str = "cse6242"
