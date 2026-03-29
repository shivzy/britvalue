"""
api.py — FastAPI backend for Brit-Value.

Endpoints:
  GET  /criteria              — list all available criteria with labels/tooltips
  POST /rank                  — rank LSOAs using SA-TOPSIS (slider + optional AHP pillar matrix)
  GET  /lsoa/{lsoa_code}      — full pillar breakdown for one LSOA

Run with:
  uvicorn api:app --reload --port 8000
"""

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import Dict, List, Optional

from config import CRITERIA_META
from sa_topsis import sa_topsis_rank, load_or_compute_artifacts
from ahp import derive_pillar_weights, combine_weights

# Keep topsis_engine import working for validation baseline
from topsis_engine import ahp_weights, equal_weights, topsis_rank  # noqa: F401

app = FastAPI(title="Brit-Value API", version="2.0.0")

# Allow all origins for local dev / notebook access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Global state — populated at startup
# ---------------------------------------------------------------------------
GEOJSON_PATH = "data/Lower_layer_Super_Output_Areas_December_2021_Boundaries_EW_BSC_V4_6894679968818356315.geojson"

MASTER = None
ARTIFACTS = None

# Display-only columns to include in LSOA detail response
DISPLAY_COLS = [
    "gp_walk_mins", "gp_count_30min_pt",
    "hosp_walk_mins", "hosp_count_30min_pt",
    "town_walk_mins", "town_count_30min_pt",
    "greenspace_size_m2", "greenspace_combined_m2",
    "schools_3km_count", "schools_3km_avg_grade",
    "schools_3km_pct_good", "schools_3km_pct_outstanding",
    "price_transaction_count", "imd_rank",
]


# ---------------------------------------------------------------------------
# Startup event
# ---------------------------------------------------------------------------

@app.on_event("startup")
async def startup():
    global MASTER, ARTIFACTS
    print("Loading master table...")
    MASTER = pd.read_csv("data/master_table.csv")
    print(f"Loaded {len(MASTER)} LSOAs")
    print("Loading or computing SA-TOPSIS artifacts...")
    ARTIFACTS = load_or_compute_artifacts(MASTER, "data/artifacts/")
    print("Startup complete.")


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class RankRequest(BaseModel):
    weights: Dict[str, float] = Field(
        default={},
        description="Criterion name -> weight. Empty = equal weights across all criteria.",
        example={"median_price": 0.4, "crime_rank": 0.3, "education_rank": 0.3}
    )
    ahp_pillar_matrix: Optional[List[List[float]]] = Field(
        default=None,
        description="Optional 5x5 AHP pairwise comparison matrix for pillar weights.",
        example=[[1, 3, 5, 7, 2], [0.333, 1, 3, 5, 1], [0.2, 0.333, 1, 3, 0.5],
                 [0.143, 0.2, 0.333, 1, 0.25], [0.5, 1, 2, 4, 1]]
    )
    top_n: Optional[int] = Field(
        default=100,
        description="Number of top-ranked LSOAs to return (max 33755)"
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe(v):
    """Convert a value to a JSON-serialisable Python native type."""
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(v, 'item'):   # numpy scalar -> python native
        return v.item()
    return v


def _build_sa_response(ranked_df, partial_df, weights_used, mode, top_n):
    """Build the POST /rank response dict from SA-TOPSIS results."""
    cols = ["lsoa_code", "lsoa_name", "la_name", "la_code",
            "topsis_score", "topsis_rank", "criteria_available"]
    # Add TOPSIS input cols for radar chart normalisation
    topsis_input_cols = [c for c in CRITERIA_META if c in ranked_df.columns]
    cols += topsis_input_cols

    # Deduplicate while preserving order
    seen = set()
    cols = [c for c in cols if c in ranked_df.columns and not (c in seen or seen.add(c))]

    top = ranked_df.head(top_n)[cols]

    records = []
    for row in top.itertuples(index=False):
        d = {}
        for col, val in zip(top.columns, row):
            d[col] = _safe(val)
        records.append(d)

    # score_range: [min, max] of C_sa across ALL ranked LSOAs (not just top_n)
    all_scores = ranked_df["topsis_score"].dropna()
    score_range = [float(all_scores.min()), float(all_scores.max())] if len(all_scores) else [0.0, 1.0]

    return {
        "results": records,
        "total_ranked": int(len(ranked_df)),
        "partial_count": int(len(partial_df)),
        "weights_used": {k: float(v) for k, v in weights_used.items()},
        "score_range": score_range,
        "mode": mode,
    }


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/criteria")
def get_criteria():
    """Return all available criteria with labels, tooltips, directions and groups."""
    return {
        "criteria": [
            {
                "key": k,
                "label": v["label"],
                "tooltip": v["tooltip"],
                "direction": v["direction"],
                "group": v["group"],
            }
            for k, v in CRITERIA_META.items()
        ]
    }


@app.post("/rank")
def rank_lsoas(req: RankRequest):
    """
    Rank LSOAs using SA-TOPSIS.

    Weight resolution:
    - If ahp_pillar_matrix provided: derive pillar weights via AHP, combine with sliders.
    - If weights is empty: equal weights across all criteria (un-weighted TOPSIS).
    - Otherwise: use weights directly.
    """
    if MASTER is None or ARTIFACTS is None:
        raise HTTPException(status_code=503, detail="Server is still initialising. Try again shortly.")

    top_n = min(req.top_n or 100, len(MASTER))

    # Determine mode and build final weight vector
    if req.ahp_pillar_matrix is not None:
        # AHP pillar mode: derive pillar weights then combine with slider values
        try:
            pillar_weights, cr = derive_pillar_weights(req.ahp_pillar_matrix)
        except (ValueError, Exception) as e:
            raise HTTPException(status_code=400, detail=f"AHP matrix error: {e}")
        final_weights = combine_weights(pillar_weights, req.weights)
        mode = "ahp_topsis"
    elif not req.weights:
        # Empty weights: equal weights fallback
        final_weights = {}
        mode = "equal_weights"
    else:
        # Direct slider weights
        final_weights = req.weights
        mode = "direct_weights"

    try:
        ranked_df, partial_df = sa_topsis_rank(MASTER, final_weights, ARTIFACTS)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    response = _build_sa_response(ranked_df, partial_df, final_weights, mode, top_n)

    # Include AHP metadata when pillar matrix was provided
    if req.ahp_pillar_matrix is not None:
        response["ahp_consistency_ratio"] = float(cr)
        response["ahp_consistent"] = bool(cr < 0.1)
        if cr >= 0.1:
            response["ahp_warning"] = (
                f"Consistency Ratio {cr:.3f} >= 0.1. "
                "Your pairwise comparisons may be inconsistent. Consider revising."
            )

    return response


@app.get("/lsoa/{lsoa_code}")
def get_lsoa(lsoa_code: str):
    """
    Return full pillar breakdown for a single LSOA.
    Used to populate radar chart and detail panel.
    """
    if MASTER is None:
        raise HTTPException(status_code=503, detail="Server is still initialising.")

    row = MASTER[MASTER["lsoa_code"] == lsoa_code]
    if row.empty:
        raise HTTPException(status_code=404, detail=f"LSOA {lsoa_code} not found")

    row = row.iloc[0]

    # criteria_available: count of non-null values across all CRITERIA_META keys present
    criteria_keys_in_master = [k for k in CRITERIA_META if k in row.index]
    criteria_available = int(sum(1 for k in criteria_keys_in_master if not pd.isna(row[k])))

    result = {
        "lsoa_code":          str(row["lsoa_code"]),
        "lsoa_name":          str(row["lsoa_name"]),
        "la_code":            str(row["la_code"]),
        "la_name":            str(row["la_name"]),
        "criteria_available": criteria_available,
        "topsis_inputs": {
            k: _safe(row[k])
            for k in CRITERIA_META
            if k in row.index
        },
        "display": {
            col: _safe(row[col])
            for col in DISPLAY_COLS
            if col in row.index
        },
    }
    return JSONResponse(content=result)


@app.get("/geojson")
def get_geojson():
    """Serve the LSOA GeoJSON boundaries."""
    return FileResponse(GEOJSON_PATH, media_type="application/json")


@app.get("/health")
def health():
    lsoa_count = len(MASTER) if MASTER is not None else 0
    return {"status": "ok", "lsoas_loaded": lsoa_count}


# Serve frontend — mount last so API routes take priority
app.mount("/", StaticFiles(directory="static", html=True), name="static")
