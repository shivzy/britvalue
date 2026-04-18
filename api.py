"""FastAPI backend for Brit-Value.

Run with: uvicorn api:app --reload --port 8000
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
from topsis_engine import ahp_weights, equal_weights, topsis_rank  # noqa: F401

app = FastAPI(title="Brit-Value API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

GEOJSON_PATH = "data/Lower_layer_Super_Output_Areas_December_2021_Boundaries_EW_BSC_V4_6894679968818356315.geojson"

MASTER = None
ARTIFACTS = None

DISPLAY_COLS = [
    "gp_walk_mins", "gp_count_30min_pt",
    "hosp_walk_mins", "hosp_count_30min_pt",
    "town_walk_mins", "town_count_30min_pt",
    "greenspace_size_m2", "greenspace_combined_m2",
    "schools_3km_count", "schools_3km_avg_grade",
    "schools_3km_pct_good", "schools_3km_pct_outstanding",
    "price_transaction_count", "imd_rank",
]


@app.on_event("startup")
async def startup():
    global MASTER, ARTIFACTS
    print("Loading master table...")
    MASTER = pd.read_csv("data/master_table.csv")
    print(f"Loaded {len(MASTER)} LSOAs")
    print("Loading or computing SA-TOPSIS artifacts...")
    ARTIFACTS = load_or_compute_artifacts(MASTER, "data/artifacts/")
    print("Startup complete.")


class RankRequest(BaseModel):
    weights: Dict[str, float] = Field(default={})
    ahp_pillar_matrix: Optional[List[List[float]]] = Field(default=None)
    top_n: Optional[int] = Field(default=100)


def _safe(v):
    """Convert value to JSON-serialisable type."""
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(v, 'item'):
        return v.item()
    return v


def _build_sa_response(ranked_df, partial_df, weights_used, mode, top_n):
    cols = ["lsoa_code", "lsoa_name", "la_name", "la_code",
            "topsis_score", "topsis_rank", "criteria_available"]
    topsis_input_cols = [c for c in CRITERIA_META if c in ranked_df.columns]
    cols += topsis_input_cols

    seen = set()
    cols = [c for c in cols if c in ranked_df.columns and not (c in seen or seen.add(c))]

    top = ranked_df.head(top_n)[cols]
    records = []
    for row in top.itertuples(index=False):
        d = {}
        for col, val in zip(top.columns, row):
            d[col] = _safe(val)
        records.append(d)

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


@app.get("/criteria")
def get_criteria():
    """Return all criteria with labels, tooltips, directions and groups."""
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
    """Rank LSOAs using SA-TOPSIS."""
    if MASTER is None or ARTIFACTS is None:
        raise HTTPException(status_code=503, detail="Server is still initialising. Try again shortly.")

    top_n = min(req.top_n or 100, len(MASTER))

    if req.ahp_pillar_matrix is not None:
        try:
            pillar_weights, cr = derive_pillar_weights(req.ahp_pillar_matrix)
        except (ValueError, Exception) as e:
            raise HTTPException(status_code=400, detail=f"AHP matrix error: {e}")
        final_weights = combine_weights(pillar_weights, req.weights)
        mode = "ahp_topsis"
    elif not req.weights:
        final_weights = {}
        mode = "equal_weights"
    else:
        final_weights = req.weights
        mode = "direct_weights"

    try:
        ranked_df, partial_df = sa_topsis_rank(MASTER, final_weights, ARTIFACTS)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    response = _build_sa_response(ranked_df, partial_df, final_weights, mode, top_n)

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
    """Return full pillar breakdown for a single LSOA."""
    if MASTER is None:
        raise HTTPException(status_code=503, detail="Server is still initialising.")

    row = MASTER[MASTER["lsoa_code"] == lsoa_code]
    if row.empty:
        raise HTTPException(status_code=404, detail=f"LSOA {lsoa_code} not found")

    row = row.iloc[0]
    criteria_keys_in_master = [k for k in CRITERIA_META if k in row.index]
    criteria_available = int(sum(1 for k in criteria_keys_in_master if not pd.isna(row[k])))

    result = {
        "lsoa_code":          str(row["lsoa_code"]),
        "lsoa_name":          str(row["lsoa_name"]),
        "la_code":            str(row["la_code"]),
        "la_name":            str(row["la_name"]),
        "criteria_available": criteria_available,
        "topsis_inputs": {k: _safe(row[k]) for k in CRITERIA_META if k in row.index},
        "display": {col: _safe(row[col]) for col in DISPLAY_COLS if col in row.index},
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


app.mount("/", StaticFiles(directory="static", html=True), name="static")
