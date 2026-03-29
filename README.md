# Brit-Value

A multi-criteria visual analytics platform that ranks all English Lower Layer
Super Output Areas (LSOAs) by a composite Opportunity Score using a hybrid AHP +
SA-TOPSIS engine.

## Overview

Users assign importance to five pillars — Housing Cost, Deprivation, Healthcare Access,
Transport, and Green Space — via sliders and an optional AHP pairwise matrix. The backend
computes SA-TOPSIS scores for all LSOAs and returns them to a Leaflet choropleth map,
radar chart, and score-contribution bar chart linked as Coordinated Multiple Views.

SA-TOPSIS extends standard TOPSIS with four domain-specific innovations:
- Criterion-adaptive normalisation (vector vs percentile-rank based on skewness)
- Criterion-adaptive ideal/anti-ideal bounds (observed vs percentile-based)
- Mahalanobis distance with regional covariance matrices (9 English regions)
- Spatial smoothing via Queen contiguity weighting (α = 0.75)

## Stack

- Backend: Python 3.10+, FastAPI, NumPy, Pandas, SciPy, GeoPandas, libpysal
- Frontend: Vanilla JS, Leaflet 1.9, D3 v7

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download required external data files (see below)

# 4. Start the server
uvicorn api:app --port 8000
```

Open http://localhost:8000 in your browser.

On first startup, SA-TOPSIS artifacts are precomputed from `data/master_table.csv`
(~30 seconds). Subsequent starts load from `data/artifacts/` in ~2 seconds.

## External Data Files

Three large files are not committed to this repo and must be downloaded manually.

### LSOA Boundaries GeoJSON

Required to serve the map and compute spatial weights.

Download from: https://geoportal.statistics.gov.uk/datasets/ons::lsoa-dec-2021-boundaries-ew-bsc/explore

Select **GeoJSON** format. Place at:
```
data/Lower_layer_Super_Output_Areas_December_2021_Boundaries_EW_BSC_V4_6894679968818356315.geojson
```
The filename must match exactly.

### NSPL Postcode Lookup (~911MB)

Only needed if rebuilding `master_table.csv` from scratch. The committed master table
already includes the derived `region` column.

Download from: https://geoportal.statistics.gov.uk/datasets/ons::national-statistics-postcode-lookup-2021-census-february-2025/about

Place at: `data/mapping/NSPL_FEB_2025_UK.csv`

### HM Land Registry Price Paid Data (~5GB)

Only needed if rebuilding `annual_medians.csv` and `price_forecast.csv` from scratch.
Both derived files are committed to the repository.

Download from: https://www.gov.uk/government/statistical-data-sets/price-paid-data-downloads#bulk-data-downloads

Place at: `data/pp-complete.csv`

## Rebuilding from scratch

```bash
python annual_medians.py
python process_iod.py
python process_jts.py
python process_greenspace.py
python process_schools.py
python process_schools_spatial.py
python price_forecast.py
python build_master_table.py
```

## Running Tests

```bash
pytest tests/ -v
```

## Validation

```bash
python -m validation.run_all
```

Outputs are written to `validation/outputs/`.

## Project Structure

```
├── api.py                  FastAPI app and startup
├── sa_topsis.py            SA-TOPSIS engine
├── topsis_engine.py        Vanilla TOPSIS (validation baseline — do not modify)
├── ahp.py                  AHP weight derivation
├── config.py               Shared criteria metadata and constants
├── price_forecast.py       Holt's model for price trend criterion
├── build_master_table.py   Assembles data/master_table.csv
├── static/                 Frontend (index.html, app.js, style.css)
├── tests/                  Unit tests
├── validation/             Ablation, sensitivity, Moran's I scripts
└── data/
    ├── master_table.csv    Primary server input (33,755 LSOAs x 34 columns)
    ├── price_forecast.csv  Price trend predictions
    ├── artifacts/          Precomputed SA-TOPSIS artifacts
    └── ...
```
