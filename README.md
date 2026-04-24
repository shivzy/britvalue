================================================================================
BRIT-VALUE: Multi-Criteria Visual Analytics Platform for UK Housing
Team 112 - CSE6242 Data and Visual Analytics
================================================================================

DESCRIPTION
-----------

Brit-Value is an interactive web application that ranks all 32,844 English 
neighborhoods (LSOAs) by a composite Opportunity Score based on user priorities.

The system evaluates neighborhoods across 16 criteria in five categories:
  1. Housing Cost (median price, price trend)
  2. Deprivation (income, employment, education, health, crime, housing)
  3. Healthcare Access (travel time to GPs and hospitals)
  4. Transport (travel time to town centres)
  5. Green Space (proximity to parks)

Users adjust importance sliders for each criterion, and the system reranks all
neighborhoods in real time using SA-TOPSIS (Spatially Aware TOPSIS), a novel
multi-criteria ranking algorithm adapted for housing data. Results display on
an interactive map with detail cards showing scores, radar charts, and property
prices for each neighborhood.

The system processes 30M+ property transactions from HM Land Registry combined
with government data on deprivation, schools, transport, and green space.


INSTALLATION
------------

Prerequisites:
- Python 3.10 or higher
- Modern web browser (Chrome, Firefox, Safari, or Edge)

Steps:

1. Extract the CODE folder from team112final.zip

2. Navigate to the CODE directory:
   cd CODE

3. Create a virtual environment (recommended):
   python3 -m venv .venv
   source .venv/bin/activate          # macOS/Linux
   .venv\Scripts\activate             # Windows

4. Install dependencies:
   pip install -r requirements.txt

5. Verify data files exist:
   - data/master_table.csv
   - data/price_forecast.csv
   - data/artifacts/ (folder with precomputed files)
   - data/Lower_layer_Super_Output_Areas_*.geojson

All required data files are included in the CODE folder.


EXECUTION
---------

1. Start the server:
   python api.py

   You should see:
     INFO: Uvicorn running on http://0.0.0.0:8000

   First startup takes ~30 seconds to precompute artifacts.
   Subsequent startups take ~2 seconds.

2. Open your browser and navigate to:
   http://localhost:8000

   The map will load in 10-15 seconds.

3. Run a demo:
   a) Adjust the importance sliders on the left panel
      (0 = not important, 10 = very important)
   
   b) Click "Rank Neighbourhoods"
      - Map updates with colors: yellow (low score) → red (high score)
      - Top 10 neighborhoods highlighted in green
   
   c) Hover over any neighborhood to see name, score, and price
   
   d) Click any neighborhood from top 10 ranked area on the right to open detail card showing:
      - Opportunity Score and rank
      - Median property price
      - School quality and travel times
      - Radar chart and score breakdown
   
   e) Use threshold slider (bottom) to hide areas below a minimum score
   
   f) Click "Reset" to start over

4. Stop the server:
   Press Ctrl+C in the terminal

Advanced (Optional):
- Click "▶ Advanced: Set Pillar Priorities (AHP)" to use pairwise comparisons
  instead of sliders for weight assignment


TROUBLESHOOTING
----------------

- If port 8000 is in use, run: uvicorn api:app --port 8001
  Then navigate to http://localhost:8001

- If map doesn't load, check browser console (F12) for errors

- If pip install fails, try: pip install --upgrade pip


================================================================================
End of README.txt
================================================================================
