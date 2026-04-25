// ============================================================
// Brit-Value — app.js
// Leaflet choropleth map + D3 radar + D3 score contribution chart
// ============================================================

const API = 'http://localhost:8000';
const GEOJSON_URL = '/geojson';

// ── State ──────────────────────────────────────────────────
let criteriaList = [];       // from GET /criteria
let geojsonData  = null;     // LSOA boundaries
let rankResults  = [];       // latest /rank response (top_n rows)
let scoreMap     = {};       // lsoa_code -> topsis_score
let weightsUsed  = {};       // weights from last rank
let globalMinMax = {};       // {key: {min, max}} across all ranked rows
let selectedLSOA = null;     // currently selected LSOA code
let scoreThreshold = 0;      // hide areas below this score
let ahpPillarWeights = null; // derived from AHP pillar matrix, null = equal

// The 5 pillars in order — must match CRITERIA_META groups
const PILLARS = [
  { key: 'Housing Cost',      label: 'Housing Cost' },
  { key: 'Deprivation',       label: 'Deprivation' },
  { key: 'Healthcare Access', label: 'Healthcare' },
  { key: 'Transport',         label: 'Transport' },
  { key: 'Green Space',       label: 'Green Space' },
];

// ── Leaflet map ────────────────────────────────────────────
const UK_BOUNDS = L.latLngBounds(
  L.latLng(49.8, -8.2),   // SW corner (Cornwall / SW Ireland)
  L.latLng(60.9,  2.0)    // NE corner (Shetland / North Sea)
);

const map = L.map('map', {
  center: [52.5, -1.5],
  zoom: 6,
  minZoom: 5,
  maxZoom: 16,
  maxBounds: UK_BOUNDS,
  maxBoundsViscosity: 1.0,   // hard stop at boundary
});
L.tileLayer('https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png', {
  attribution: '© OpenStreetMap © CARTO', maxZoom: 18
}).addTo(map);

let geojsonLayer = null;

// ── Tooltip ────────────────────────────────────────────────
const tooltip = document.getElementById('tooltip');
function showTooltip(e, html) {
  tooltip.innerHTML = html;
  tooltip.style.display = 'block';
  tooltip.style.left = (e.clientX + 14) + 'px';
  tooltip.style.top  = (e.clientY - 10) + 'px';
}
function hideTooltip() { tooltip.style.display = 'none'; }

// ── Colour scale ───────────────────────────────────────────
const colorScale = d3.scaleSequential(d3.interpolateYlOrRd).domain([0, 1]);
// Domain is updated after each ranking from response.score_range

let top10Codes = new Set();   // lsoa codes of current top 10

function getColor(lsoa_code) {
  const s = scoreMap[lsoa_code];
  if (s === undefined) return '#cccccc';
  if (s < scoreThreshold) return '#eeeeee';
  if (top10Codes.has(lsoa_code)) return '#27ae60';  // green for top 10
  return colorScale(s);
}

function getOpacity(lsoa_code) {
  const s = scoreMap[lsoa_code];
  if (s === undefined || s < scoreThreshold) return 0.25;
  return 0.75;
}

// ── Init ───────────────────────────────────────────────────
async function init() {
  // Wire info button toggle
  const infoBtn = document.getElementById('info-btn');
  const infoPopup = document.getElementById('info-popup');
  infoBtn.addEventListener('click', e => {
    e.stopPropagation();
    infoPopup.style.display = infoPopup.style.display === 'block' ? 'none' : 'block';
  });
  document.addEventListener('click', e => {
    if (!infoBtn.contains(e.target) && !infoPopup.contains(e.target)) {
      infoPopup.style.display = 'none';
    }
  });

  // 1. Load criteria
  const res = await fetch(`${API}/criteria`);
  const data = await res.json();
  criteriaList = data.criteria;

  buildSliders();
  buildAHPPillarMatrix();

  // 2. Load GeoJSON
  setStatus('Loading map boundaries...');
  const gjRes = await fetch(GEOJSON_URL);
  geojsonData = await gjRes.json();
  setStatus('Ready — click Rank to start');

  // 3. Draw empty map
  drawMap();
}

// ── Slider panel ───────────────────────────────────────────
function buildSliders() {
  const panel = document.getElementById('sliders-panel');
  panel.innerHTML = '';

  const groups = {};
  criteriaList.forEach(c => {
    if (!groups[c.group]) groups[c.group] = [];
    groups[c.group].push(c);
  });

  Object.entries(groups).forEach(([group, items]) => {
    const gl = document.createElement('div');
    gl.className = 'group-label';
    gl.textContent = group;
    panel.appendChild(gl);

    items.forEach(c => {
      const row = document.createElement('div');
      row.className = 'slider-row';
      row.innerHTML = `
        <label>
          ${c.label}
          <span id="val-${c.key}">0</span>
        </label>
        <input type="range" id="slider-${c.key}" min="0" max="10" step="1" value="0"
               oninput="document.getElementById('val-${c.key}').textContent=this.value" />
        <div class="tooltip-text">${c.tooltip}</div>
      `;
      panel.appendChild(row);
    });
  });
}

function getSliderWeights() {
  const weights = {};
  criteriaList.forEach(c => {
    const el = document.getElementById(`slider-${c.key}`);
    if (el) {
      const v = parseFloat(el.value);
      if (v > 0) weights[c.key] = v;
    }
  });
  return weights;
}


// ── Reset weighting panel ──────────────────────────────────
function resetWeightingPanel() {
  // Reset all sliders to 0
  criteriaList.forEach(c => {
    const slider = document.getElementById(`slider-${c.key}`);
    if (slider) {
      slider.value = 0;
      const valEl = document.getElementById(`val-${c.key}`);
      if (valEl) valEl.textContent = '0';
    }
  });

  // Reset all AHP matrix upper-triangle inputs to 1 and reciprocal cells
  const n = PILLARS.length;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const input = document.getElementById(`pc-${i}-${j}`);
      if (input) input.value = 1;
      const recip = document.getElementById(`pc-disp-${j}-${i}`);
      if (recip) recip.textContent = '1';
    }
  }

  // Reset CR badge and AHP weights
  const badge = document.getElementById('ahp-cr-badge');
  if (badge) { badge.textContent = ''; badge.className = ''; }
  ahpPillarWeights = null;

  // If AHP section is expanded, recalc to reflect reset matrix
  const ahpSection = document.getElementById('ahp-advanced');
  if (ahpSection && ahpSection.style.display === 'block') {
    recalcAHPPillarWeights();
  }
}

// ── AHP section toggle ─────────────────────────────────────
function toggleAHPSection() {
  const section = document.getElementById('ahp-advanced');
  const btn = document.getElementById('ahp-toggle-btn');
  const isExpanded = section.style.display === 'block';

  if (isExpanded) {
    // Collapse: hide section, clear AHP weights
    section.style.display = 'none';
    btn.textContent = '▶ Advanced: Set Pillar Priorities (AHP)';
    ahpPillarWeights = null;
  } else {
    // Expand: show section, compute weights from current matrix
    section.style.display = 'block';
    btn.textContent = '▼ Advanced: Set Pillar Priorities (AHP)';
    recalcAHPPillarWeights();
  }
}

// ── AHP Pillar matrix ──────────────────────────────────────
function buildAHPPillarMatrix() {
  const container = document.getElementById('ahp-pillar-matrix');

  // Wire help button toggle
  const btn = document.getElementById('ahp-help-btn');
  const popup = document.getElementById('ahp-help-popup');
  btn.addEventListener('click', () => {
    popup.style.display = popup.style.display === 'block' ? 'none' : 'block';
  });
  document.addEventListener('click', e => {
    if (!btn.contains(e.target) && !popup.contains(e.target)) {
      popup.style.display = 'none';
    }
  });
  const n = PILLARS.length;
  const labels = PILLARS.map(p => p.label);

  let html = '<table><tr><th></th>';
  labels.forEach(l => { html += `<th>${l}</th>`; });
  html += '</tr>';

  for (let i = 0; i < n; i++) {
    html += `<tr><th>${labels[i]}</th>`;
    for (let j = 0; j < n; j++) {
      if (i === j) {
        html += `<td class="ahp-diag">1</td>`;
      } else if (i < j) {
        html += `<td><input type="number" class="ahp-input" id="pc-${i}-${j}"
                   min="0.111" max="9" step="0.5" value="1"
                   onchange="onPillarCellChange(${i},${j})" /></td>`;
      } else {
        html += `<td class="ahp-recip" id="pc-disp-${i}-${j}">1</td>`;
      }
    }
    html += '</tr>';
  }
  html += '</table>';
  container.innerHTML = html;
  recalcAHPPillarWeights();
}

function onPillarCellChange(i, j) {
  const val = parseFloat(document.getElementById(`pc-${i}-${j}`)?.value) || 1;
  const recipEl = document.getElementById(`pc-disp-${j}-${i}`);
  if (recipEl) recipEl.textContent = (1 / val).toFixed(2);
  recalcAHPPillarWeights();
}

function recalcAHPPillarWeights() {
  const n = PILLARS.length;
  // Build full matrix
  const A = [];
  for (let i = 0; i < n; i++) {
    A.push([]);
    for (let j = 0; j < n; j++) {
      if (i === j) {
        A[i].push(1);
      } else if (i < j) {
        A[i].push(parseFloat(document.getElementById(`pc-${i}-${j}`)?.value) || 1);
      } else {
        A[i].push(1 / (parseFloat(document.getElementById(`pc-${j}-${i}`)?.value) || 1));
      }
    }
  }

  // Normalise columns, average rows → priority vector
  const colSums = A[0].map((_, j) => A.reduce((s, row) => s + row[j], 0));
  const norm = A.map(row => row.map((v, j) => v / colSums[j]));
  const priority = norm.map(row => row.reduce((s, v) => s + v, 0) / n);

  // Consistency ratio
  const Aw = A.map(row => row.reduce((s, v, j) => s + v * priority[j], 0));
  const lambdaMax = Aw.reduce((s, v, i) => s + v / priority[i], 0) / n;
  const CI = (lambdaMax - n) / (n - 1);
  const RI = [0, 0, 0.58, 0.90, 1.12][n - 1] || 1.12;
  const CR = CI / RI;

  ahpPillarWeights = {};
  PILLARS.forEach((p, i) => { ahpPillarWeights[p.key] = priority[i]; });

  // Update CR badge
  const badge = document.getElementById('ahp-cr-badge');
  if (CR < 0.1) {
    badge.textContent = `CR=${CR.toFixed(3)} ✓`;
    badge.className = 'cr-good';
  } else {
    badge.textContent = `CR=${CR.toFixed(3)} ⚠ revise`;
    badge.className = 'cr-bad';
  }
}

// ── Combined AHP × Slider weights ─────────────────────────
function getCombinedWeights() {
  // Only apply AHP pillar scaling when the AHP section is actually expanded by the user
  const ahpSection = document.getElementById('ahp-advanced');
  const ahpActive = ahpPillarWeights !== null && ahpSection && ahpSection.style.display === 'block';

  // Without AHP: just return raw slider values (non-zero only)
  if (!ahpActive) {
    return getSliderWeights();
  }

  // With AHP: scale slider shares by pillar weights
  const pillarSliderSums = {};
  const sliderVals = {};
  PILLARS.forEach(p => { pillarSliderSums[p.key] = 0; });

  criteriaList.forEach(c => {
    const el = document.getElementById(`slider-${c.key}`);
    const v = el ? parseFloat(el.value) : 0;
    sliderVals[c.key] = v;
    pillarSliderSums[c.group] = (pillarSliderSums[c.group] || 0) + v;
  });

  const weights = {};
  criteriaList.forEach(c => {
    const pillarW = ahpPillarWeights[c.group] ?? (1 / PILLARS.length);
    const pillarSum = pillarSliderSums[c.group] || 0;
    // If all sliders in a pillar are 0, skip — don't inject phantom weights
    if (pillarSum === 0) return;
    const sliderShare = sliderVals[c.key] / pillarSum;
    const w = pillarW * sliderShare;
    if (w > 0) weights[c.key] = w;
  });
  return weights;
}

// ── Threshold filter ───────────────────────────────────────
function onThresholdChange(val) {
  scoreThreshold = parseFloat(val);
  document.getElementById('threshold-val').textContent = parseFloat(val).toFixed(2);
  // Recompute top 10 from filtered results
  const filtered = rankResults.filter(r => r.topsis_score >= scoreThreshold);
  top10Codes = new Set(filtered.slice(0, 10).map(r => r.lsoa_code));
  updateMap();
  renderTopList();
}
// ── Run rank ───────────────────────────────────────────────
async function runRank() {
  setStatus('Ranking...');
  const weights = getCombinedWeights();
  const url  = `${API}/rank`;

  // Include ahp_pillar_matrix only when AHP section is expanded by the user
  const ahpSection = document.getElementById('ahp-advanced');
  const ahpActive = ahpPillarWeights !== null && ahpSection && ahpSection.style.display === 'block';
  const body = { weights, top_n: 33755 };
  if (ahpActive) {
    // Reconstruct the 5×5 matrix from the current UI inputs
    const n = PILLARS.length;
    const matrix = [];
    for (let i = 0; i < n; i++) {
      matrix.push([]);
      for (let j = 0; j < n; j++) {
        if (i === j) {
          matrix[i].push(1);
        } else if (i < j) {
          matrix[i].push(parseFloat(document.getElementById(`pc-${i}-${j}`)?.value) || 1);
        } else {
          matrix[i].push(1 / (parseFloat(document.getElementById(`pc-${j}-${i}`)?.value) || 1));
        }
      }
    }
    body.ahp_pillar_matrix = matrix;
  }

  try {
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    const data = await res.json();

    if (!res.ok) { setStatus(`Error: ${data.detail}`); return; }

    rankResults  = data.results;
    weightsUsed  = data.weights_used;
    scoreMap     = {};
    rankResults.forEach(r => { scoreMap[r.lsoa_code] = r.topsis_score; });

    // Set colour scale domain from actual observed score range
    if (data.score_range && data.score_range.length === 2) {
      colorScale.domain(data.score_range);
    }

    // Pre-compute global min/max for normalisation in radar/contribution charts
    globalMinMax = {};
    Object.keys(weightsUsed).forEach(k => {
      const vals = rankResults.map(r => r[k]).filter(v => v != null);
      globalMinMax[k] = { min: d3.min(vals), max: d3.max(vals) };
    });

    // Mark top 10 for green highlighting
    top10Codes = new Set(rankResults.slice(0, 10).map(r => r.lsoa_code));

    // Build status bar message
    let statusMsg = `Ranked ${data.total_ranked.toLocaleString()}`;
    if (data.partial_count > 0) {
      statusMsg += ` | ${data.partial_count.toLocaleString()} partial scores`;
    }
    if (data.mode === 'equal_weights') {
      statusMsg += ' — equal weights applied';
    }
    setStatus(statusMsg);

    // Show threshold filter and reset it
    scoreThreshold = 0;
    const tSlider = document.getElementById('threshold-slider');
    tSlider.value = 0;
    document.getElementById('threshold-val').textContent = '0.00';
    document.getElementById('threshold-row').style.display = 'block';

    updateMap();
    renderTopList();

  } catch (err) {
    setStatus(`Network error: ${err.message}`);
  }
}

// ── Map ────────────────────────────────────────────────────
function drawMap() {
  if (geojsonLayer) { geojsonLayer.remove(); }

  geojsonLayer = L.geoJSON(geojsonData, {
    style: feature => ({
      fillColor:   getColor(feature.properties.LSOA21CD),
      fillOpacity: getOpacity(feature.properties.LSOA21CD),
      color:       '#fff',
      weight:      0.3,
    }),
    onEachFeature: (feature, layer) => {
      const code = feature.properties.LSOA21CD;
      const name = feature.properties.LSOA21NM;

      layer.on('mouseover', e => {
        layer.setStyle({ weight: 2, color: '#333' });
        // Read scoreMap live so it reflects the latest ranking
        const score = scoreMap[code];
        const result = rankResults.find(r => r.lsoa_code === code);
        const priceStr = result?.median_price != null
          ? `£${Math.round(result.median_price).toLocaleString()}`
          : null;
        showTooltip(e.originalEvent,
          `<strong>${name}</strong><br/>` +
          (score !== undefined
            ? `Score: ${score.toFixed(3)}${priceStr ? `<br/>Median price: ${priceStr}` : ''}`
            : 'Rank to see score')
        );
      });
      layer.on('mouseout', () => {
        geojsonLayer.resetStyle(layer);
        hideTooltip();
      });
      layer.on('click', () => selectLSOA(code, name));
    }
  }).addTo(map);
}

function updateMap() {
  if (!geojsonLayer) { drawMap(); return; }
  geojsonLayer.setStyle(feature => ({
    fillColor:   getColor(feature.properties.LSOA21CD),
    fillOpacity: getOpacity(feature.properties.LSOA21CD),
    color:       '#fff',
    weight:      0.3,
  }));
}

// ── Select LSOA ────────────────────────────────────────────
async function selectLSOA(code, name) {
  selectedLSOA = code;
  document.getElementById('selected-lsoa-name').textContent = name;

  // Zoom map to the selected LSOA polygon
  if (geojsonLayer) {
    geojsonLayer.eachLayer(layer => {
      if (layer.feature?.properties?.LSOA21CD === code) {
        map.fitBounds(layer.getBounds(), { maxZoom: 13, padding: [40, 40] });
      }
    });
  }

  const res  = await fetch(`${API}/lsoa/${code}`);
  const data = await res.json();

  renderDetailCard(data);
  drawRadar(data.topsis_inputs);
  drawScoreContribution(data.topsis_inputs, weightsUsed);
}

// ── Detail card ────────────────────────────────────────────
function renderDetailCard(data) {
  const card = document.getElementById('detail-card');
  const content = document.getElementById('detail-content');
  const d = data.display || {};
  const t = data.topsis_inputs || {};

  const fmt  = (v, dec = 0) => v != null ? Number(v).toLocaleString('en-GB', { maximumFractionDigits: dec }) : '—';
  const pct  = v => v != null ? `${Number(v).toFixed(0)}%` : '—';
  const mins = v => v != null ? `${Number(v).toFixed(1)} min` : '—';
  const score = scoreMap[data.lsoa_code];

  // Convert IoD rank to decile label (rank 1=worst, 33755=best → decile 1–10)
  const TOTAL = 33755;
  const rankToDecile = v => v != null ? Math.ceil((v / TOTAL) * 10) : null;
  const decileLabel = v => {
    const dec = rankToDecile(v);
    if (dec == null) return '—';
    const suffix = dec === 1 ? 'st' : dec === 2 ? 'nd' : dec === 3 ? 'rd' : 'th';
    const quality = dec >= 8 ? '✅' : dec >= 5 ? '🟡' : '🔴';
    return `${quality} Decile ${dec}/10 ${dec >= 8 ? '(low deprivation)' : dec >= 5 ? '(average)' : '(high deprivation)'}`;
  };

  // Format price trend with color indicator
  const formatTrend = v => {
    if (v == null) return '—';
    const sign = v >= 0 ? '+' : '';
    const emoji = v >= 10 ? '📈' : v >= 0 ? '➡️' : '📉';
    return `${sign}${Number(v).toFixed(1)}% ${emoji}`;
  };

  // Combined price info in one line
  const priceInfo = [
    t.median_price != null ? `£${fmt(t.median_price)}` : '—',
    formatTrend(t.price_trend_pct),
    d.price_transaction_count != null ? `${fmt(d.price_transaction_count)} sales` : '—'
  ].join(' | ');

  const rows = [
    { label: 'TOPSIS Score',          value: score != null ? score.toFixed(3) : '—',                                    icon: '🏆' },
    { label: 'Price (Now | Trend | Data)', value: priceInfo,                                                            icon: '🏠' },
    { label: 'Crime deprivation',      value: decileLabel(t.crime_rank),                                                  icon: '🔒' },
    { label: 'Education deprivation',  value: decileLabel(t.education_rank),                                              icon: '📚' },
    { label: 'Income deprivation',     value: decileLabel(t.income_rank),                                                 icon: '💷' },
    { label: 'Health deprivation',     value: decileLabel(t.health_rank),                                                 icon: '❤️' },
    { label: 'Schools within 3km',     value: d.schools_3km_count != null ? `${fmt(d.schools_3km_count)} schools` : '—', icon: '🏫' },
    { label: '% Good/Outstanding',     value: pct(d.schools_3km_pct_good),                                               icon: '⭐' },
    { label: 'GP (public transport)',  value: mins(t.gp_pt_mins),                                                        icon: '🚌' },
    { label: 'GP (car)',               value: mins(t.gp_car_mins),                                                       icon: '🚗' },
    { label: 'Hospital (PT)',          value: mins(t.hosp_pt_mins),                                                      icon: '🏥' },
    { label: 'Hospital (car)',         value: mins(t.hosp_car_mins),                                                     icon: '🚗' },
    { label: 'Town centre (PT)',       value: mins(t.town_pt_mins),                                                      icon: '🚌' },
    { label: 'Nearest park',           value: t.greenspace_dist_m != null ? `${fmt(t.greenspace_dist_m)} m` : '—',      icon: '🌳' },
    { label: 'Parks within 1km',       value: t.greenspace_count_1km != null ? fmt(t.greenspace_count_1km, 1) : '—',    icon: '🌿' },
  ];

  content.innerHTML = rows.map(r => `
    <div class="detail-row">
      <span class="detail-icon">${r.icon}</span>
      <span class="detail-label">${r.label}</span>
      <span class="detail-value">${r.value}</span>
    </div>
  `).join('');

  // Show criteria_available warning if score is based on fewer than full active set
  const nActive = Object.keys(weightsUsed).length;
  const criteriaAvail = data.criteria_available;
  const warningEl = document.getElementById('detail-criteria-warning');
  if (warningEl) {
    if (criteriaAvail != null && criteriaAvail < nActive) {
      warningEl.textContent = `⚠ Score based on ${criteriaAvail}/${nActive} criteria — some data unavailable`;
      warningEl.style.display = 'block';
    } else {
      warningEl.style.display = 'none';
    }
  }

  card.style.display = 'block';
}

// ── Top results list ───────────────────────────────────────
function renderTopList() {
  const el = document.getElementById('results-list');
  el.innerHTML = '';
  const filtered = rankResults.filter(r => r.topsis_score >= scoreThreshold);
  const top = filtered.slice(0, 10);
  if (top.length === 0) {
    el.innerHTML = '<div style="color:#999;font-size:0.78rem;padding:8px 0">No areas above threshold</div>';
    return;
  }
  top.forEach((r, i) => {
    const div = document.createElement('div');
    div.className = 'result-item';
    div.innerHTML = `
      <div class="result-rank">${i + 1}</div>
      <div class="result-info">
        <div class="result-name">${r.lsoa_name}</div>
        <div class="result-la">${r.la_name}</div>
      </div>
      <div class="result-score">${r.topsis_score.toFixed(3)}</div>
    `;
    div.onclick = () => selectLSOA(r.lsoa_code, r.lsoa_name);
    el.appendChild(div);
  });
  if (filtered.length > 10) {
    const more = document.createElement('div');
    more.style.cssText = 'font-size:0.72rem;color:#999;padding:4px 0;text-align:center';
    more.textContent = `+${filtered.length - 10} more areas above ${scoreThreshold.toFixed(2)}`;
    el.appendChild(more);
  }
}

// ── Radar chart ────────────────────────────────────────────
function drawRadar(inputs) {
  const svg = d3.select('#radar-chart');
  svg.selectAll('*').remove();

  // Include all active criteria — null values are rendered with missing-data indicators
  const activeKeys = Object.keys(weightsUsed);
  if (activeKeys.length === 0) return;

  const W = 300, H = 300, cx = W / 2, cy = H / 2, r = 110;
  svg.attr('viewBox', `0 0 ${W} ${H}`);

  const n = activeKeys.length;
  const angles = activeKeys.map((_, i) => (i / n) * 2 * Math.PI - Math.PI / 2);

  // Normalise each value 0-1 using pre-computed global min/max
  // Null values are plotted at 0 (centre)
  const normVal = {};
  activeKeys.forEach(k => {
    if (inputs[k] == null) {
      normVal[k] = 0;
      return;
    }
    const { min: mn, max: mx } = globalMinMax[k] || { min: 0, max: 1 };
    const raw = inputs[k];
    const meta = criteriaList.find(c => c.key === k);
    let norm = mx === mn ? 0.5 : (raw - mn) / (mx - mn);
    // Invert cost criteria so outward = better
    if (meta?.direction === 'cost') norm = 1 - norm;
    normVal[k] = Math.max(0, Math.min(1, norm));
  });

  // Grid circles
  [0.25, 0.5, 0.75, 1].forEach(t => {
    svg.append('circle').attr('cx', cx).attr('cy', cy)
      .attr('r', r * t).attr('fill', 'none')
      .attr('stroke', '#e0e0e0').attr('stroke-dasharray', '3,3');
  });

  // Axes
  activeKeys.forEach((k, i) => {
    const x = cx + r * Math.cos(angles[i]);
    const y = cy + r * Math.sin(angles[i]);
    const isMissing = inputs[k] == null;
    const axisLine = svg.append('line').attr('x1', cx).attr('y1', cy)
      .attr('x2', x).attr('y2', y)
      .attr('stroke', '#ccc').attr('stroke-width', 1);
    // Dashed axis line for missing-data criteria
    if (isMissing) axisLine.attr('stroke-dasharray', '4,3');

    const lx = cx + (r + 18) * Math.cos(angles[i]);
    const ly = cy + (r + 18) * Math.sin(angles[i]);
    const baseLabel = criteriaList.find(c => c.key === k)?.label || k;
    // Truncate base label, then append " —" suffix for missing-data criteria
    const maxBase = isMissing ? 13 : 18;
    const truncBase = baseLabel.length > maxBase ? baseLabel.substring(0, maxBase - 1) + '\u2026' : baseLabel;
    const truncated = isMissing ? truncBase + ' \u2014' : truncBase;
    svg.append('text').attr('x', lx).attr('y', ly)
      .attr('text-anchor', 'middle').attr('dominant-baseline', 'middle')
      .attr('font-size', '8px').attr('fill', isMissing ? '#aaa' : '#555')
      .text(truncated);
  });

  // Polygon (null criteria contribute a point at the centre, i.e. value 0)
  const points = activeKeys.map((k, i) => {
    const v = normVal[k];
    return [cx + r * v * Math.cos(angles[i]), cy + r * v * Math.sin(angles[i])];
  });
  svg.append('polygon')
    .attr('points', points.map(p => p.join(',')).join(' '))
    .attr('fill', 'rgba(46,134,222,0.25)')
    .attr('stroke', '#2e86de').attr('stroke-width', 2);
}

// ── Score Contribution Chart ──────────────────────────────
function drawScoreContribution(inputs, weights) {
  const svg = d3.select('#contribution-chart');
  svg.selectAll('*').remove();

  const activeKeys = Object.keys(weights).filter(k => inputs[k] != null);
  if (activeKeys.length === 0) return;

  const W = 300, barH = 22, pad = 6;
  const H = activeKeys.length * (barH + pad) + 20;
  svg.attr('viewBox', `0 0 ${W} ${H}`);

  // Normalise values using pre-computed global min/max
  const normVal = {};
  activeKeys.forEach(k => {
    const { min: mn, max: mx } = globalMinMax[k] || { min: 0, max: 1 };
    const raw = inputs[k];
    const meta = criteriaList.find(c => c.key === k);
    let norm = mx === mn ? 0.5 : (raw - mn) / (mx - mn);
    if (meta?.direction === 'cost') norm = 1 - norm;
    normVal[k] = Math.max(0, Math.min(1, norm));
  });

  // Weighted contributions
  const totalW = activeKeys.reduce((s, k) => s + (weights[k] || 0), 0);
  const contributions = activeKeys.map(k => ({
    key: k,
    label: criteriaList.find(c => c.key === k)?.label || k,
    contribution: (weights[k] / totalW) * normVal[k],
    norm: normVal[k],
  }));
  contributions.sort((a, b) => b.contribution - a.contribution);

  const maxC = d3.max(contributions, d => d.contribution);
  const xScale = d3.scaleLinear().domain([0, maxC]).range([0, 180]);
  const colorBar = d3.scaleSequential(d3.interpolateBlues).domain([0, maxC]);

  const labelX = 10;
  const barStartX = 110;

  contributions.forEach((d, i) => {
    const y = i * (barH + pad) + 10;
    const barWidth = xScale(d.contribution);

    svg.append('rect')
      .attr('x', barStartX).attr('y', y)
      .attr('width', barWidth)
      .attr('height', barH)
      .attr('fill', colorBar(d.contribution))
      .attr('rx', 3);

    svg.append('text')
      .attr('x', labelX).attr('y', y + barH / 2)
      .attr('text-anchor', 'start').attr('dominant-baseline', 'middle')
      .attr('font-size', '8px').attr('fill', '#444')
      .text(d.label.length > 14 ? d.label.substring(0, 13) + '…' : d.label);

    if (barWidth > 30) {
      svg.append('text')
        .attr('x', barStartX + barWidth - 4)
        .attr('y', y + barH / 2)
        .attr('text-anchor', 'end')
        .attr('dominant-baseline', 'middle')
        .attr('font-size', '8px').attr('fill', '#fff')
        .attr('font-weight', '600')
        .text((d.contribution * 100).toFixed(1) + '%');
    }
  });
}

// ── Helpers ────────────────────────────────────────────────
function setStatus(msg) {
  document.getElementById('status-bar').textContent = msg;
}

// ── Boot ───────────────────────────────────────────────────
init();
