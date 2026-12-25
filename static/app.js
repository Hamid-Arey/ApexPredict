'use strict';

const iconPaths = {
  dashboard: '<rect x="3" y="3" width="7" height="7" rx="1.4"/><rect x="14" y="3" width="7" height="7" rx="1.4"/><rect x="3" y="14" width="7" height="7" rx="1.4"/><rect x="14" y="14" width="7" height="7" rx="1.4"/>',
  flag: '<path d="M5 21V3m0 1c4-4 10 4 15 0v10c-5 4-11-4-15 0"/><path d="M10 4v9m5-8v9"/>',
  chart: '<path d="M4 3v17h17M8 15l4-5 4 2 5-7"/>',
  database: '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 4 16 4 16 0V5M4 12c0 4 16 4 16 0"/>',
  refresh: '<path d="M20 7a8 8 0 0 0-14-2L3 8m0-5v5h5m-4 9a8 8 0 0 0 14 2l3-3m0 5v-5h-5"/>',
  bolt: '<path d="m13 2-9 12h7l-1 8L21 9h-8z"/>',
  arrow: '<path d="M5 12h14m-5-5 5 5-5 5"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v6m0-10v.01"/>',
  map: '<path d="m3 5 6-2 6 2 6-2v16l-6 2-6-2-6 2zm6-2v16m6-14v16"/>',
  layers: '<path d="m12 3 10 5-10 5L2 8zm-10 10 10 5 10-5M2 18l10 5 10-5"/>',
  clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l4 2"/>',
  target: '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>',
  trophy: '<path d="M8 3h8v7a4 4 0 0 1-8 0zm0 1H4v3a4 4 0 0 0 4 4m8-7h4v3a4 4 0 0 1-4 4m-4 3v6m-5 1h10"/>',
  download: '<path d="M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5"/>',
  upload: '<path d="M12 16V4m-5 5 5-5 5 5M4 16v5h16v-5"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  close: '<path d="m6 6 12 12M6 18 18 6"/>',
  check: '<path d="m5 12 4 4L19 6"/>',
  calendar: '<rect x="3" y="5" width="18" height="16" rx="2"/><path d="M7 3v4m10-4v4M3 11h18m-13 4h2m4 0h2"/>',
};
const $ = (selector, scope = document) => scope.querySelector(selector);
const $$ = (selector, scope = document) => [...scope.querySelectorAll(selector)];
const esc = value => String(value ?? '').replace(/[&<>"']/g, char => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[char]));
const icon = name => `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true">${iconPaths[name] || iconPaths.info}</svg>`;
const number = value => Number.isFinite(Number(value)) ? new Intl.NumberFormat('en-US').format(Number(value)) : '—';
const percentage = (value, precision = 1) => Number.isFinite(Number(value)) && value !== null ? `${(Number(value) * 100).toFixed(precision)}%` : '—';
const formatDate = value => {
  if (!value) return 'Not recorded';
  const date = new Date(String(value).length === 10 ? `${value}T12:00:00` : value);
  return Number.isNaN(date.valueOf()) ? String(value) : date.toLocaleDateString('en-US', {month: 'short', day: 'numeric', year: 'numeric'});
};
const readable = value => String(value ?? '').replaceAll('_', ' ').replace(/\b\w/g, letter => letter.toUpperCase());
const state = {dashboard: null, entries: [], circuit: '', predictions: [], view: 'overview', predicting: false, training: false};
const teamColors = {red_bull: '#4c79f5', red_bull_racing: '#4c79f5', ferrari: '#f34b43', mclaren: '#fda241', mercedes: '#58cdbb', aston_martin: '#58a58c', alpine: '#d27cb4', alphatauri: '#a6b9cd', rb: '#84a4ed', haas: '#c4c9ce', williams: '#58a6e3', alfa: '#a94a5d', alfa_romeo: '#a94a5d', sauber: '#90bd5b', kick_sauber: '#90bd5b'};
const colorFor = driver => /^#[\da-f]{3,8}$/i.test(driver?.color || '') ? driver.color : teamColors[driver?.constructor_id] || '#949daf';
const getDriver = id => state.dashboard?.drivers?.find(driver => String(driver.driver_id) === String(id));
const allConstructors = () => {
  const constructors = new Map();
  for (const constructor of state.dashboard?.constructors || []) constructors.set(String(constructor.constructor_id), constructor);
  for (const driver of state.dashboard?.drivers || []) constructors.set(String(driver.constructor_id), {constructor_id: driver.constructor_id, constructor_name: driver.constructor_name || readable(driver.constructor_id)});
  return [...constructors.values()].sort((a, b) => a.constructor_name.localeCompare(b.constructor_name));
};

function fillIcons(scope = document) { $$('[data-icon]', scope).forEach(element => { element.innerHTML = icon(element.dataset.icon); }); }
function toast(message, isError = false) {
  const element = $('#toast');
  element.textContent = message;
  element.classList.toggle('error', isError);
  element.hidden = false;
  window.clearTimeout(toast.timer);
  toast.timer = window.setTimeout(() => { element.hidden = true; }, isError ? 8000 : 4500);
}
async function request(path, options = {}) {
  const response = await fetch(path, {headers: options.body instanceof FormData ? undefined : {'Content-Type': 'application/json'}, ...options});
  let result;
  try { result = await response.json(); } catch { throw new Error(`The server returned an unexpected response (${response.status}).`); }
  if (!response.ok) {
    const detail = result.detail || result.error || 'The request could not be completed.';
    throw new Error(Array.isArray(detail) ? detail.map(item => item.msg || String(item)).join('; ') : typeof detail === 'object' ? JSON.stringify(detail) : detail);
  }
  return result;
}
function setButtonBusy(button, busy, label) {
  if (!button) return;
  if (busy) { button.dataset.originalContent = button.innerHTML; button.disabled = true; button.innerHTML = `${icon('refresh')}<span>${esc(label)}</span>`; button.classList.add('spinning'); }
  else { button.disabled = false; button.innerHTML = button.dataset.originalContent || button.innerHTML; button.classList.remove('spinning'); }
}

function navigate() {
  const requested = location.hash.slice(1) || 'overview';
  const view = ['overview', 'simulator', 'insights', 'dataset'].includes(requested) ? requested : 'overview';
  state.view = view;
  $$('.view').forEach(section => { section.hidden = !state.dashboard || section.id !== `view-${view}`; });
  $$('.nav-link').forEach(link => { const active = link.dataset.view === view; link.classList.toggle('active', active); if (active) link.setAttribute('aria-current', 'page'); else link.removeAttribute('aria-current'); });
  $('#breadcrumb-current').textContent = {overview: 'Overview', simulator: 'Race simulator', insights: 'Model insights', dataset: 'Dataset'}[view];
  document.title = `${{overview: 'Overview', simulator: 'Race simulator', insights: 'Model insights', dataset: 'Dataset'}[view]} · ApexPredict`;
}

function stat(label, value, detail, iconName, highlight = '') {
  return `<article class="stat-card"><div class="stat-label">${esc(label)}${icon(iconName)}</div><div class="stat-value">${value}</div><div class="stat-detail">${highlight ? `<span class="stat-highlight">${esc(highlight)}</span>` : ''}${esc(detail)}</div></article>`;
}
function renderStats() {
  const {dataset: data, model} = state.dashboard;
  const seasons = data.seasons || [];
  const seasonRange = seasons.length ? `${seasons[0]}<span class="stat-unit">— ${esc(seasons.at(-1))}</span>` : '—';
  const demo = data.kind === 'demo';
  const preview = /preview/i.test(model.name || '');
  $('#overview-stats').innerHTML = [
    stat('Race events', number(data.races), demo ? 'Generated demonstration races' : 'Historical Grands Prix', 'flag'),
    stat('Driver results', number(data.rows), 'Race entries processed', 'database'),
    stat('Winner accuracy', percentage(model.winner_accuracy), `${number(model.validation_races)} held-out ${demo ? 'demo ' : ''}races`, 'target'),
    stat('Season coverage', seasonRange, `${number(seasons.length)} seasons in the dataset`, 'calendar'),
  ].join('');
  $('#insight-stats').innerHTML = [
    stat('Winner accuracy', percentage(model.winner_accuracy), demo ? 'Measured on generated outcomes' : 'Correct top-ranked winner', 'target'),
    stat('Winner in top 3', percentage(model.top3_accuracy), 'Actual winner among top 3 forecasts', 'trophy'),
    stat('Pole baseline', percentage(model.baseline_accuracy), 'Pick the pole sitter to win', 'flag'),
    stat('Winner log loss', model.log_loss == null ? '—' : Number(model.log_loss).toFixed(3), 'Lower is better', 'chart'),
  ].join('');
  $('#dataset-stats').innerHTML = [
    stat('Race events', number(data.races), demo ? 'Generated demonstration races' : 'Historical Grands Prix', 'flag'),
    stat('Driver results', number(data.rows), 'One driver per race per row', 'database'),
    stat('Earlier races', number(model.trained_races), 'Earlier partition used for validation', 'layers'),
    stat('Validation races', number(model.validation_races), 'Later events reserved for evaluation', 'target'),
  ].join('');
}

function renderCircuitSelects() {
  const options = (state.dashboard.circuits || []).map(circuit => `<option value="${esc(circuit.circuit_id)}">${esc(circuit.name || readable(circuit.circuit_id))}</option>`).join('');
  $('#overview-circuit').innerHTML = options;
  $('#simulator-circuit').innerHTML = options;
  $('#overview-circuit').value = state.circuit;
  $('#simulator-circuit').value = state.circuit;
  renderCircuit();
}
function renderCircuit() {
  const circuit = state.dashboard.circuits?.find(item => String(item.circuit_id) === String(state.circuit));
  $('#circuit-name').textContent = circuit?.name || readable(state.circuit);
  $('#circuit-country').textContent = circuit?.country ? circuit.country.toUpperCase() : 'SELECTED VENUE';
}

function renderGrid() {
  const drivers = state.dashboard.drivers || [];
  const constructors = allConstructors();
  state.entries.sort((a, b) => a.grid - b.grid);
  $('#grid-count').textContent = `${state.entries.length} drivers`;
  $('#grid-body').innerHTML = state.entries.map((entry, index) => {
    const driver = getDriver(entry.driver_id);
    return `<tr><td><input class="grid-position" type="number" min="1" max="${state.entries.length}" value="${entry.grid}" data-entry="${index}" data-field="grid" aria-label="Starting position for ${esc(driver?.driver_name || entry.driver_id)}"></td><td><select class="grid-select" data-entry="${index}" data-field="driver_id" aria-label="Driver in position ${entry.grid}">${drivers.map(item => `<option value="${esc(item.driver_id)}" ${String(item.driver_id) === String(entry.driver_id) ? 'selected' : ''}>${esc(item.driver_name)}</option>`).join('')}</select></td><td><select class="grid-select" data-entry="${index}" data-field="constructor_id" aria-label="Constructor for ${esc(driver?.driver_name || entry.driver_id)}">${constructors.map(item => `<option value="${esc(item.constructor_id)}" ${String(item.constructor_id) === String(entry.constructor_id) ? 'selected' : ''}>${esc(item.constructor_name)}</option>`).join('')}</select></td><td><button class="remove-driver" type="button" data-remove="${index}" aria-label="Remove ${esc(driver?.driver_name || entry.driver_id)}" ${state.entries.length <= 2 ? 'disabled' : ''}>${icon('close')}</button></td></tr>`;
  }).join('');
  $('#add-driver').disabled = state.entries.length >= Math.min(drivers.length, 30);
}

function normalizedPrediction(item, index) {
  const driver = getDriver(item.driver_id) || {};
  return {...driver, ...item, driver_name: item.driver_name || driver.driver_name || readable(item.driver_id), constructor_name: item.constructor_name || driver.constructor_name || readable(item.constructor_id), win_probability: Number(item.win_probability ?? item.probability ?? 0), position: index + 1};
}
function probabilityRow(item, index) {
  const width = Math.max(0, Math.min(100, item.win_probability * 100));
  return `<div class="probability-row" style="--driver-color:${colorFor(item)}"><span class="probability-position">${String(index + 1).padStart(2, '0')}</span><span class="probability-driver"><span class="team-dot"></span><span title="${esc(item.driver_name)}">${esc(item.driver_name)}</span></span><span class="probability-bar" role="img" aria-label="${esc(item.driver_name)} ${percentage(item.win_probability)} chance of winning"><span style="width:${width}%"></span></span><span class="probability-value">${percentage(item.win_probability)}</span></div>`;
}
function renderPredictions(predictions) {
  const list = predictions.map(normalizedPrediction).sort((a, b) => b.win_probability - a.win_probability);
  state.predictions = list;
  if (!list.length) {
    $('#forecast-content').innerHTML = '<div class="empty-state">No predictions were returned. Check your starting grid and try again.</div>';
    $('#simulator-predictions').innerHTML = '<div class="empty-state">No forecast available.</div>';
    return;
  }
  const leader = list[0];
  const probability = Math.max(0, Math.min(1, leader.win_probability));
  const driverNumber = leader.number || leader.code || (leader.driver_name || 'AP').split(' ').map(part => part[0]).join('').slice(0, 2);
  const remaining = list.slice(5).reduce((sum, item) => sum + item.win_probability, 0);
  $('#forecast-content').innerHTML = `<div class="forecast-leader" style="--driver-color:${colorFor(leader)}"><div class="driver-number">${esc(driverNumber)}</div><div><div class="leader-label">PROJECTED RACE WINNER</div><h3 class="leader-name">${esc(leader.driver_name)}</h3><div class="leader-team"><span class="team-dot"></span>${esc(leader.constructor_name)}</div></div><div class="probability-ring" role="img" aria-label="${esc(leader.driver_name)} ${percentage(probability)} chance of winning"><svg viewBox="0 0 80 80" aria-hidden="true"><circle class="ring-bg" cx="40" cy="40" r="35"/><circle class="ring-fill" cx="40" cy="40" r="35" stroke-dasharray="${probability * 219.91} 219.91"/></svg><div><strong>${percentage(probability)}</strong><small>WIN PROBABILITY</small></div></div></div><div class="forecast-divider">THE CONTENDERS</div>${list.slice(1, 5).map((item, index) => probabilityRow(item, index + 1)).join('')}${list.length > 5 ? `<div class="forecast-other"><span>Rest of the field · ${list.length - 5} drivers</span><span>${percentage(remaining)} combined</span></div>` : ''}`;
  const circuit = state.dashboard.circuits?.find(item => String(item.circuit_id) === String(state.circuit));
  $('#simulator-predictions').innerHTML = `<div class="simulator-context">${esc(circuit?.name || readable(state.circuit))} · ${list.length} drivers · win probabilities sum to ${percentage(list.reduce((sum, item) => sum + item.win_probability, 0), 0)}</div>${list.map(probabilityRow).join('')}`;
  $('.forecast-panel .badge-red').innerHTML = `<span class="status-dot"></span>${state.dashboard.dataset.kind === 'demo' ? 'DEMO FORECAST' : 'MODEL FORECAST'}`;
}

function markForecastStale() {
  if (!state.predictions.length) return;
  $('.forecast-panel .badge-red').innerHTML = '<span class="status-dot"></span>GRID CHANGED';
  const context = $('.simulator-context');
  if (context) context.textContent = 'Starting grid changed. Select Predict race to update these results.';
}

function renderChart(target, suffix) {
  const model = state.dashboard.model;
  const evaluation = model.evaluation || [];
  if (!evaluation.length) { $(target).innerHTML = '<div class="empty-state">Evaluation results will appear after the model is trained.</div>'; return; }
  const width = 640, height = 210, left = 42, top = 20, right = 14, bottom = 30;
  const chartWidth = width - left - right, chartHeight = height - top - bottom;
  let correct = 0;
  const points = evaluation.map((item, index) => {
    correct += item.correct ? 1 : 0;
    return {x: left + (evaluation.length === 1 ? chartWidth / 2 : index / (evaluation.length - 1) * chartWidth), y: top + (1 - correct / (index + 1)) * chartHeight, accuracy: correct / (index + 1)};
  });
  const line = points.map((point, index) => `${index ? 'L' : 'M'}${point.x.toFixed(2)},${point.y.toFixed(2)}`).join(' ');
  const area = `${line} L${points.at(-1).x},${top + chartHeight} L${points[0].x},${top + chartHeight}Z`;
  const grid = [0, .25, .5, .75, 1].map(value => { const y = top + (1 - value) * chartHeight; return `<line class="chart-grid" x1="${left}" x2="${width - right}" y1="${y}" y2="${y}"/><text class="chart-label" x="${left - 8}" y="${y + 3}" text-anchor="end">${Math.round(value * 100)}%</text>`; }).join('');
  const baseline = Number(model.baseline_accuracy || 0);
  const baselineY = top + (1 - baseline) * chartHeight;
  const firstLabel = evaluation[0]?.race_name || 'First race';
  const lastLabel = evaluation.at(-1)?.race_name || 'Latest race';
  const abbreviate = label => label.length > 23 ? `${label.slice(0, 20)}…` : label;
  $(target).innerHTML = `<div class="chart-wrap"><svg class="performance-chart" viewBox="0 0 ${width} ${height}" role="img" aria-labelledby="chart-title-${suffix} chart-desc-${suffix}"><title id="chart-title-${suffix}">Cumulative winner prediction accuracy</title><desc id="chart-desc-${suffix}">The model correctly selected the winner in ${percentage(model.winner_accuracy)} of ${evaluation.length} validation races. The pole-position baseline achieved ${percentage(baseline)}.</desc><defs><linearGradient id="chart-gradient-${suffix}" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#ff4a3a" stop-opacity=".18"/><stop offset="100%" stop-color="#ff4a3a" stop-opacity="0"/></linearGradient></defs>${grid}<path d="${area}" fill="url(#chart-gradient-${suffix})"/><line class="chart-baseline" x1="${left}" x2="${width - right}" y1="${baselineY}" y2="${baselineY}"/><path class="chart-model" d="${line}"/>${points.map((point, index) => `<circle cx="${point.x}" cy="${point.y}" r="${index === points.length - 1 ? 3 : 2}" fill="#ff4a3a"><title>${esc(evaluation[index].race_name)}: ${percentage(point.accuracy)} cumulative accuracy</title></circle>`).join('')}<text class="chart-label" x="${left}" y="${height - 9}">${esc(abbreviate(firstLabel))}</text><text class="chart-label" x="${width - right}" y="${height - 9}" text-anchor="end">${esc(abbreviate(lastLabel))}</text></svg></div>`;
}

function renderInsights() {
  const model = state.dashboard.model;
  renderChart('#overview-chart', 'overview');
  renderChart('#insights-chart', 'insights');
  $('#model-name').textContent = model.name || 'Race outcome model';
  $('#feature-list').innerHTML = (model.features || []).map(feature => `<span class="feature-chip">${esc(typeof feature === 'object' ? feature.name || JSON.stringify(feature) : readable(feature))}</span>`).join('') || '<span class="muted-copy">Feature details are not available for this model.</span>';
  const evaluation = model.evaluation || [];
  $('#validation-count').textContent = `${evaluation.length} races`;
  $('#evaluation-body').innerHTML = [...evaluation].reverse().map(race => `<tr><td>${esc(race.race_name || 'Race')}</td><td>${esc(formatDate(race.date))}</td><td>${esc(race.predicted_winner || '—')}</td><td>${esc(race.actual_winner || '—')}</td><td>${race.correct ? `<span class="result-correct">${icon('check')}Correct</span>` : '<span class="result-miss">Missed</span>'}</td></tr>`).join('') || '<tr><td colspan="5">No validation results available.</td></tr>';
}

function renderDataset() {
  const data = state.dashboard.dataset;
  const model = state.dashboard.model;
  const demo = data.kind === 'demo';
  const preview = /preview/i.test(model.name || '');
  const seasons = data.seasons || [];
  const range = seasons.length ? `${seasons[0]} – ${seasons.at(-1)}` : '—';
  const custom = data.kind === 'custom';
  const dataLabel = demo ? 'SYNTHETIC DEMO' : custom ? 'CUSTOM DATA' : 'HISTORICAL RESULTS';
  $('#dataset-summary-body').innerHTML = `<div class="summary-stat"><span>Seasons</span><strong>${esc(range)}</strong></div><div class="summary-stat"><span>Race events</span><strong>${number(data.races)}</strong></div><div class="summary-stat"><span>Data type</span><strong style="color:${demo ? '#e0b77a' : '#92ceaa'}">${dataLabel}</strong></div>`;
  $('#provenance-body').innerHTML = `<div class="provenance-type" ${demo ? 'style="color:#e0b77a;background:#312920;border-color:#564432"' : ''}><span class="status-dot" ${demo ? 'style="background:#e0b77a"' : ''}></span>${demo ? 'Synthetic demonstration dataset' : custom ? 'Custom imported dataset · source unverified' : 'Historical race results'}</div><div class="provenance-source">${esc(data.source || 'User-supplied race results')}</div><p class="provenance-description">${demo ? 'Driver and circuit names provide context, but the race outcomes in this dataset are generated. These forecasts and evaluation scores demonstrate the application; they do not establish accuracy on real Formula 1 races. Import historical results to evaluate real races.' : esc(data.description || 'Race result records are transformed into pre-race features. Verify the source and completeness of imported data before interpreting forecasts.')}</p><div class="provenance-item"><span>Season coverage</span><strong>${esc(range)}</strong></div><div class="provenance-item"><span>Latest race</span><strong>${esc(typeof data.last_race === 'object' ? data.last_race.race_name || data.last_race.date || '—' : data.last_race || '—')}</strong></div><div class="provenance-item"><span>Last updated</span><strong>${esc(formatDate(data.last_updated))}</strong></div><div class="provenance-item"><span>Active model</span><strong>${esc(model.name || 'Race outcome model')}</strong></div>`;
  const columns = [['season', 'integer'], ['round', 'integer'], ['race_name', 'text'], ['date', 'YYYY-MM-DD'], ['circuit_id', 'text'], ['driver_id', 'text'], ['driver_name', 'text'], ['constructor_id', 'text'], ['constructor_name', 'text'], ['grid', 'integer'], ['position', 'integer'], ['points', 'number'], ['status', 'text']];
  $('#schema-columns').innerHTML = columns.map(([name, type]) => `<span class="schema-chip">${name}<small>${type}</small></span>`).join('');
  $('#connection-status').innerHTML = `<span class="status-dot" ${demo ? 'style="background:#e0b77a"' : ''}></span>${demo ? 'DEMO DATA · Generated outcomes' : custom ? 'CUSTOM DATA · Source unverified' : 'Historical data · Model ready'}`;
  const forecastBadge = $('.forecast-panel .badge-red');
  forecastBadge.innerHTML = `<span class="status-dot"></span>${demo ? 'DEMO FORECAST' : 'MODEL FORECAST'}`;
  const footerNote = $('.forecast-panel .panel-footer>span');
  footerNote.innerHTML = `${icon('info')}${demo ? 'Synthetic demo. Import historical results for real race analysis.' : 'Win probabilities are model estimates, not guarantees.'}`;
  $('.model-note p').textContent = demo ? 'Preview the workflow with generated data. Import real results to evaluate historical race performance.' : preview ? 'A transparent form-and-grid scorer is active. Explore its chronological evaluation and assumptions.' : 'Trained on race history. Tested on later races. See exactly how the model performs.';
  $('.sidebar-bottom>div>span').textContent = preview ? 'Standard-library form scorer' : 'Pandas · NumPy · scikit-learn';
  const processSteps = $$('.process-step');
  $('h3', processSteps[0]).textContent = 'Prepare the race data';
  $('p', processSteps[0]).textContent = preview ? 'Race results are validated and organized into complete chronological events.' : 'Pandas cleans driver results into a consistent race-level dataset.';
  $('h3', processSteps[1]).textContent = preview ? 'Score from earlier races' : 'Learn from earlier races';
  $('p', processSteps[1]).textContent = preview ? 'A fixed formula combines starting position, earlier driver form, and constructor performance.' : 'Starting position and past performance describe each driver before the lights go out.';
  $$('[data-action="retrain"]').forEach(button => { if (!button.disabled) button.innerHTML = `${icon('refresh')}<span>${preview ? 'Refresh scorer' : 'Retrain model'}</span>`; });
  const uploadButton = $('#upload-button');
  if (!uploadButton.disabled) uploadButton.innerHTML = `${icon('upload')}<span>${preview ? 'Import & refresh scorer' : 'Import & train model'}</span>`;
}

function hydrate(dashboard, resetEntries = true) {
  if (!dashboard?.dataset || !dashboard?.model) throw new Error('The server returned incomplete dashboard data.');
  state.dashboard = dashboard;
  if (resetEntries) {
    state.entries = (dashboard.default_grid || []).map((entry, index) => ({driver_id: entry.driver_id, constructor_id: entry.constructor_id || getDriver(entry.driver_id)?.constructor_id, grid: Number(entry.grid) || index + 1}));
    state.entries.sort((a, b) => a.grid - b.grid).forEach((entry, index) => { entry.grid = index + 1; });
    state.circuit = dashboard.default_circuit_id || dashboard.circuits?.[0]?.circuit_id || '';
  }
  renderStats();
  renderCircuitSelects();
  renderGrid();
  renderInsights();
  renderDataset();
  $('#loading-screen').hidden = true;
  $('#page-error').hidden = true;
  navigate();
}

async function runPrediction(sourceButton = null, silent = false) {
  if (state.predicting || !state.dashboard) return;
  if (state.entries.length < 2) { toast('Add at least two drivers to build a forecast.', true); return; }
  if (new Set(state.entries.map(entry => entry.driver_id)).size !== state.entries.length) { toast('Each driver can appear only once on the starting grid.', true); return; }
  state.predicting = true;
  const configurationControls = $$('#grid-body input, #grid-body select, #grid-body button, #add-driver, #reset-grid, #overview-circuit, #simulator-circuit, [data-action="retrain"], #upload-button, #csv-file');
  configurationControls.forEach(control => { control.dataset.wasDisabled = String(control.disabled); control.disabled = true; });
  const buttons = [$('#run-forecast'), $('#simulate-race')];
  buttons.forEach(button => setButtonBusy(button, true, 'Predicting…'));
  try {
    const result = await request('/api/predict', {method: 'POST', body: JSON.stringify({circuit_id: state.circuit, entries: state.entries.map(entry => ({...entry, grid: Number(entry.grid)}))})});
    renderPredictions(result.predictions || []);
    if (!silent) toast('Race forecast updated.');
  } catch (error) {
    toast(error.message, true);
    if (silent) $('#forecast-content').innerHTML = `<div class="empty-state"><h3>Forecast unavailable</h3><p>${esc(error.message)}</p><p>Edit the grid and run a prediction to try again.</p></div>`;
  } finally {
    state.predicting = false;
    buttons.forEach(button => setButtonBusy(button, false));
    configurationControls.forEach(control => { control.disabled = control.dataset.wasDisabled === 'true'; });
  }
}

async function loadDashboard() {
  $('#loading-screen').hidden = false;
  $('#page-error').hidden = true;
  try { hydrate(await request('/api/dashboard')); await runPrediction(null, true); }
  catch (error) {
    $('#loading-screen').hidden = true;
    $('#page-error').hidden = false;
    $('#page-error').innerHTML = `<strong>We couldn’t get the grid ready.</strong><br>${esc(error.message)}<br><button class="button button-secondary" id="retry-load">${icon('refresh')}Try again</button>`;
    $('#retry-load').addEventListener('click', loadDashboard);
    $('#connection-status').innerHTML = '<span class="status-dot" style="background:#ff4a3a"></span>Server unavailable';
  }
}

function bindEvents() {
  window.addEventListener('hashchange', navigate);
  $('#run-forecast').addEventListener('click', event => runPrediction(event.currentTarget));
  $('#simulate-race').addEventListener('click', event => runPrediction(event.currentTarget));
  for (const selector of ['#overview-circuit', '#simulator-circuit']) {
    $(selector).addEventListener('change', event => {
      state.circuit = event.target.value;
      $('#overview-circuit').value = state.circuit;
      $('#simulator-circuit').value = state.circuit;
      renderCircuit();
      runPrediction(null, true);
    });
  }
  $('#reset-grid').addEventListener('click', () => { hydrate(state.dashboard); toast('Starting grid restored.'); runPrediction(null, true); });
  $('#grid-body').addEventListener('change', event => {
    const input = event.target;
    if (!input.dataset.field) return;
    const index = Number(input.dataset.entry);
    const entry = state.entries[index];
    if (!entry) return;
    if (input.dataset.field === 'grid') {
      const position = Number(input.value);
      if (!Number.isInteger(position) || position < 1 || position > state.entries.length) { toast(`Choose a starting position from 1 to ${state.entries.length}.`, true); input.value = entry.grid; return; }
      const other = state.entries.find(item => item.grid === position);
      if (other && other !== entry) other.grid = entry.grid;
      entry.grid = position;
    } else if (input.dataset.field === 'driver_id') {
      const other = state.entries.find(item => String(item.driver_id) === input.value);
      const previous = entry.driver_id;
      if (other && other !== entry) { other.driver_id = previous; other.constructor_id = getDriver(previous)?.constructor_id || other.constructor_id; }
      entry.driver_id = input.value;
      entry.constructor_id = getDriver(input.value)?.constructor_id || entry.constructor_id;
    } else entry.constructor_id = input.value;
    renderGrid();
    markForecastStale();
  });
  $('#grid-body').addEventListener('click', event => {
    const button = event.target.closest('[data-remove]');
    if (!button || state.entries.length <= 2) return;
    state.entries.splice(Number(button.dataset.remove), 1);
    state.entries.forEach((entry, index) => { entry.grid = index + 1; });
    renderGrid();
    markForecastStale();
  });
  $('#add-driver').addEventListener('click', () => {
    const unused = state.dashboard.drivers.find(driver => !state.entries.some(entry => String(entry.driver_id) === String(driver.driver_id)));
    if (!unused) return;
    state.entries.push({driver_id: unused.driver_id, constructor_id: unused.constructor_id, grid: state.entries.length + 1});
    renderGrid();
    markForecastStale();
  });
  $$('[data-action="retrain"]').forEach(button => button.addEventListener('click', async () => {
    if (state.training) return;
    state.training = true;
    const buttons = $$('[data-action="retrain"]');
    const preview = state.dashboard?.model?.engine === 'heuristic';
    buttons.forEach(element => setButtonBusy(element, true, preview ? 'Refreshing…' : 'Training…'));
    try {
      const result = await request('/api/model/train', {method: 'POST'});
      hydrate(result.dataset && result.model ? result : await request('/api/dashboard'), false);
      await runPrediction(null, true);
      toast(preview ? 'Form scorer and race forecast refreshed.' : 'Model retrained and forecast refreshed.');
    } catch (error) { toast(error.message, true); }
    finally { state.training = false; buttons.forEach(element => setButtonBusy(element, false)); }
  }));
  const fileInput = $('#csv-file');
  const showFile = () => {
    const file = fileInput.files[0];
    $('#selected-file').hidden = !file;
    if (file) $('#selected-file').textContent = `${file.name} · ${(file.size / 1024).toFixed(1)} KB`;
  };
  fileInput.addEventListener('change', showFile);
  const dropZone = $('#drop-zone');
  ['dragenter', 'dragover'].forEach(eventName => dropZone.addEventListener(eventName, event => { event.preventDefault(); dropZone.classList.add('drag-over'); }));
  ['dragleave', 'drop'].forEach(eventName => dropZone.addEventListener(eventName, event => { event.preventDefault(); dropZone.classList.remove('drag-over'); }));
  dropZone.addEventListener('drop', event => { if (event.dataTransfer.files.length) { fileInput.files = event.dataTransfer.files; showFile(); } });
  $('#upload-form').addEventListener('submit', async event => {
    event.preventDefault();
    const file = fileInput.files[0];
    if (!file) { toast('Select a CSV file to import.', true); return; }
    if (!file.name.toLowerCase().endsWith('.csv')) { toast('Choose a file with a .csv extension.', true); return; }
    if (file.size > 8 * 1024 * 1024) { toast('Choose a CSV file smaller than 8 MB.', true); return; }
    const body = new FormData();
    body.append('file', file);
    const button = $('#upload-button');
    const preview = state.dashboard?.model?.engine === 'heuristic';
    setButtonBusy(button, true, preview ? 'Importing & refreshing…' : 'Importing & training…');
    try {
      const result = await request('/api/data/upload', {method: 'POST', body});
      hydrate(result.dataset && result.model ? result : await request('/api/dashboard'));
      await runPrediction(null, true);
      fileInput.value = '';
      showFile();
      toast(preview ? 'Race results imported and form scorer refreshed.' : 'Race results imported and model retrained.');
    } catch (error) { toast(error.message, true); }
    finally { setButtonBusy(button, false); }
  });
}

fillIcons();
bindEvents();
navigate();
loadDashboard();
