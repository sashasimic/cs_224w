"use strict";
const data = JSON.parse(document.getElementById("experiment-data").textContent);
const page = document.body.dataset.page;
const studies = data.studies;
const labels = {
  baseline: "Real-only baseline", recent: "Recent-window updates", expanding: "Expanding-window refit",
  frozen: "Frozen initial fit", real_4_epochs: "Real data · 4 update epochs", real_8_epochs: "Real data · 8 update epochs",
  real_replay: "Additional real replay", bootstrap: "20% additive block bootstrap", constraints: "JAO constraint nodes",
  bootstrap_constraints: "Bootstrap + constraint nodes", jao_summaries: "JAO zone summaries", early_stop: "54-epoch initial refit",
  real_fixed: "Real only · fixed fit", real_rolling: "Real only · two-month updates",
  sim_fixed: "Monte Carlo · fixed fit", sim_rolling: "Monte Carlo · two-month updates",
};
const format = (n) => Number.isFinite(n) ? n.toFixed(3) : "—";
const signed = (n) => Number.isFinite(n) ? (n > 0 ? "+" : "") + n.toFixed(4) : "—";
const byId = (id) => document.getElementById(id);
function node(tag, text, className) {
  const result = document.createElement(tag);
  if (text !== undefined) result.textContent = text;
  if (className) result.className = className;
  return result;
}
function table(id, headings, rows, bestColumn) {
  const container = byId(id);
  if (!container) return;
  const wrap = node("div", undefined, "table-wrap");
  wrap.tabIndex = 0;
  wrap.setAttribute("role", "region");
  wrap.setAttribute("aria-label", id.replaceAll("-", " "));
  const result = node("table");
  const head = node("thead");
  const header = node("tr");
  for (const heading of headings) { const cell = node("th", heading); cell.scope = "col"; header.append(cell); }
  head.append(header);
  const body = node("tbody");
  for (const row of rows) {
    const tr = node("tr");
    row.forEach((value, index) => {
      const cell = node(index === 0 ? "th" : "td", value);
      if (index === 0) cell.scope = "row";
      if (index === bestColumn && rows.every((other) => Number(other[index]) >= Number(value))) cell.className = "best";
      tr.append(cell);
    });
    body.append(tr);
  }
  result.append(head, body);
  wrap.append(result);
  container.replaceChildren(wrap);
}
function metric() { return byId("metric")?.value || "mae"; }
function cohort(id, study) {
  const sample = data.cohorts[study.cohort];
  const seeds = study.summary.seeds;
  byId(id).textContent = (sample.split === "validation" ? "Validation" : "Test") + " · delivery dates " + sample.period.join(" to ") + " · " + sample.zone_hours.toLocaleString("en")
    + " observed zone-hours · " + sample.graph_zones + " graph zones · seeds " + seeds.join(", ") + ".";
}
function scoreNote(id, cohortKey, options={}) {
  MetricContext.append(byId(id),MetricContext.describe(data.cohorts,cohortKey,options),id+'-context');
}
function scores(id, values, cohortKey, options={}) {
  const measure=options.metric || metric();
  const split=data.cohorts[cohortKey].split==='validation'?'Validation':'Test';
  table(id, ["Training recipe", `${split} ${MetricContext.definitions[measure].label} (${MetricContext.definitions[measure].unit})`], Object.entries(values).map(([name, score]) => [labels[name] || name, format(score[measure])]), 1);
  scoreNote(id,cohortKey,{...options,metric:measure});
}
function comparisons(id, values, names, cohortKey="full", seeds=[0,1,2]) {
  const entries = names ? names.map((key) => [key, values[key]]) : Object.entries(values);
  table(id, ["Overall price comparison", "Test price Δ MAE (EUR/MWh)", "Paired 95% interval"], entries.map(([key, score]) => {
    const [a, b] = key.split("_minus_");
    return [(labels[a] || a) + " minus " + (labels[b] || b), signed(score.delta), score.ci95.map(signed).join(" to ")];
  }));
  scoreNote(id,cohortKey,{metric:"mae",seeds});
}
function appendOptions(id, values) {
  for (const value of values) { const option = node("option", value); option.value = value; byId(id).append(option); }
}
function baselineEffects(scores, paired, measure = metric()) {
  return Object.entries(scores).filter(([name]) => name !== "baseline").map(([name, row]) => {
    const result = { label: labels[name], value: row[measure] - scores.baseline[measure] };
    const comparison = paired[name + "_minus_baseline"];
    if (measure === "mae" && comparison) {
      result.low = comparison.ci95[0];
      result.high = comparison.ci95[1];
    }
    return result;
  });
}
function updates() {
  const study = studies.updates;
  cohort("cohort", study);
  const blocks = [...new Set(study.blocks.map((row) => row.block))];
  appendOptions("block", blocks);
  recipeLegend();
  function render() {
    const seed = byId("seed").value;
    const block = byId("block").value;
    const summary = seed === "all" ? study.summary : study.per_seed[Number(seed)];
    let values = summary.scores;
    if (block !== "all") {
      const rows = seed === "all" ? study.blocks : study.seed_blocks[Number(seed)];
      values = Object.fromEntries(rows.filter((row) => row.block === block).map((row) => [row.variant, { [metric()]: Number(row[metric()]) }]));
    }
    const selectedSeeds=seed==="all"?study.summary.seeds:[Number(seed)];
    scores("scores", values,study.cohort,{block,seeds:selectedSeeds});
    blockTrend(study, seed, block);
    seedPlot(study);
    effectPlot("update-effects", baselineEffects(summary.scores, summary.paired_comparisons, "mae"));
    table("seed-scores", ["Training recipe", "Seed 0", "Seed 1", "Seed 2"], Object.keys(study.summary.scores).map((name) => [labels[name], ...study.per_seed.map((run) => format(run.scores[name][metric()]))]));
    scoreNote("seed-scores",study.cohort,{metric:metric(),seeds:study.summary.seeds});
    comparisons("comparisons", summary.paired_comparisons,undefined,study.cohort,selectedSeeds);
  }
  for (const id of ["seed", "block", "metric"]) byId(id).addEventListener("change", render);
  byId("trend-mode").addEventListener("change", render);
  byId("trend-legend").addEventListener("change", (event) => {
    if (!byId("trend-legend").querySelector("input:checked")) event.target.checked = true;
    render();
  });
  render();
}
function augmentation() {
  const study = studies.replay;
  cohort("cohort", study);
  mixtureDiagram();
  function render() {
    const { baseline, bootstrap, real_replay } = study.summary.scores;
    scores("scores", { baseline, bootstrap, real_replay },study.cohort);
    const paired = { ...studies.constraints.summary.paired_comparisons, ...study.summary.paired_comparisons };
    effectPlot("score-effects", baselineEffects({ baseline, bootstrap, real_replay }, paired));
  }
  byId("metric").addEventListener("change", render);
  render();
  comparisons("comparisons", study.summary.paired_comparisons, ["real_replay_minus_baseline", "bootstrap_minus_real_replay"]);
  table("price-only", ["Price-only training", "Fixed fit", "Two-month updates"], [
    ["Real only", format(studies.price_only.summary.pooled.real_fixed.mae), format(studies.price_only.summary.pooled.real_rolling.mae)],
    ["20% additive Monte Carlo", format(studies.price_only.summary.pooled.sim_fixed.mae), format(studies.price_only.summary.pooled.sim_rolling.mae)],
  ]);
  scoreNote("price-only","price_only");
  table("validation-scores", ["Validation arm", "Validation price MAE (EUR/MWh)", "Steps per epoch"], studies.validation.ranked_trials.map((row) => [row.trial.replaceAll("_", " "), format(row.mae), row.training_steps_per_epoch]));
  scoreNote("validation-scores","validation_price_only",{seeds:[0]});
  table("overnight-scores", ["Price-only overnight variant", "Test price MAE (EUR/MWh)"], [...studies.overnight].sort((a, b) => Number(a.sim_rolling_mae_a) - Number(b.sim_rolling_mae_a)).map((row) => [row.variant.replaceAll("_", " "), format(Number(row.sim_rolling_mae_a))]));
  scoreNote("overnight-scores","price_only");
}
function constraints() {
  const study = studies.constraints;
  cohort("cohort", study);
  byId("constraint-view").addEventListener("change", constraintDiagram);
  constraintDiagram();
  function render() {
    const { baseline, constraints, bootstrap_constraints } = study.summary.scores;
    scores("scores", { baseline, jao_summaries: studies.replay.summary.scores.jao_summaries, constraints, bootstrap_constraints },study.cohort);
    const paired = { ...study.summary.paired_comparisons, ...studies.replay.summary.paired_comparisons };
    effectPlot("score-effects", baselineEffects({
      baseline, jao_summaries: studies.replay.summary.scores.jao_summaries, constraints, bootstrap_constraints,
    }, paired));
  }
  byId("metric").addEventListener("change", render);
  render();
  comparisons("comparisons", { ...study.summary.paired_comparisons, ...studies.replay.summary.paired_comparisons }, ["constraints_minus_baseline", "jao_summaries_minus_baseline", "jao_summaries_minus_constraints", "bootstrap_constraints_minus_baseline"]);
}
function drawLoss() {
  const canvas = byId("loss-chart");
  const ctx = canvas.getContext("2d");
  const width = canvas.clientWidth, height = canvas.clientHeight;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio); canvas.height = Math.round(height * ratio);
  ctx.scale(ratio, ratio);
  const history = studies.early_stop.selection.history;
  const padding = { left: 48, right: 18, top: 20, bottom: 32 };
  const values = history.flatMap((row) => [row.train, row.val]);
  const min = Math.floor(Math.min(...values) * 20) / 20;
  const max = Math.ceil(Math.max(...values) * 20) / 20;
  const x = (epoch) => padding.left + (epoch - 1) / (history.length - 1) * (width - padding.left - padding.right);
  const y = (loss) => height - padding.bottom - (loss - min) / (max - min) * (height - padding.top - padding.bottom);
  ctx.font = "13px system-ui"; ctx.fillStyle = "#adb9c5";
  for (let i = 0; i <= 4; i++) {
    const value = min + i * (max - min) / 4;
    ctx.strokeStyle = "#35414c"; ctx.beginPath(); ctx.moveTo(padding.left, y(value)); ctx.lineTo(width - padding.right, y(value)); ctx.stroke();
    ctx.fillText(value.toFixed(2), 2, y(value) + 4);
  }
  for (const epoch of [1, 20, 40, 60, 79]) ctx.fillText(String(epoch), x(epoch) - 7, height - 8);
  for (const [key, color] of [["train", "#8ed7c1"], ["val", "#ffb17d"]]) {
    ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.beginPath();
    history.forEach((row, i) => { if (i === 0) ctx.moveTo(x(row.epoch), y(row[key])); else ctx.lineTo(x(row.epoch), y(row[key])); });
    ctx.stroke();
  }
  const best = studies.early_stop.selection;
  ctx.strokeStyle = "#ffb17d"; ctx.setLineDash([4, 4]); ctx.beginPath();
  ctx.moveTo(x(best.best_epoch), padding.top); ctx.lineTo(x(best.best_epoch), height - padding.bottom); ctx.stroke(); ctx.setLineDash([]);
}
function earlyStopping() {
  const study = studies.early_stop;
  cohort("cohort", study);
  scores("scores", study.summary.scores,study.cohort,{seeds:study.summary.seeds});
  comparisons("comparisons", study.summary.paired_comparisons,undefined,study.cohort,study.summary.seeds);
  byId("loss-caption").textContent = "Training: 2016-01-01 to 2024-03-31. Validation: 2024-04-01 to 2025-03-31. Seed 0. Composite L1 loss in transformed price-residual space, plus a 0.5-weighted border residual-spread term; no EUR/MWh unit. Loss selection ended at epoch " + study.selection.epochs + ". Best validation loss " + study.selection.best_val.toFixed(5) + " at epoch " + study.selection.best_epoch + ". Dashed line marks that epoch. Horizontal axis is training epoch.";
  new ResizeObserver(drawLoss).observe(byId("loss-chart"));
  drawLoss();
}
function markets() {
  function render() {
    const prefix = byId("market-model").value;
    const rows = data.countries.map((row) => ({ name: row.market_name, hours: Number(row[prefix + "matched_zone_hours"]),
      gat: Number(row[prefix + "gat_mae"]), benchmark: Number(row[prefix + "benchmark_mae"]),
      delta: Number(row[prefix + "gat_minus_benchmark_mae"]), gap: Number(row[prefix + "mean_gat_minus_benchmark_forecast"]) }));
    rows.sort(byId("market-order").value === "name" ? (a, b) => a.name.localeCompare(b.name) : (a, b) => (a.hours ? a.delta : Infinity) - (b.hours ? b.delta : Infinity));
    const valid = rows.filter((row) => row.hours > 0);
    const hours = valid.reduce((sum, row) => sum + row.hours, 0);
    const average = (key) => valid.reduce((sum, row) => sum + row[key] * row.hours, 0) / hours;
    byId("market-cohort").textContent = "Test · delivery dates 2025-04-01 to 2026-09-30 · " + hours.toLocaleString("en") + " matched zone-hours across " + valid.length + " markets. GAT MAE " + format(average("gat")) + "; benchmark MAE " + format(average("benchmark")) + ".";
    table("market-scores", ["Market", "Test GAT price MAE", "Test benchmark price MAE", "Test price Δ MAE", "Avg. forecast gap"], rows.map((row) => [row.name, ...(row.hours > 0 ? [format(row.gat), format(row.benchmark), signed(row.delta), signed(row.gap)] : ["—", "—", "—", "—"])]));
    scoreNote("market-scores",prefix==="recent_gat_"?"full":"price_only");
    MetricContext.append(byId("market-scores"),"Each row pools that market’s matched observed zone-hours. The line above pools all listed markets by their hour counts. The benchmark is one ridge price model; GAT errors are averaged over seeds 0, 1 and 2. The signed forecast gap is mean prediction difference, not MAE. All columns use EUR/MWh.","market-aggregation-context");
  }
  for (const id of ["market-model", "market-order"]) byId(id).addEventListener("change", render);
  render();
}
if (page === "index") {
  cohort("overview-cohort", studies.updates);
  scores("overview-scores", studies.updates.summary.scores,studies.updates.cohort);
  effectPlot("overview-effects", baselineEffects(studies.updates.summary.scores, studies.updates.summary.paired_comparisons));
} else if (page === "updates") updates();
else if (page === "augmentation") augmentation();
else if (page === "constraints") constraints();
else if (page === "early-stopping") earlyStopping();
else if (page === "markets") markets();
else if (page === "methods") {
  table("cohorts", ["Evaluation cohort", "Split", "Delivery dates", "Observed zone-hours"], Object.values(data.cohorts).map((row) => [row.description, row.split[0].toUpperCase()+row.split.slice(1), row.period.join(" to "), row.zone_hours.toLocaleString("en")]));
  table("sources", ["Source under runs/", "SHA-256"], Object.entries(data.sources));
}

for(const [index,container] of [...document.querySelectorAll('[data-score-cohort]')].entries()) {
  MetricContext.append(container,MetricContext.describe(data.cohorts,container.dataset.scoreCohort),`narrative-score-context-${index}`);
}
