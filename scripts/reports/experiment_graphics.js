/* Visual summaries use the same exported scores as the tables. */
function effectPlot(id, items, options = {}) {
  const container = byId(id);
  if (!container) return;
  const endpoints = items.flatMap((item) => [item.value, item.low ?? item.value, item.high ?? item.value]);
  const smallest = Math.min(...endpoints, 0);
  const largest = Math.max(...endpoints, 0);
  const margin = Math.max((largest - smallest) * 0.12, 0.015);
  const minimum = smallest - margin;
  const maximum = largest + margin;
  const position = (value) => (value - minimum) / (maximum - minimum) * 100;
  const plot = node("div", undefined, "effect-plot");
  for (const item of items) {
    const row = node("div", undefined, "effect-row");
    const label = node("div", item.label, "effect-label");
    const track = node("div", undefined, "effect-track");
    track.setAttribute("aria-hidden", "true");
    const zero = node("span", undefined, "effect-zero");
    zero.style.left = position(0) + "%";
    track.append(zero);
    if (item.low !== undefined) {
      const interval = node("span", undefined, "effect-interval");
      interval.style.left = position(item.low) + "%";
      interval.style.width = (position(item.high) - position(item.low)) + "%";
      track.append(interval);
    }
    const point = node("span", undefined, "effect-point");
    point.style.left = position(item.value) + "%";
    point.style.background = item.value <= 0 ? "var(--good)" : "var(--accent)";
    track.append(point);
    const detail = signed(item.value) + (item.low === undefined ? "" : " [" + signed(item.low) + ", " + signed(item.high) + "]");
    row.append(label, track, node("div", detail, "effect-value"));
    plot.append(row);
  }
  const axis = node("div", undefined, "effect-axis");
  for (const tick of [minimum, 0, maximum]) {
    const label = node("span", tick === 0 ? "0" : signed(tick));
    label.style.left = position(tick) + "%";
    axis.append(label);
  }
  plot.append(axis);
  const caption = node("p", options.caption || "Change from the baseline in EUR/MWh. Left of zero means lower error.", "meta");
  container.replaceChildren(plot, caption);
}

function canvasPlot(canvas, draw) {
  canvas.drawPlot = draw;
  if (!canvas.plotObserver) {
    canvas.plotObserver = new ResizeObserver(() => canvas.drawPlot());
    canvas.plotObserver.observe(canvas);
  }
  draw();
}

function plotContext(canvas) {
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const context = canvas.getContext("2d");
  context.scale(ratio, ratio);
  context.font = "13px system-ui";
  context.fillStyle = "#adb9c5";
  return { context, width, height };
}

const recipeColors = {
  baseline: "#adb9c5",
  real_4_epochs: "#8ed7c1",
  real_8_epochs: "#8ebdff",
  real_replay: "#d7adeb",
  bootstrap: "#ffb17d",
};

function blockTrend(study, seed, selectedBlock) {
  const canvas = byId("block-trend");
  const rows = seed === "all" ? study.blocks : study.seed_blocks[Number(seed)];
  const blocks = [...new Set(rows.map((row) => row.block))];
  const relative = byId("trend-mode").value === "difference";
  const hidden = new Set(Array.from(byId("trend-legend").querySelectorAll("input:not(:checked)")).map((input) => input.value));
  const series = Object.keys(recipeColors).filter((name) => !hidden.has(name)).map((name) => ({
    name,
    values: blocks.map((block) => {
      const value = Number(rows.find((row) => row.block === block && row.variant === name)[metric()]);
      const baseline = Number(rows.find((row) => row.block === block && row.variant === "baseline")[metric()]);
      return relative ? value - baseline : value;
    }),
  }));
  canvasPlot(canvas, () => {
    const { context: ctx, width, height } = plotContext(canvas);
    const left = 54, right = 14, top = 26, bottom = 48;
    const values = series.flatMap((line) => line.values);
    const low = Math.min(...values, ...(relative ? [0] : []));
    const high = Math.max(...values, ...(relative ? [0] : []));
    const margin = Math.max((high - low) * 0.12, 0.02);
    const minimum = low - margin, maximum = high + margin;
    const x = (index) => left + index / (blocks.length - 1) * (width - left - right);
    const y = (value) => height - bottom - (value - minimum) / (maximum - minimum) * (height - top - bottom);
    for (let i = 0; i <= 4; i++) {
      const value = minimum + i / 4 * (maximum - minimum);
      ctx.strokeStyle = "#35414c";
      ctx.beginPath(); ctx.moveTo(left, y(value)); ctx.lineTo(width - right, y(value)); ctx.stroke();
      ctx.fillText(value.toFixed(2), 0, y(value) + 4);
    }
    if (relative) {
      ctx.strokeStyle = "#adb9c5"; ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(left, y(0)); ctx.lineTo(width - right, y(0)); ctx.stroke(); ctx.setLineDash([]);
    }
    blocks.forEach((block, index) => {
      if (width < 500 && index % 2 === 1 && index !== blocks.length - 1) return;
      ctx.save(); ctx.translate(x(index), height - bottom + 12); ctx.rotate(-0.35);
      ctx.textAlign = "right"; ctx.fillText(block, 0, 0); ctx.restore();
    });
    const selected = blocks.indexOf(selectedBlock);
    if (selected >= 0) {
      ctx.fillStyle = "#ffffff12";
      ctx.fillRect(x(selected) - 9, top, 18, height - top - bottom);
      ctx.fillStyle = "#adb9c5";
    }
    for (const line of series) {
      ctx.strokeStyle = recipeColors[line.name]; ctx.lineWidth = 2;
      ctx.beginPath();
      line.values.forEach((value, index) => {
        if (index === 0) ctx.moveTo(x(index), y(value));
        else ctx.lineTo(x(index), y(value));
      });
      ctx.stroke();
      ctx.fillStyle = recipeColors[line.name];
      line.values.forEach((value, index) => {
        ctx.beginPath(); ctx.arc(x(index), y(value), 3, 0, Math.PI * 2); ctx.fill();
      });
    }
    const pickBlock = (clientX) => {
      const localX = clientX - canvas.getBoundingClientRect().left;
      const index = Math.max(0, Math.min(blocks.length - 1, Math.round((localX - left) / (width - left - right) * (blocks.length - 1))));
      byId("block").value = blocks[index];
      byId("block").dispatchEvent(new Event("change"));
    };
    canvas.onclick = (event) => pickBlock(event.clientX);
    canvas.onkeydown = (event) => {
      if (!["ArrowLeft", "ArrowRight"].includes(event.key)) return;
      event.preventDefault();
      const direction = event.key === "ArrowRight" ? 1 : -1;
      const index = Math.max(0, Math.min(blocks.length - 1, selected + direction));
      byId("block").value = blocks[index];
      byId("block").dispatchEvent(new Event("change"));
    };
  });
  const scope = seed === "all" ? "Mean of three seeds" : "Seed " + seed;
  const metricLabel = {
    mae: "Overall price MAE",
    core_mae: "CORE price MAE",
    core_spread_mae: "CORE border-spread MAE",
  }[metric()];
  byId("trend-caption").textContent = scope + " · " + metricLabel + " in EUR/MWh. "
    + (relative ? "Difference from the two-epoch real baseline. Below zero means an improvement."
      : "The vertical axis is zoomed to the observed range.")
    + " Test subset: delivery dates 2025-06-01 to 2026-09-30. Each point pools its own two-month block; it is not a validation score. Tap a block to select it in the table.";
}

function recipeLegend() {
  const legend = byId("trend-legend");
  for (const [name, color] of Object.entries(recipeColors)) {
    const label = node("label");
    const input = node("input");
    input.type = "checkbox"; input.value = name; input.checked = true;
    const swatch = node("span", undefined, "series-swatch");
    swatch.style.background = color;
    label.append(input, swatch, node("span", labels[name]));
    legend.append(label);
  }
}

function seedPlot(study) {
  const container = byId("seed-plot");
  const values = study.per_seed.flatMap((run) => Object.values(run.scores).map((row) => row[metric()]));
  const minimum = Math.min(...values) - 0.015;
  const maximum = Math.max(...values) + 0.015;
  const plot = node("div", undefined, "seed-plot");
  for (const name of Object.keys(study.summary.scores)) {
    const row = node("div", undefined, "seed-row");
    const track = node("div", undefined, "seed-track");
    study.per_seed.forEach((run, index) => {
      const value = run.scores[name][metric()];
      const dot = node("span", String(index), "seed-point seed-" + index);
      dot.style.left = (value - minimum) / (maximum - minimum) * 100 + "%";
      dot.style.top = 7 + index * 15 + "px";
      dot.title = "Seed " + index + " · " + format(value) + " EUR/MWh";
      track.append(dot);
    });
    row.append(node("div", labels[name], "effect-label"), track);
    plot.append(row);
  }
  const limits = node("div", undefined, "seed-axis");
  limits.append(node("span", format(minimum)), node("span", format(maximum)));
  plot.append(limits);
  container.replaceChildren(plot);
}

function mixtureDiagram() {
  const container = byId("mixture-diagram");
  const recipes = [
    ["Real-only epoch", 0, "", "100 original windows"],
    ["Extra real replay", 25, "replayed", "100 original + 25 replayed"],
    ["20% additive bootstrap", 25, "generated", "100 original + 25 generated"],
  ];
  for (const [title, extra, className, caption] of recipes) {
    const column = node("div", undefined, "mixture-column");
    column.append(node("h3", title));
    const grid = node("div", undefined, "window-grid");
    grid.setAttribute("aria-hidden", "true");
    for (let index = 0; index < 100 + extra; index++) {
      grid.append(node("span", undefined, index < 100 ? "original" : className));
    }
    column.append(grid, node("p", caption, "meta"));
    container.append(column);
  }
}

function constraintDiagram() {
  const canvas = byId("constraint-diagram");
  const mode = byId("constraint-view").value;
  canvasPlot(canvas, () => {
    const { context: ctx, width, height } = plotContext(canvas);
    const zones = [
      { name: "FR", x: .23, y: .22 }, { name: "BE", x: .23, y: .55 },
      { name: "DE_LU", x: .77, y: .22 }, { name: "NL", x: .77, y: .55 },
    ];
    const point = (item) => [item.x * width, item.y * height];
    function edge(a, b, color, dashed) {
      ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.setLineDash(dashed ? [5, 5] : []);
      ctx.beginPath(); ctx.moveTo(...point(a)); ctx.lineTo(...point(b)); ctx.stroke(); ctx.setLineDash([]);
    }
    for (const [a, b] of [[0, 1], [0, 2], [1, 2], [1, 3], [2, 3]]) edge(zones[a], zones[b], "#64798b", false);
    if (mode === "nodes") {
      const constraints = [{ x: .3, y: .85 }, { x: .7, y: .85 }];
      for (const [constraint, zone] of [[0, 0], [0, 1], [0, 2], [1, 1], [1, 2], [1, 3]]) edge(constraints[constraint], zones[zone], "#ffb17d", true);
      constraints.forEach((item, index) => {
        const [x, y] = point(item);
        ctx.fillStyle = "#35261e"; ctx.strokeStyle = "#ffb17d";
        ctx.fillRect(x - 35, y - 17, 70, 34); ctx.strokeRect(x - 35, y - 17, 70, 34);
        ctx.fillStyle = "#ffb17d"; ctx.textAlign = "center"; ctx.fillText("C" + (index + 1), x, y + 5);
      });
    }
    for (const zone of zones) {
      const [x, y] = point(zone);
      ctx.beginPath(); ctx.arc(x, y, 27, 0, Math.PI * 2);
      ctx.fillStyle = "#1b2229"; ctx.fill(); ctx.strokeStyle = mode === "summaries" ? "#ffb17d" : "#8ed7c1"; ctx.stroke();
      ctx.fillStyle = "#f0f3f5"; ctx.textAlign = "center"; ctx.fillText(zone.name, x, y + 5);
      if (mode === "summaries") {
        ctx.fillStyle = "#ffb17d"; ctx.fillText("+6 features", x, y + 47);
      }
    }
  });
  const descriptions = {
    baseline: "Physical interconnectors exchange zone messages. The baseline uses price, load, weather and import inputs.",
    nodes: "Orange dashed links add PTDF-based messages from constraint nodes into zone states. Each constraint carries RAM and capacity-derived features.",
    summaries: "Six summaries of the lagged JAO domain become extra features on each CORE zone. The interconnector graph still exchanges the zone messages.",
  };
  byId("constraint-caption").textContent = descriptions[mode] + " Schematic of four zones and illustrative constraint exposures.";
}
