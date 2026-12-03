"use strict";
const timeline = JSON.parse(document.getElementById("experiment-data").textContent);
const { anchors, slides, viewbox, through } = timeline;
const byId = (id) => document.getElementById(id);
const svg = byId("europe-map");
const namespace = "http://www.w3.org/2000/svg";
const colors = { existing: "#4e7082", added: "#007f61", removed: "#c14c27" };
const [x0, y0, width, height] = viewbox;
let index = 0;
let timer = null;
let view = [...viewbox];
let drag = null;

function element(tag, attributes, text) {
  const result = document.createElementNS(namespace, tag);
  for (const [key, value] of Object.entries(attributes)) result.setAttribute(key, value);
  if (text !== undefined) result.textContent = text;
  return result;
}

function setView(x, y, scale) {
  const factor = Math.max(1, Math.min(5, scale));
  const w = width / factor, h = height / factor;
  view = [Math.max(x0, Math.min(x0 + width - w, x)), Math.max(y0, Math.min(y0 + height - h, y)), w, h];
  svg.setAttribute("viewBox", view.join(" "));
  svg.classList.toggle("pannable", factor > 1);
  byId("map-zoom-in").disabled = factor === 5;
  byId("map-zoom-out").disabled = factor === 1;
  byId("map-reset").disabled = factor === 1;
}

function zoom(multiplier) {
  const scale = Math.max(1, Math.min(5, width / view[2] * multiplier));
  setView(view[0] + (view[2] - width / scale) / 2, view[1] + (view[3] - height / scale) / 2, scale);
}

function inspect(text) {
  byId("map-selection").textContent = text;
}

function drawLink(pair, kind) {
  const [source, target] = pair;
  const [x, y] = anchors[source], [u, v] = anchors[target];
  const length = Math.hypot(u - x, v - y);
  const dx = (u - x) / length, dy = (v - y) / length;
  const gap = Math.min(length / 4, 3.8), curve = Math.min(7, length * .15);
  const shape = `M ${x + dx * gap} ${y + dy * gap} Q ${(x + u) / 2 - dy * curve} ${(y + v) / 2 + dx * curve} ${u - dx * gap} ${v - dy * gap}`;
  const group = element("g", { "data-link": source + "/" + target, "data-kind": kind });
  const label = source + " → " + target + " · " + kind;
  group.append(element("title", {}, label));
  group.append(element("path", {
    d: shape, fill: "none", stroke: colors[kind], "stroke-width": kind === "existing" ? .85 : 1.35,
    "stroke-opacity": kind === "existing" ? .65 : 1, "marker-end": `url(#map-arrow-${kind})`,
    "stroke-dasharray": kind === "removed" ? "2.4 1.8" : "none",
  }));
  group.append(element("path", { d: shape, fill: "none", stroke: "transparent", "stroke-width": 5, cursor: "pointer" }));
  group.onclick = () => inspect(label);
  byId("map-links").append(group);
}

function drawNode(zone, kind) {
  const [x, y] = anchors[zone];
  const group = element("g", { "data-zone": zone, "data-kind": kind, cursor: "pointer" });
  const label = zone.replaceAll("_", "–") + (zone === "BA" ? " · zone without a price target" : "") + " · " + kind;
  group.append(element("title", {}, label));
  group.append(element("circle", { cx: x, cy: y, r: 5.8, fill: "transparent" }));
  if (kind === "removed") {
    group.append(element("path", {
      d: `M ${x - 2.5} ${y - 2.5} l 5 5 m -5 0 l 5 -5`,
      stroke: colors.removed, "stroke-width": 1.4, fill: "none",
    }));
  } else {
    group.append(element("circle", {
      cx: x, cy: y, r: kind === "added" ? 3 : 2.55,
      fill: zone === "BA" ? "#8297a1" : "#1f4c63",
      stroke: kind === "added" ? colors.added : "#fff", "stroke-width": kind === "added" ? 1.3 : .85,
    }));
  }
  group.append(element("text", {
    x: x + 3.4, y: y - 3, fill: kind === "removed" ? colors.removed : "#193445", stroke: "#f6fbfe",
    "stroke-width": 1.65, "paint-order": "stroke", "stroke-linejoin": "round",
    "font-size": 6.25, "font-family": "sans-serif", "font-weight": 700,
  }, zone.replaceAll("_", "–")));
  group.onclick = () => inspect(label);
  byId("map-nodes").append(group);
}

function changeList(title, values) {
  const detail = document.createElement("details");
  const summary = document.createElement("summary");
  summary.textContent = title + " · " + values.length;
  detail.append(summary);
  if (values.length) {
    const list = document.createElement("ul");
    for (const value of values) {
      const item = document.createElement("li");
      item.textContent = Array.isArray(value) ? value.join(" → ") : value;
      list.append(item);
    }
    detail.append(list);
  }
  return detail;
}

function show(next) {
  index = Math.max(0, Math.min(slides.length - 1, next));
  const slide = slides[index];
  const added = new Set(slide.added.map((pair) => pair.join("/")));
  byId("map-links").replaceChildren();
  byId("map-nodes").replaceChildren();
  for (const pair of slide.links) if (!added.has(pair.join("/"))) drawLink(pair, "existing");
  for (const pair of slide.removed) drawLink(pair, "removed");
  for (const pair of slide.added) drawLink(pair, "added");
  for (const zone of slide.exited) drawNode(zone, "removed");
  for (const zone of slide.nodes) drawNode(zone, slide.entered.includes(zone) ? "added" : "existing");
  byId("map-heading").textContent = slide.title;
  byId("map-date").textContent = slide.local;
  byId("map-until").textContent = index + 1 < slides.length
    ? "State holds until " + slides[index + 1].local
    : "State holds through " + through;
  byId("map-zone-count").textContent = slide.nodes.length;
  byId("map-edge-count").textContent = slide.links.length;
  byId("europe-map-title").textContent = slide.title + " · " + slide.time;
  byId("map-slider").value = index;
  byId("map-slider").setAttribute("aria-valuetext", slide.local + ", " + slide.title);
  byId("map-event").value = index;
  byId("map-counter").textContent = index + 1 + " / " + slides.length;
  byId("map-previous").disabled = index === 0;
  byId("map-next").disabled = index === slides.length - 1;
  byId("map-changes").replaceChildren(
    changeList("Zones added", slide.entered), changeList("Zones removed", slide.exited),
    changeList("Directed links added", slide.added), changeList("Directed links removed", slide.removed),
  );
  inspect("Select a zone or link to inspect it.");
}

function pause() {
  clearInterval(timer);
  timer = null;
  byId("map-play").textContent = "Play";
  byId("map-play").setAttribute("aria-pressed", "false");
}

function step(next) {
  pause();
  show(next);
}

for (const [kind, color] of Object.entries(colors)) {
  const marker = element("marker", {
    id: "map-arrow-" + kind, viewBox: "0 0 6 6", refX: 5.6, refY: 3,
    markerWidth: 4.2, markerHeight: 4.2, markerUnits: "userSpaceOnUse", orient: "auto",
  });
  marker.append(element("path", { d: "M 0 0 L 6 3 L 0 6 Z", fill: color }));
  byId("map-arrows").append(marker);
}
slides.forEach((slide, position) => {
  const option = document.createElement("option");
  option.value = position;
  option.textContent = slide.local.slice(0, 10) + " · " + (slide.title === "Coverage change"
    ? slide.nodes.length + " zones, " + slide.links.length + " links" : slide.title);
  byId("map-event").append(option);
});
byId("map-slider").max = slides.length - 1;
byId("map-previous").onclick = () => step(index - 1);
byId("map-next").onclick = () => step(index + 1);
byId("map-slider").oninput = () => step(Number(byId("map-slider").value));
byId("map-event").onchange = () => step(Number(byId("map-event").value));
byId("map-play").onclick = () => {
  if (timer !== null) { pause(); return; }
  if (index === slides.length - 1) show(0);
  byId("map-play").textContent = "Pause";
  byId("map-play").setAttribute("aria-pressed", "true");
  timer = setInterval(() => {
    if (index === slides.length - 1) pause();
    else show(index + 1);
  }, 1250);
};
byId("map-zoom-in").onclick = () => zoom(1.5);
byId("map-zoom-out").onclick = () => zoom(1 / 1.5);
byId("map-reset").onclick = () => setView(x0, y0, 1);
byId("map-focus").onclick = () => {
  const points = ["FR", "BE", "NL", "DE_LU", "AT", "CZ", "HU", "PL"].map((zone) => anchors[zone]);
  const xs = points.map(([x]) => x), ys = points.map(([, y]) => y);
  const left = Math.min(...xs), right = Math.max(...xs), top = Math.min(...ys), bottom = Math.max(...ys);
  const scale = Math.min(3, width / (right - left + 35), height / (bottom - top + 35));
  setView((left + right - width / scale) / 2, (top + bottom - height / scale) / 2, scale);
};
svg.addEventListener("pointerdown", (event) => {
  if (view[2] === width || event.button !== 0) return;
  const bounds = svg.getBoundingClientRect();
  drag = { x: event.clientX, y: event.clientY, view: [...view], pixels: Math.min(bounds.width / view[2], bounds.height / view[3]) };
  svg.setPointerCapture(event.pointerId);
  svg.classList.add("dragging");
});
svg.addEventListener("pointermove", (event) => {
  if (!drag) return;
  const [x, y, w] = drag.view;
  setView(x - (event.clientX - drag.x) / drag.pixels, y - (event.clientY - drag.y) / drag.pixels, width / w);
});
for (const name of ["pointerup", "pointercancel", "lostpointercapture"]) {
  svg.addEventListener(name, () => { drag = null; svg.classList.remove("dragging"); });
}
document.addEventListener("keydown", (event) => {
  if (event.target.closest("input, select, button, a")) return;
  if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
    event.preventDefault();
    step(index + (event.key === "ArrowRight" ? 1 : -1));
  }
});
window.addEventListener("pagehide", pause);
document.addEventListener("visibilitychange", () => { if (document.hidden) pause(); });
byId("map-coverage").textContent = "Audited coverage from " + slides[0].time + " through " + through + ". " + slides.length + " graph states.";
setView(x0, y0, 1);
show(0);
