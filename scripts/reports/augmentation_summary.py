"""Render the four-case augmentation comparison as a standalone HTML report."""

import argparse
import csv
import json
from pathlib import Path

PAGE = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Synthetic price training comparison</title>
<style>
:root{color-scheme:dark;--bg:#111518;--panel:#1a2126;--text:#edf3f4;--muted:#a7b5c0;--line:#35434d;--accent:#6ee1ce}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.55 system-ui,sans-serif}
main{width:min(920px,calc(100% - 36px));margin:auto;padding:42px 0 56px}
h1{font-size:clamp(28px,5vw,48px);letter-spacing:-.045em;line-height:1.1;margin:0}h2{font-size:18px;margin:0}
p{margin:8px 0;color:var(--muted)}section{margin-top:18px;border:1px solid var(--line);background:var(--panel);border-radius:12px;padding:16px;overflow:auto}
.controls{display:flex;gap:14px;flex-wrap:wrap;margin:14px 0}label{display:grid;gap:4px;color:var(--muted);font-size:12px}
select{font:inherit;font-size:14px;color:var(--text);background:#14191d;border:1px solid var(--line);border-radius:7px;padding:7px 9px}
select:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
table{width:100%;border-collapse:collapse;text-align:right;font-variant-numeric:tabular-nums}
th,td{border-top:1px solid var(--line);padding:8px}th:first-child,td:first-child{text-align:left}
th{font-size:13px;color:var(--muted);font-weight:600}td.best{color:var(--accent);font-weight:700}
</style>
<main>
<h1>Does simulation improve the forecast?</h1>
<p id="coverage"></p>
<section aria-labelledby="scores-title">
<h2 id="scores-title">Four training cases</h2>
<div class="controls">
<label>Delivery block<select id="block"><option value="">Full period</option></select></label>
<label>Metric<select id="metric"><option value="mae">Price MAE</option><option value="core_mae">CORE price MAE</option><option value="core_spread_mae">CORE border spread MAE</option></select></label>
</div>
<table>
<thead><tr><th>Training data</th><th>Fixed fit</th><th>Two-month updates</th></tr></thead>
<tbody id="matrix"></tbody>
</table>
<p id="matrix-context" style="font-size:14px"></p>
</section>
<section aria-labelledby="paired-title">
<h2 id="paired-title">Paired differences after the first update</h2>
<p>MAE in EUR/MWh. Negative differences favor the first case. Intervals use seven-day blocks of real delivery days.</p>
<table><thead><tr><th>Comparison</th><th>Δ MAE</th><th>95% interval</th></tr></thead><tbody id="differences"></tbody></table>
<p id="paired-context" style="font-size:14px"></p>
<p>The interaction measures how much the effect of augmentation changes when two-month updates are enabled.</p>
</section>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>__METRIC_CONTEXT__</script>
<script>
"use strict";
const data=JSON.parse(document.getElementById("data").textContent);
const el=id=>document.getElementById(id);
const format=n=>Number.isFinite(n)?n.toFixed(2):"—";
const share=Math.round(data.summary.simulation_window_ratio*100);
const mode=data.summary.augmentation_mode==="add"?"added":"replacement";
const label={real_fixed:"Real fixed",sim_fixed:share+"% simulated fixed",real_rolling:"Real updated",sim_rolling:share+"% simulated updated"};
function row(container, values, best) {
 const tr=document.createElement("tr");
 values.forEach((value,i)=>{
   const td=document.createElement("td");
   td.textContent=typeof value==="number"?format(value):value;
   if(best && i && value===best)td.className="best";
   tr.append(td);
 });
 container.append(tr);
}
function refresh() {
 const metric=el("metric").value, block=el("block").value;
 const scores=block?data.blocks[block]:data.summary.pooled;
 el("matrix-context").textContent="Scoring data: "+(data.cohort?MetricContext.describe({price_only:data.cohort},"price_only",{metric,seeds:data.summary.seeds,block:block||"all"}):"Test price/CORE price/border-spread errors in EUR/MWh on the selected delivery block. Individual seed errors are pooled over observed hours, then averaged over the listed seeds.");
 const best=Math.min(...Object.values(scores).map(s=>s[metric]).filter(Number.isFinite));
 const matrix=el("matrix");
 matrix.replaceChildren();
 row(matrix,["Real only",scores.real_fixed[metric],scores.real_rolling[metric]],best);
 row(matrix,[share+"% Monte Carlo · "+mode,scores.sim_fixed[metric],scores.sim_rolling[metric]],best);
}
for(const block of Object.keys(data.blocks)) {
 const option=document.createElement("option");
 option.value=block;
 option.textContent=block;
 el("block").append(option);
}
const pilot=data.mode==="pilot"?" · One seed and one initial-fit epoch":"";
el("coverage").textContent=data.summary.target_count.toLocaleString()+" scored real zone-hours across "+data.summary.zones.length+" zones"+pilot+".";
for(const [name,value] of Object.entries(data.summary.comparisons_after_first_update)) {
 const [a,b]=name.split("_minus_");
 row(el("differences"),[label[a]+" minus "+label[b],value.delta,value.ci95.map(format).join(" to ")]);
}
if(data.cohort) {
 const blocks=Object.values(data.cohort.blocks).slice(1),sample={...data.cohort,period:[blocks[0].period[0],blocks.at(-1).period[1]],metrics:{...data.cohort.metrics}};
 for(const metric of Object.keys(sample.metrics))sample.metrics[metric]={...sample.metrics[metric],count:blocks.reduce((sum,b)=>sum+b.metrics[metric].count,0)};
 el("paired-context").textContent="Scoring data: "+MetricContext.describe({after_update:sample},"after_update",{seeds:data.summary.seeds})+" These paired comparisons always use all post-update blocks, independent of the selectors above.";
} else el("paired-context").textContent="Scoring data: Test subset after the first two-month block. Overall price Δ MAE, EUR/MWh; mean individual seed errors. This table does not follow the selectors above.";
const interaction=data.summary.interaction_after_first_update;
row(el("differences"),["Augmentation × two-month updates",interaction.delta,interaction.ci95.map(format).join(" to ")]);
el("metric").onchange=el("block").onchange=refresh;
refresh();
</script>
</html>
"""


def build(run, output=None, cohort=None):
    summary = json.loads((run / "summary.json").read_text())
    blocks = {}
    with (run / "per_block.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            scores = {name: float(row[name]) if row[name] else None
                      for name in ("mae", "core_mae", "core_spread_mae")}
            blocks.setdefault(row["block"], {})[row["case"]] = scores
    payload = json.dumps({"summary": summary, "blocks": blocks, "mode": run.name, "cohort": cohort},
                         separators=(",", ":"), allow_nan=False)
    report = output or run / "report.html"
    temporary = report.with_suffix(".partial")
    temporary.write_text(PAGE.replace("__DATA__", payload).replace("__METRIC_CONTEXT__", (Path(__file__).parent / "metric_context.js").read_text()))
    temporary.replace(report)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    build(parser.parse_args().run)
