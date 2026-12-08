# Experiment reports

The [experiment guide](../../docs/GAT_EXPERIMENTS.md) explains the studies, results and training commands.

## Build the review website

Run these commands from the repository root. The website builder and server use the Python standard library.

```bash
python scripts/reports/results_web.py
python scripts/reports/serve_reports.py
```

Open `http://127.0.0.1:8080`. The pages in `runs/web-results/` include the experiment review, Europe graph, model browser and daily forecasts. Historical pages embed their data and work offline. `latest.html` fetches `latest-data.json` over HTTP and refreshes every minute. See [daily-service setup](../../docs/LIVE_FORECASTS.md) to populate it. Three detailed legacy reports are also rebuilt when their local run outputs exist.

[Cutoff audit](https://cs224w-project.ashebzukhov.com/cutoff-audit.html) compares the published GFS replay with the audited frozen and monthly checkpoints. Use the split and metric selectors to compare scores, then choose a delivery month to inspect its scoring hours and update dates. The builder reads the saved results and forecast-cycle counts from [cutoff_audit.json](../../results/cutoff_audit.json).

[Heat experiments](https://cs224w-project.ashebzukhov.com/heat-experiments.html) covers the observed heatwave price and wind study, temperature ablations, longer GFS outlooks and recency runs. The page includes validation and test cohorts, checkpoint details and a map of the files behind each result.

## Browse models and architectures

[Models & architecture](https://cs224w-project.ashebzukhov.com/models.html) shows 15 completed local family variants plus the separately labelled daily checkpoint. Five GAT variants cover self/physical/full graphs, JAO summaries and constraint nodes; the other variants are GRU–MLP, two XGBoost models, static LEAR and six deterministic baselines. Earlier presentation rows remain under `archived_models` in the downloadable catalogue. The shared header chooser opens a model, remembers the choice and preserves it in navigation links. A layer link looks like `models.html?model=family_20261205_gat_interconnects_curves&layer=attention-1`.

Click an operation to inspect its dimensions, aggregation, normalization, dropout, activation and source. The contributor diagram shows permitted graph connections for a destination zone; it does not display learned attention weights. Source/configuration excerpts and a downloadable catalogue are bundled with the page. The choice is only a browser setting: existing study pages retain their named experiments, and daily inference keeps its deployed checkpoint.

The tracked `results/model_catalogue.json` is sufficient to build the site. Refresh it after changing a model or importing new results:

```bash
python scripts/reports/collect_models.py --local-suite runs/model_families/20261205
python scripts/reports/results_web.py
```

Refreshing the catalogue needs PyYAML; rendering the tracked catalogue needs only the standard library. The optional presentation argument records its SHA-256. Its slide-only scores are transcribed explicitly in the collector, so replacing the presentation does not automatically import new scores. The exporter also records hashes of the result files, configurations and implementation excerpts it used.

Saved JSON metrics, rounded figure exports and presentation-only results have separate evidence labels. Missing validation scores, RMSE or exact sample counts remain unavailable. Two lower constraint/summary rows have ambiguous update labels in the slide and are marked accordingly. The daily weather check uses a separate comparison group (August–September 2026 test subset); it is not ranked against full-period presentation results. Each score display identifies its validation/test split, delivery dates, units, available denominator and seed context.

Local reruns use every available real training row through 2024-03-31, seed 0, static weights and no synthetic augmentation. Neural fits retain the original architectures, use validation early stopping (50-epoch cap, patience 8), and save the instantiated module structure and parameter count. The new LEAR implementation follows the documented family rather than reconstructing its missing scratchpad. Naïve rules exclude hours without their required price history, so their denominators can differ. Source snapshots, configs and logs are stored in `runs/model_families/20261205/`; tracked result JSONs are named `family_20261205_*`.

The resumable queue is `scripts/operations/retrain_families.py --run` in the ROCm Python environment. It isolates GPU and CPU jobs, skips completion markers and rebuilds this site as results complete. Failed CPU jobs can be retried using `--lane cpu`. The [daily replay](https://cs224w-project.ashebzukhov.com/daily-replay.html) is generated independently by `python -m epgnn.daily_replay --wait-for-data` and preserves its per-day forecasts before post-auction updates.

| Source | Purpose |
|---|---|
| `results_web.py` | Assemble pages from the tracked results and templates |
| `experiment_review.html`, `experiment_review.css` | Shared page layout and styling |
| `pages/` | The narrative for each study |
| `experiment_review.js` | Tables and study selectors |
| `metric_context.js` | Split, dates, denominators, units and seed-averaging notes shared by score displays |
| `collect_models.py`, `results/model_catalogue.json` | Export source-backed architecture descriptions and recorded model results |
| `model_selection.js` | Shared model chooser, persistence and navigation |
| `models.js`, `models.css`, `pages/models.html` | Model comparison, operation inspector and contributor diagrams |
| `experiment_graphics.js` | Block trends, seed plots, intervals and diagrams |
| `europe_map.js`, `europe_map.css`, `assets/` | Geographic graph explorer |
| `collect_experiments.py` | Refresh `results/gat_experiments.json` from completed local runs |
| `import_graph_map.py` | Import topology events and map outlines from the earlier exploration |
| `latest.js`, `latest.css`, `pages/latest.html` | Daily forecast explorer and live snapshot polling |
| `serve_reports.py` | Serve the site with browser revalidation |

The earlier detailed reports use `two_month_walk_forward.html`, `synthetic_prices.html` and `augmentation_summary.py`. Their data builders are documented in the experiment guide.

Tracked aggregate snapshots live in `results/`. Generated pages, checkpoints and hourly forecasts live in the ignored `runs/` directory.

Metric notes use the tracked snapshot’s cohort metadata, including per-block price, CORE-price and CORE-border denominators. Refreshing that metadata with `collect_experiments.py` requires the local prediction parquets and model environment; rendering the website still needs only Python’s standard library. The builder also refreshes legacy hourly, four-case and validation pages when their local run outputs exist. Live price and weather-error notes follow the selected zone and delivery date and distinguish preview/prospective scoring from the historical test subset.
