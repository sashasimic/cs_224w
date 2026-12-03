# Experiment reports

The [experiment guide](../../docs/GAT_EXPERIMENTS.md) explains the studies, results and training commands.

## Build the review website

Run these commands from the repository root. The website builder and server use the Python standard library.

```bash
python scripts/reports/results_web.py
python scripts/reports/serve_reports.py
```

Open `http://127.0.0.1:8080`. The eight HTML pages in `runs/web-results/` embed their data and work offline.

| Source | Purpose |
|---|---|
| `results_web.py` | Assemble pages from the tracked results and templates |
| `experiment_review.html`, `experiment_review.css` | Shared page layout and styling |
| `pages/` | The narrative for each study |
| `experiment_review.js` | Tables and study selectors |
| `experiment_graphics.js` | Block trends, seed plots, intervals and diagrams |
| `europe_map.js`, `europe_map.css`, `assets/` | Geographic graph explorer |
| `collect_experiments.py` | Refresh `results/gat_experiments.json` from completed local runs |
| `import_graph_map.py` | Import topology events and map outlines from the earlier exploration |
| `serve_reports.py` | Serve the site with browser revalidation |

The earlier detailed reports use `two_month_walk_forward.html`, `synthetic_prices.html` and `augmentation_summary.py`. Their data builders are documented in the experiment guide.

Tracked aggregate snapshots live in `results/`. Generated pages, checkpoints and hourly forecasts live in the ignored `runs/` directory.
