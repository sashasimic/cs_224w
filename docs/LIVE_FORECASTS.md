# Daily forecasts

The **[Latest forecasts](https://cs224w-project.ashebzukhov.com/latest.html)** tab reads a small live JSON snapshot from the same server as the experiment review. It shows hourly GAT predictions, the same UTC hour last week, input coverage and the published ENTSO-E day-ahead auction price when available. Date and bidding-zone selectors, a keyboard-accessible chart and an hourly table also work on mobile.

## Deployed recipe

- Four-epoch recent-adaptation GAT, seed 0, last updated on June–July 2026 prices. The model has 45 zone nodes and 174 directed interconnector links; 43 markets have trained price targets. BA and GB supply context only.
- Checkpoint: `runs/gat_update_ablation/real_4_epochs/seed_0/recent/2026-08/model.pt`.
- Architecture: `configs/experiments/c3s_gat_interconnects_curves.yaml`. Live inference reuses the checkpoint's training scalers and positional encodings. The graph and ordered EIC roster are pinned in `configs/live_forecast_graph.json` and `configs/live_forecast_zones.json`. The latter retains old city coordinates only for the comparison control. Live weather uses `configs/live_weather_geography.json`.
- Daily updates refresh inputs and **run inference with fixed weights**. They do not retrain or advance the experimental two-month adaptation schedule. The UI states the model's training end date.

The initial 4 December capture was after the 10:00 UTC cutoff, so the 5 December curve is explicitly a **late preview**. Preview errors are exploratory and excluded from prospective scoring. The first scheduled morning capture is on 5 December for delivery on 6 December.

## Inputs and their limits

[ENTSO-E](https://transparency.entsoe.eu/) XML requests use A44 primary day-ahead auction prices, A65/A01 day-ahead load forecasts and A11 directed physical flows. The service requests 18 days of history and the delivery day's load forecast. Prices on the delivery day never enter model features, even in a late preview. Physical flows must cover a completed hour before the cutoff. Sub-hourly series require a complete hour and are averaged; finer-resolution gaps remain missing rather than being filled from an overlapping coarse series. A03 step curves, EUR/MWh units and requested domains are checked.

[Open-Meteo](https://open-meteo.com/en/docs) supplies temperature, 100 m wind speed and shortwave radiation at **six samples inside each bidding-zone polygon**, 270 locations in total. A deterministic clustering of 0.1-degree land cells balances population and land coverage. Each location has separate normalized population and land-area weights:

- **Temperature:** population-weighted mean, using the [GHSL 2020 population grid](https://registry.opendata.aws/ghs-pop/). Native population counts in the European subset are summed into 0.1-degree cells before assigning them to sample medoids.
- **Wind and solar:** local wind-speed/power and radiation/temperature proxies are calculated at each sample, then averaged with land-area weights. Converting each local wind speed before averaging retains some spatial variability. These are **land-area proxies, not installed-fleet weights**.
- **Calibration:** per-zone ridge mappings use the first fortnight of January, April, July and October 2025 (1,344 hours per zone). No price labels enter the adapter. Temperature anomalies reuse the original product's reference, recovered from historical temperature minus anomaly; leap day interpolates the adjacent dates. Wind/solar factors are clipped to [0, 1], with solar zero at night.

Boundaries are pinned from [entsoe-py](https://github.com/EnergieID/entsoe-py/tree/master/entsoe/geo/geojson). BA, GB, IE_SEM, ME and MK use pinned [Natural Earth](https://www.naturalearthdata.com/) country polygons; Ireland and Northern Ireland are combined for IE_SEM, and Northern Ireland is excluded from GB. Norwegian, Swedish and Italian regional zones have independent samples. The source training weather shares one southern-Norway weather series across NO_1, NO_2 and NO_5, so those calibration targets still have that limitation.

All six samples are required for an hourly aggregate. Missing locations are not silently dropped or reweighted. The sampling manifest pins boundaries, source hashes, population epoch, points and weights. Calibration caches and adapters are keyed by its fingerprint; changing geography cannot silently reuse a different adapter. Geometry/raster packages are needed only to rebuild the manifest, not for daily inference.

**This is an approximate operational replacement for PECD, not a reconstruction of its exact weighting or renewable fleets.** PECD's historical ERA5-derived product is published in monthly updates, while even preliminary ERA5T is delayed about five days. Weather valid yesterday was not necessarily published yesterday. The historical richer-input experiment therefore remains conditional on retrospective data availability. The current architecture uses weather at past valid hours with the original 24/48-hour rules; it does not add a future-weather channel.

The Latest forecasts tab shows the selected zone's outline, all six sample locations and their weights. It also displays an exploratory August–September 2026 check using the same GAT weights and target hours for original training weather, the earlier city adapter, a city control with matched seasonal calibration, and zone-weighted weather. The matched city/zone comparison isolates geography while keeping the calibration recipe fixed. Archived weather does not prove historical issue-time availability, and these previously inspected dates are not a fresh prospective test.

Missing numerical inputs use the saved training mean, as in the experiments. A market requires at least 90% non-missing recent-week and weekly-reference auction prices to show a GAT curve; the run requires at least 25 usable markets. Complete net imports require every configured directed border. Coverage is visible rather than treating unavailable flows as zero. This is a research forecast and its outcomes accumulate separately from the historical experiment results.

## Daily lifecycle

All timers are explicitly in **UTC**, independent of daylight saving. Delivery dates use **Europe/Brussels**, including 23- and 25-hour days. The model's original cutoff is D−1 10:00 UTC (11:00 CET / 12:00 CEST).

| UTC | Operation |
|---|---|
| 09:00, 09:25, 09:45 | Capture fresh inputs and refresh the morning candidate |
| 10:05 | Freeze the most recent completed candidate generated and received by 10:00 |
| 13:30, 18:30 | Attach published auction outcomes for the last seven recorded days |

The initial ENTSO-E capture took about ten minutes on this host, while one-day model inference takes under a second on CPU. Zone weather adds 90 small, paced request batches for an 18–20-day live window. Morning retries retain an earlier candidate if the last capture completes after cutoff. Morning capture times allow for the network work. ROCm can be selected with `--device cuda`, but it does not shorten the feed requests. If an in-flight capture finishes after cutoff, it freezes the earlier candidate and discards its own late prediction. A restart also seals outstanding pre-cutoff candidates. Each forecast is immutable once frozen; outcome refreshes never rewrite it. Late startup without a candidate produces a clearly labelled preview.

A file lock prevents overlapping fetch/inference jobs. Retries are bounded, errors retain the previous successful forecast, and writes use atomic replacement. Per-operation failure status is retained in the public snapshot. A forecast more than 32 hours old is labelled stale. The page polls the snapshot every minute. Systemd timers are persistent; this host already has user lingering enabled, so they continue after SSH logout. The host must remain powered on and connected.

## Setup and commands

Run from this worktree, `/srv/cs224w/Project/arsen/skl_two_month_walk_forward`, with `/srv/cs224w/Project/.venv/bin/python`. The existing model dependencies suffice for daily operation; feed clients use Python's standard library. Rebuilding the geography additionally needs the optional `geography` dependencies (`shapely` and `rasterio`).

ENTSO-E credentials are read from `ENTSOE_API_TOKEN`, `ENTSOE_API_KEY`, or a token file selected by `ENTSOE_TOKEN_FILE` (default `~/.config/epgnn-forecast/entsoe.token`). Keep the credential file private. Open-Meteo's public research endpoint needs no key. Neither credentials nor complete credential-bearing request URLs enter public snapshots or logs.

```bash
# Optional: rebuild the pinned sampling map (downloads only public geometry/population data).
# Install the geography extra first if needed: pip install -e ".[geography]"
/srv/cs224w/Project/.venv/bin/python scripts/operations/build_weather_geography.py \
  --country-url https://raw.githubusercontent.com/nvkelso/natural-earth-vector/ca96624a56bd078437bca8184e78163e5039ad19/geojson/ne_50m_admin_0_countries.geojson

# Once per sampling manifest: calibrate using the historical feature parquet.
/srv/cs224w/Project/.venv/bin/python -m epgnn.live_forecast prepare

# Build/serve the website; rebuilds leave the live snapshot in place.
python3 scripts/reports/results_web.py
# The existing epgnn-results-web.service already serves runs/web-results on port 8080.

# Install and enable the daily user units; this writes ~/.config/systemd/user/.
python3 scripts/operations/install_live_forecast.py \
  --python /srv/cs224w/Project/.venv/bin/python --install

# Read-only service checks.
systemctl --user list-timers 'epgnn-live-*'
journalctl --user -u epgnn-live-forecast.service -u epgnn-live-outcomes.service -n 30

# Manual updates. Tick is idempotent after a frozen forecast exists.
/srv/cs224w/Project/.venv/bin/python -m epgnn.live_forecast tick
/srv/cs224w/Project/.venv/bin/python -m epgnn.live_forecast outcomes
/srv/cs224w/Project/.venv/bin/python -m epgnn.live_forecast publish

# Retrospective check; downloads and calculations are cached.
/srv/cs224w/Project/.venv/bin/python -m epgnn.live_forecast validate-weather

# Replace only weather in a still-future late preview, retaining the earlier city curve.
# This refuses to replace frozen forecasts or previews past their delivery day.
/srv/cs224w/Project/.venv/bin/python -m epgnn.live_forecast preview-weather

# Tests do not need network access or credentials.
/srv/cs224w/Project/.venv/bin/python -m unittest discover -s tests -q
```

The installer without `--install` prints rendered units without changing services. `--refresh-preview` can rebuild a late preview; it cannot change a frozen forecast. The CLI also accepts explicit state, output, checkpoint, model config and calibration-source paths; a replacement checkpoint must have the same zone order and compatible architecture. Update its displayed model metadata when changing the deployed recipe.

## Files and maintenance

| Location | Purpose |
|---|---|
| `epgnn/live_forecast/feeds.py` | Provider requests, private receipts and XML/hour validation |
| `geography.py`, `configs/live_weather_geography.json` | Reproducible zone polygons, samples and weights |
| `weather.py`, `features.py` | Strict spatial aggregation, calibration and the existing GAT input contract |
| `validation.py`, `results/live_weather_comparison.json` | Paired held-out weather and price comparison |
| `service.py`, `__main__.py` | Capture, freezing, outcomes, locking and CLI |
| `deploy/systemd/epgnn-live-*` | Portable user-unit templates |
| `scripts/operations/install_live_forecast.py` | Render and install units for this checkout |
| `scripts/reports/latest.*`, `pages/latest.html` | Forecast tab, chart and controls |
| `runs/live_forecast/` | Private raw captures, feature snapshots, calibration and per-day ledger |
| `runs/web-results/latest-data.json` | Whitelisted public projection, last 32 delivery days |

Runtime data and checkpoints are gitignored. Keep the private ledger and frozen inputs when moving the service; do not rebuild historical forecasts from newer provider data. Capture hashes and the checkpoint hash support replay. The original checkout's older `epgnn-forecast` / `epgnn-outcomes` units are separate from these new `epgnn-live-*` units; this installer leaves those units untouched.

Validation of the original deployment: live feeds and all 43 market predictions succeeded; the installed outcomes service attached auction results; replaying 1,080 historical zone-hours differed from saved experiment predictions by at most 0.00008 EUR/MWh. That replay checks the inference port, not the new weather adapter's forecast accuracy.


## First zone-weather check (4 December 2026)

All variants use the four-epoch, seed-0 checkpoint and the same 62,760 valid price targets in August–September 2026. The original-weather reference is retrospective and is not an operationally available weather feed. The city-matched and zone recipes use the same seasonal calibration windows and transformations.

| Inputs | Price MAE (EUR/MWh) | Temperature RMSE (°C) | Wind CF MAE | Solar CF MAE |
|---|---:|---:|---:|---:|
| Original training weather reference | 22.9167 | — | — | — |
| Earlier city adapter | 23.0726 | 1.2393 | 0.0997 | 0.0392 |
| City, matched calibration | 23.0744 | 1.2911 | 0.1047 | 0.0393 |
| Bidding-zone samples | 23.0101 | 0.7273 | 0.0766 | 0.0330 |

Zone sampling lowers price MAE by 0.0643 EUR/MWh against the matched city control; 34 of the 43 scored markets improve. It also better approximates the original weather features. The price gain is small and remains exploratory: these dates were previously inspected and the comparison does not establish prospective performance. Temperature/weather metrics include all 45 context/target zones, while price metrics include only valid labels.

Replaying the full 65,880 context/target zone-hours with the original weather reproduced saved predictions within 0.000153 EUR/MWh. The 75-test suite covers spatial weights, missing samples, geography fingerprint checks, nonlinear local power conversion, leap-day climatology, cutoff isolation and immutable forecasts. Runtime receipts and cached source weather remain under `runs/live_forecast/`; aggregate comparisons are tracked in `results/live_weather_comparison.json`.
# Historical extension, daily gap repair and replay

The December extension is independent of the pinned experiment files. `scripts/operations/extend_dataset.py` captures ENTSO-E auction prices, load forecasts and physical flows from the start of October through the requested delivery day, extends zone weather using the existing 2025-fitted Open-Meteo adapter, and acquires CORE presolved JAO domains sequentially. Original ERA5/PECD weather and forecast-derived extension proxies retain explicit source labels. The CORE API's absent `F0core` field remains missing; `Fcore` is not substituted. Provider gaps and incomplete hours remain visible in coverage reports.

```bash
/srv/cs224w/Project/arsen/cs_224w/.venv/bin/python scripts/operations/extend_dataset.py --through 2026-12-05
```

Outputs live in `runs/data_extension/20261205/`. `complete.json` marks a successfully built feature snapshot under `features/`; raw ENTSO-E extracts, sanitized receipts, coverage CSVs and JAO acquisition records are separate. The original dataset manifest and existing training inputs are not replaced. Daily ENTSO-E synchronization maintains the raw capture store; refreshing the feature snapshot still requires the full extension command.

`epgnn-entsoe-sync.timer` checks the ENTSO-E capture store daily at 05:30 Europe/Zurich, with up to five minutes of jitter and persistent catch-up. Complete series windows are reused; incomplete/no-data windows are retried at most once per UTC day, and recovered hours merge into their caches. Expected physical-flow coverage excludes future hours. The check starts with the October extension; it does not redownload the full 2016 training archive.

```bash
python scripts/operations/install_entsoe_sync.py --python /srv/cs224w/Project/arsen/cs_224w/.venv/bin/python --install
systemctl --user status epgnn-entsoe-sync.timer
systemctl --user start epgnn-entsoe-sync.service
journalctl --user -u epgnn-entsoe-sync.service
```

The token is read from the existing private credential file. Check `entsoe-sync.json` and `entsoe-coverage.csv` for the last check, covered hours and remaining gaps. User lingering is enabled on the current host, so the timer does not require an interactive login.

`epgnn.daily_replay` waits for the independent snapshot, then simulates October–November 2026 using the existing seed-0 checkpoint trained through July. Both arms receive one shared past-only warm-up on the 60 days before the replay. The daily arm subsequently updates for one epoch on its latest 60 available days after each auction; the frozen arm keeps its starting weights. Scalers stay fixed. Saved forecasts precede admission of their own labels. Auction availability uses a conservative assumed D-1 13:00 UTC timestamp; historical revision vintages are unverified.

The replay compares published auction prices against frozen GAT, daily GAT, weekly persistence and the existing ridge price benchmark using ENTSO-E load forecasts. This fitted benchmark is not an official ENTSO-E price forecast. All four arms use identical scoring hours. The October–November extension cohort is separate from the original validation/test splits. Progress and an interactive hourly explorer are published at `daily-replay.html`.

