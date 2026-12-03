# Zone features: engineered hourly inputs per bidding zone

| | |
|---|---|
| Dataset id | `zone_features_hourly` |
| Version | **v1.0** |
| Bucket | `gs://cs224w-epgnn-datasets/zone_features_hourly/v1.0/` |
| Local file(s) | `datasets/zone_features_hourly_v1.0.md`, `datasets/zone_features_hourly_v1.0.parquet` |
| Source | `python -m epgnn.pipeline.build` (branch `skl`) from zone_nodes_hourly v1.0, zone_edges_hourly v1.0 and the Core JAO views (`jao_core_hourly_views`) |

Version history:

| Version | What |
|---|---|
| v1.0 | first build (27 Nov 2026): 4,240,035 rows, key `ts_utc, zone`, 45 zones, 67 columns |

Read by `epgnn/pipeline/tensors.py` (all `gat_scope` runs), `epgnn/models/asof.py` (the `*_asof` baselines) and the figure scripts, as `features/v1/zone_features_hourly.parquet`.

After `scripts/datasets/datasets.py pull`, link the three feature tables to where the code and figure scripts read them:

```bash
mkdir -p features/v1 && for f in zone_features_hourly constraints_hourly constraint_catalog; do ln -sf ../../datasets/${f}_v1.0.parquet features/v1/$f.parquet; done
```

Rebuild instead with `PYTHONPATH=. python -m epgnn.pipeline.build` (needs the Core JAO views for the `jao_*` columns and the constraint tables; `--skip-jao` leaves them empty).

## Columns

- **From zone_nodes_hourly:** `ts_utc, zone, price, has_price, load_fc`, same-hour weather, `net_import`, `n_presolved, min_ram_ratio`, lags, `in_core, split`.
- **Calendar:** `delivery_date, hour_local, dow, month`, their sin/cos, `is_weekend`.
- **Price history (known at the D-1 10:00 UTC cutoff):** `price_filled`, `price_wk_change`, `price_d1_{mean,min,max,std}`, `europe_price_lag24`, `price_lag24_vs_europe`, `nb_price_lag24` (interconnected neighbours' mean).
- **Load:** `load_fc_lag168, load_fc_wk_change, load_fc_ramp, load_fc_day_rel`.
- **Weather:** `*_lag48`, and `*_asof` (lag 24 when observed by the cutoff, else lag 48; the cutoff-safe set the models use). `heat_stress, low_wind`.
- **JAO domain per Core zone (zone-to-rest PTDF >= 0.05):** `jao_n_exposed, jao_min_ram_exposed, jao_tightness, jao_amr_share_exposed, jao_min_ram_grid_exposed, jao_tightness_grid` (same day: outcomes, not inputs) and their `_lag24` versions (D-1 domain, used by the H2 zone-level arm). NaN outside Core and before 9 Jun 2022.

Each column's timing class (gate, past, outcome, unverified, static) is in `features/v1/feature_dictionary.csv` on branch `skl`.
