# Constraint nodes: Core flow-based constraints per hour

| | |
|---|---|
| Dataset id | `constraints_hourly` |
| Version | **v1.0** |
| Bucket | `gs://cs224w-epgnn-datasets/constraints_hourly/v1.0/` |
| Local file(s) | `datasets/constraints_hourly_v1.0.md`, `datasets/constraints_hourly_v1.0.parquet` |
| Source | `epgnn/pipeline/constraints.py` (branch `skl`) from `jao_cnec_hourly.parquet` and `cnec_provenance.parquet` in the Core JAO views |

Version history:

| Version | What |
|---|---|
| v1.0 | first build (27 Nov 2026): 4,233,177 rows, key `ts_utc, constraint_id`, 6,322 constraints, median 109 per hour, 9 Jun 2022 – 29 Oct 2026; synthetic rows (372,684) and duplicates (25,064) dropped |

Read by `epgnn/models/gat_constraints.py` (the H2 constraint arm) and the JAO figures, as `features/v1/constraints_hourly.parquet`. Companion: `constraint_catalog`.

After `scripts/datasets/datasets.py pull`, link the three feature tables to where the code and figure scripts read them:

```bash
mkdir -p features/v1 && for f in zone_features_hourly constraints_hourly constraint_catalog; do ln -sf ../../datasets/${f}_v1.0.parquet features/v1/$f.parquet; done
```

Rebuild instead with `PYTHONPATH=. python -m epgnn.pipeline.build` (needs the Core JAO views for the `jao_*` columns and the constraint tables; `--skip-jao` leaves them empty).

## Columns

- `constraint_id`: `sha1(CneEic|Direction|ContName)[:12]`, stable across days.
- `ram_fmax, ram, fmax, frm, f0core, fltn, amr, iva, min_ram_factor, ram_grid_fmax, amr_fmax`: margins in MW or as ratios to Fmax.
- `ptdf_<zone>` for the 12 Core zones: the hub PTDFs as JAO publishes them (zone-to-slack; DE is `ptdf_DE_LU`). The code converts them when used: `constraints.zone_ptdf(hourly, "rest")` gives PTDF_z minus the mean of the other Core hubs, which doesn't depend on the slack choice.
