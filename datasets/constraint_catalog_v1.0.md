# Constraint catalog: one row per Core constraint

| | |
|---|---|
| Dataset id | `constraint_catalog` |
| Version | **v1.0** |
| Bucket | `gs://cs224w-epgnn-datasets/constraint_catalog/v1.0/` |
| Local file(s) | `datasets/constraint_catalog_v1.0.md`, `datasets/constraint_catalog_v1.0.parquet` |
| Source | `epgnn/pipeline/constraints.py` (branch `skl`), same build as `constraints_hourly` v1.0 |

Version history:

| Version | What |
|---|---|
| v1.0 | first build (27 Nov 2026): 6,322 constraints |

After `scripts/datasets/datasets.py pull`, link the three feature tables to where the code and figure scripts read them:

```bash
mkdir -p features/v1 && for f in zone_features_hourly constraints_hourly constraint_catalog; do ln -sf ../../datasets/${f}_v1.0.parquet features/v1/$f.parquet; done
```

Rebuild instead with `PYTHONPATH=. python -m epgnn.pipeline.build` (needs the Core JAO views for the `jao_*` columns and the constraint tables; `--skip-jao` leaves them empty).

## Columns

`constraint_id, cne_eic, cne_name, direction, contingency, tso, element_type, first_ts, last_ts, n_hours, n_days, mean_ram_fmax, mean_fmax, main_zone, max_abs_ptdf, ptdf_reference`.
