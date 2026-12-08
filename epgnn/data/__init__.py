"""Shared data layer. Every model reads through here; no model file touches a parquet directly.

tables    load the pinned tables (the zone table zone_features_hourly, the interconnector list), cached
splits    the chronological split of configs/splits.json
features  named feature sets and the gate-closure rule: the only place that says what day D may see
samples   (zone, delivery day) samples per split: history windows, day-D inputs, 25 target slots + mask
scaling   asinh / residual-vs-last-week target transform, train-only standardisation
graph     the zone graph over the interconnectors and its shuffled control
tensors   the arrays and day-major tensors of the torch models (gru_mlp, gat)
"""
