"""Everything about the data. Every model reads its data through here; no model file opens a data table itself.

paths     finds the data files of the pinned dataset versions (configs/datasets.json)
tables    loads the data tables: the zone table (zone_features_hourly) and the list of interconnectors
splits    the dates of the train, validation and test splits (configs/splits.json)
features  the named input sets, and the cutoff rule: which columns a forecast for day D may use
samples   one sample per (zone, delivery day): the prices to predict, the day-D inputs and the history
scaling   the target transform (asinh) and the input scaling (z-scores)
graph     the zone graph over the interconnectors, and its shuffled control
tensors   the arrays and tensors of the two neural networks (ZoneGAT and baseline_gru_mlp)
"""
