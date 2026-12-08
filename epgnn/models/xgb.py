"""baseline_xgb_zone and baseline_xgb_neighbours: gradient-boosted trees (XGBoost), one model per zone.

What the model is
-----------------
A tree model that predicts the price of one zone in one hour from what is known at the cutoff (10:00 UTC on the
day before). There is no graph and no sequence model: every (zone, day, hour) is a separate row of a table.

The inputs of a row
-------------------
For the hour of day D, the columns of the feature set (default "own"): the price one day and one week earlier, the
load forecast, yesterday's weather, the net import two days earlier, and the calendar (hour, weekday, month).
With neighbours: true, each numeric column is also averaged over the zone's linked neighbours (nb_<column>).
That is a hand-made version of one round of message passing with mean aggregation, to compare with the GNN.

Target and training
-------------------
The trees learn asinh(price / 50), which squeezes price spikes and works for negative prices
(epgnn/data/scaling.py). Each zone gets its own model, trained on the fit splits. The validation split is used
for early stopping only; the test split is never used in training. A zone with no validation prices (GB, whose
prices end in 2020) uses all its trees.

Config keys
-----------
  feature_set   name of a feature set in epgnn.data.features.FEATURE_SETS (default "own")
  neighbours    true: add the neighbours' averages (nb_<column>)
  params        XGBoost settings, on top of DEFAULT_PARAMS
  early_stopping_rounds   stop when the validation error has not improved for this many trees (50)
  zones         optional: only these zones (for quick tests)
"""
import numpy as np
import pandas as pd
import xgboost as xgb

from epgnn.data import features, samples, scaling, tables

# The L1 objective (reg:absoluteerror) matches the error we report (MAE); "hist" is XGBoost's fast tree builder.
DEFAULT_PARAMS = {"max_depth": 6, "n_estimators": 600, "learning_rate": 0.05, "subsample": 0.8,
                  "colsample_bytree": 0.8, "tree_method": "hist", "objective": "reg:absoluteerror"}


def _columns(cfg: dict) -> tuple[list[str], list[str]]:
    """The input columns: (the zone's own columns, the columns to also average over its neighbours)."""
    own_columns = features.day_d_columns(cfg.get("feature_set", "own"))   # raises if a column is not allowed

    # the neighbours' calendar is the same as the zone's own, so only the numeric columns are averaged
    neighbour_columns = []
    if cfg.get("neighbours"):
        neighbour_columns = [column for column in own_columns if column not in features.CALENDAR]

    return own_columns, neighbour_columns


def _inputs(split_samples: samples.Samples, own_columns: list[str], neighbour_columns: list[str]) -> np.ndarray:
    """The inputs of every sample and hour: (samples, 25 hours, number of input columns).
    First the zone's own columns, then the neighbours' averages. Hours that do not exist are NaN."""
    own = samples.day_inputs(split_samples, own_columns)
    if not neighbour_columns:
        return own

    # the neighbours' averages, computed once for the whole table: one row per (zone, hour)
    averages = features.neighbour_means(tables.nodes(), tables.edge_pairs(), neighbour_columns)
    averages = averages.set_index(["zone", "ts_utc"])

    # look them up for every (sample, hour) cell by zone and UTC time (-1 marks an hour that does not exist)
    cell_zone = np.repeat(split_samples.zone, samples.NUM_HOURS)
    cell_time = pd.to_datetime(split_samples.hours.ravel(), utc=True)
    cell_exists = split_samples.hours.ravel() >= 0
    keys = pd.MultiIndex.from_arrays([cell_zone[cell_exists], cell_time[cell_exists]])

    neighbours = np.full((len(split_samples) * samples.NUM_HOURS, len(neighbour_columns)), np.nan, dtype="float32")
    neighbours[cell_exists] = averages.reindex(keys).to_numpy(dtype="float32")   # NaN where a zone has no data
    neighbours = neighbours.reshape(len(split_samples), samples.NUM_HOURS, len(neighbour_columns))

    return np.concatenate([own, neighbours], axis=2)


def _rows(split_samples: samples.Samples, inputs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Turn (samples, hours) into table rows, keeping only the hours with a price.
    Returns (inputs per row, target asinh(price / 50) per row, zone of each row)."""
    target = scaling.to_asinh(split_samples.y)
    has_price = split_samples.mask & np.isfinite(target)
    zone = np.repeat(split_samples.zone, samples.NUM_HOURS).reshape(len(split_samples), samples.NUM_HOURS)
    return inputs[has_price], target[has_price], zone[has_price]


# ---- Step 2 of the pipeline (epgnn.prepare): the input table of every sample ----
PREPARE_FAMILY = "xgb"
PREPARE_KEYS = ("feature_set", "neighbours")


def prepare(cfg: dict, split_samples: samples.Samples) -> dict[str, np.ndarray]:
    """The inputs of one split: {"x": (samples, 25 hours, number of input columns)}."""
    return {"x": _inputs(split_samples, *_columns(cfg))}


# ---- Step 3 of the pipeline (epgnn.run): train and forecast ----
def run(cfg: dict, data: dict) -> tuple[dict[str, np.ndarray], dict]:
    """Train one model per zone on the fit splits and forecast every eval split.
    Returns ({split: forecast prices (samples, 25)}, {"trees_used": trees per zone})."""
    fit_splits, eval_splits = cfg["fit_splits"], cfg["eval_splits"]
    params = {**DEFAULT_PARAMS, **cfg.get("params", {})}
    split_arrays = data["splits"]
    eval_samples = {split: samples.from_arrays(split_arrays[split]) for split in eval_splits}

    # the training rows: all fit splits together (e.g. pretrain and train)
    train_parts = [_rows(samples.from_arrays(split_arrays[split]), split_arrays[split]["x"]) for split in fit_splits]
    train_x, train_y, train_zone = (np.concatenate(part) for part in zip(*train_parts))

    # the validation rows, for early stopping (choosing the number of trees; the test split is never used)
    val_x = val_y = val_zone = None
    if "val" in eval_samples:
        val_x, val_y, val_zone = _rows(eval_samples["val"], split_arrays["val"]["x"])

    # train one model per zone
    models: dict[str, xgb.XGBRegressor] = {}
    for zone in sorted(np.unique(train_zone)):
        has_val = val_zone is not None and bool((val_zone == zone).any())    # GB has no prices after 2020

        # early stopping needs validation data, so it is only switched on when the zone has some
        stopping = cfg.get("early_stopping_rounds", 50) if has_val else None
        model = xgb.XGBRegressor(**params, early_stopping_rounds=stopping)

        fit_args: dict = {"verbose": False}
        if has_val:
            fit_args["eval_set"] = [(val_x[val_zone == zone], val_y[val_zone == zone])]

        in_zone = train_zone == zone
        model.fit(train_x[in_zone], train_y[in_zone], **fit_args)
        models[zone] = model

    # how many trees each model kept (the best round under early stopping, else all of them)
    trees_used = {}
    for zone, model in models.items():
        if getattr(model, "best_iteration", None) is not None:
            trees_used[zone] = int(model.best_iteration) + 1
        else:
            trees_used[zone] = params["n_estimators"]
    counts = np.array(list(trees_used.values()))
    print(f"xgb: trees used per model: min {counts.min()}, median {int(np.median(counts))}, max {counts.max()} "
          f"(cap {params['n_estimators']})")

    # forecast every eval split, every hour (hours that do not exist stay NaN), and turn back into prices
    forecasts = {}
    for split, split_samples in eval_samples.items():
        inputs = split_arrays[split]["x"]
        rows = inputs.reshape(-1, inputs.shape[2])                       # (samples * 25 hours, input columns)
        row_zone = np.repeat(split_samples.zone, samples.NUM_HOURS)

        prediction = np.full(len(rows), np.nan, dtype="float32")
        for zone, model in models.items():
            in_zone = row_zone == zone
            if in_zone.any():
                prediction[in_zone] = model.predict(rows[in_zone])       # a zone never seen in training stays NaN

        prediction = prediction.reshape(len(split_samples), samples.NUM_HOURS)
        forecasts[split] = scaling.from_asinh(prediction).astype("float32")

    return forecasts, {"trees_used": trees_used}
