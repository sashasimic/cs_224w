"""ZoneGAT: our graph neural network for day-ahead electricity prices.

What it predicts
----------------
At 10:00 UTC on day D-1, before the day-ahead auction closes, the model forecasts the price of every hour of day D
in each of the 45 European bidding zones. The project's best model is one configuration of ZoneGAT
(configs/experiments/zonegat_seed0_fit.yaml, fine-tuned every month in zonegat_seed0_finetuned.yaml). The three
GAT baselines (baseline_gat, baseline_gat_links_off, baseline_gat_links_shuffled) are other configurations.

The graph
---------
- Nodes: the bidding zones. Each zone gets one node for every hour of day D.
- Edges: the physical interconnectors between zones, 180 directed links. They are the same for every hour.
  Every zone is also linked to itself (a self-loop), so it keeps its own information.
- Task: node-level regression. The model predicts one number for every node: the price of that zone in that hour.

A day has up to 25 hours (the day the clocks go back has 25), so a day is 25 small graphs ("snapshots"), one per
hour, each with 45 nodes. A training batch of several days is joined into one big graph that holds all its
snapshots, the way PyG batches many graphs (Colab 2). See batch_snapshots().

How the model is built
----------------------
We follow the three parts of a GNN from lecture 4 (the GNN design space) and Colabs 2-4.

1. Pre-processing: build a feature vector (embedding) for every node.
   - history_encoder: a GRU reads the zone's last 168 hours (one week) and sums them up in one vector.
   - node_encoder: a linear layer joins that week summary with what we know about this hour of day D (load
     forecast, weather forecast, calendar, ...). The result is the node embedding.
   - hour_mixer: a bidirectional GRU runs over the 25 hours of the day, so that every hour also learns about the
     other hours of the same day. Its output is added to the node embedding (a skip connection).

2. Message passing: two GNN layers (GNNLayer) let every zone look at its neighbours across the interconnectors.
   Each layer uses graph attention (GATv2): every zone learns how much to listen to each of its neighbours.

3. Post-processing: an MLP (post_mp) turns every node embedding into one number, the predicted change from last
   week's price in the same hour (in asinh units, see epgnn/data/scaling.py).

The loss is the L1 error on that change, plus an L1 error on the price differences between linked zones (the
spreads), see epgnn/training/loss.py. The same network without step 2 is baseline_gru_mlp (models/gru_mlp.py).

Graph controls (config key graph)
---------------------------------
To check that the links really help, the same network can run on two other graphs:
  interconnects   the real interconnector graph (ZoneGAT, baseline_gat)
  shuffled        the links are rewired at random; every zone keeps its number of links (baseline_gat_links_shuffled)
  wrong           close to the worst case: every zone keeps its number of links, but each link joins two zones at
                  least 3 links apart on the real graph, so no zone is linked to a neighbour or a neighbour's neighbour
                  (zonegat_seed0_links_wrong_*)
  self            no links at all: every zone only attends to itself (baseline_gat_links_off). Same layers and
                  weights as the real graph, so the difference shows the value of the links alone.

The hour mixer and the cutoff rule (config key mixer_inputs)
------------------------------------------------------------
The hour mixer moves information between the hours of day D. So it must never read a value that is only
observed after the cutoff, or it could leak, say, the weather of 15:00 into the forecast for 9:00.
  known   (the GAT baselines) it reads only the columns in epgnn.data.features.KNOWN_AT_CUTOFF
  all     (ZoneGAT) it also reads the engineered columns in features.ENGINEERED_AT_CUTOFF, which are all known
          at the cutoff too (weather that was already observed, yesterday's prices, forecasts published on D-1)
tests/test_no_peek.py, tests/test_engineered_inputs.py and tests/test_weather_inputs.py check this.

Monthly fine-tuning (config key rolling, see epgnn/training/rolling.py)
-----------------------------------------------------------------------
After the first fit, we forecast the validation and test periods one calendar month at a time. Before each month
the model trains a little more on the days just before that month, as a real forecaster would. The fine-tuned
forecasts are the ones returned. The forecasts of the first fit are kept as runs/<name>/pred_<split>_static.npy.

Config keys
-----------
  graph          "interconnects" (default), "shuffled", "wrong" or "self"
  graph_seed     random seed of the shuffled or wrong graph (default: the model seed)
  hidden         size of the node embeddings (64)
  heads          attention heads per GNN layer (4)
  layers         number of GNN layers (2)
  ffn_mult       width of the feed-forward network inside a GNN layer, as a multiple of hidden (2)
  mlp_hidden     width of the post-processing MLP (128)
  mixer_inputs   "known" (default) or "all", see above
  rolling        monthly fine-tuning settings (off by default)
  init_from      name of an earlier run: load its weights (runs/<run>/model.pt) instead of fitting
and the keys of gru_mlp: feature_set, history_window, dropout, fit_splits, eval_splits, epochs, lr, patience,
batch_days, spread_weight, seed, device.
"""
import numpy as np
import torch
from torch import nn
from torch_geometric.nn import GATv2Conv

from epgnn.data import features, graph, samples, tables, tensors
from epgnn.evaluation import metrics
from epgnn.models.encoders import HistoryGRU
from epgnn.training import loop, rolling

GRAPHS = ("interconnects", "shuffled", "wrong", "self")


class GNNLayer(nn.Module):
    """One message-passing layer: graph attention over the zone graph, then a small feed-forward network.

    Both parts use layer normalisation, dropout and a skip connection (lecture 4: layer connectivity):

        x = x + Dropout(GATv2Conv(LayerNorm(x), edge_index))    message passing: listen to the neighbours
        x = x + Dropout(FFN(LayerNorm(x)))                       update: transform each node on its own

    How GATv2 attention works (PyG's GATv2Conv, Brody et al. 2022). For a zone v and each neighbour u (v itself
    included):
        score(v, u)  = a^T LeakyReLU(W_s x_v + W_t x_u)      how relevant neighbour u is for zone v
        alpha(v, u)  = softmax of the scores over all u       attention weights that add up to 1
        message(v)   = sum over u of alpha(v, u) * W_t x_u    the weighted average of the neighbours
    We use 4 attention heads of 16 numbers each and join them into one vector of 64 (multi-head attention, as in
    Colab 4). The GAT of Colab 4 puts the LeakyReLU after the vector a; GATv2 puts it before, which lets every zone
    rank its neighbours in its own way ("dynamic" attention).

    We use LayerNorm instead of BatchNorm because a batch mixes very different years and zones, and LayerNorm
    behaves the same in training and evaluation.
    """

    def __init__(self, hidden_dim: int, heads: int, dropout: float, ffn_mult: int = 2) -> None:
        super().__init__()

        # message passing: graph attention, 'heads' heads of hidden_dim / heads numbers each
        self.conv_norm = nn.LayerNorm(hidden_dim)
        self.conv = GATv2Conv(hidden_dim, hidden_dim // heads, heads=heads, dropout=dropout, add_self_loops=True)

        # update: a feed-forward network applied to every node separately (64 -> 128 -> 64)
        self.ffn_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_mult * hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_mult * hidden_dim, hidden_dim),
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """x: the node embeddings, (number of nodes, hidden_dim).
        edge_index: the links, (2, number of links): row 0 is the sending node, row 1 the receiving node."""

        # message passing: every zone collects attention-weighted messages from its neighbours
        x = x + self.dropout(self.conv(self.conv_norm(x), edge_index))

        # update: transform every node with the feed-forward network
        x = x + self.dropout(self.ffn(self.ffn_norm(x)))

        return x


def batch_snapshots(zone_edge_index: torch.Tensor, num_snapshots: int, num_zones: int) -> torch.Tensor:
    """Copy the zone graph once for every (day, hour) snapshot and join the copies into one big graph.

    This is how PyG puts several graphs into one mini-batch (Colab 2, torch_geometric.data.Batch): the graphs are
    placed side by side, with no links between them, so one GATv2Conv call handles all of them at once.

    In snapshot number s, zone k becomes node s * num_zones + k, so every copy of the links is shifted by
    s * num_zones. All our snapshots have the same links, so we build the shifted copies directly.

    Example: 2 zones linked both ways (zone_edge_index [[0, 1], [1, 0]]) and 3 snapshots give
        [[0, 1, 2, 3, 4, 5],
         [1, 0, 3, 2, 5, 4]]
    """
    # how far to shift each snapshot's copy: 0, num_zones, 2 * num_zones, ...
    shift = torch.arange(num_snapshots, device=zone_edge_index.device) * num_zones

    # one shifted copy of the links per snapshot: (2, num_snapshots, number of links)
    copies = zone_edge_index[:, None, :] + shift[None, :, None]

    # all copies in one edge_index: (2, num_snapshots * number of links)
    return copies.reshape(2, -1)


class ZoneGAT(nn.Module):
    """The model of the module docstring: pre-processing -> message passing -> post-processing."""

    def __init__(self, history_dim: int, day_dim: int, mixer_columns: list[int], hidden_dim: int = 64,
                 heads: int = 4, num_layers: int = 2, mlp_hidden_dim: int = 128, dropout: float = 0.1,
                 ffn_mult: int = 2) -> None:
        """history_dim: number of history columns; day_dim: number of day-D input columns;
        mixer_columns: positions of the day-D columns the hour mixer may read (see mixer_columns())."""
        super().__init__()

        # ---- 1. pre-processing ----
        # the week summary of every zone
        self.history_encoder = HistoryGRU(history_dim, hidden_dim)

        # week summary + this hour's inputs -> node embedding
        self.node_encoder = nn.Linear(hidden_dim + day_dim, hidden_dim)

        # the hour mixer: a GRU that runs forwards and backwards over the hours of the day
        assert mixer_columns, "the hour mixer needs at least one input column that is known at the cutoff"
        self.mixer_columns = list(mixer_columns)
        self.hour_mixer_in = nn.Linear(hidden_dim + len(self.mixer_columns), hidden_dim)
        self.hour_mixer = nn.GRU(hidden_dim, hidden_dim // 2, batch_first=True, bidirectional=True)

        self.dropout = nn.Dropout(dropout)

        # ---- 2. message passing ----
        self.gnn_layers = nn.ModuleList([GNNLayer(hidden_dim, heads, dropout, ffn_mult) for _ in range(num_layers)])

        # ---- 3. post-processing ("post_mp" as in Colabs 3 and 4): one MLP shared by all zones ----
        self.norm_out = nn.LayerNorm(hidden_dim)
        self.post_mp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, mlp_hidden_dim),
            nn.ReLU(),
            nn.Linear(mlp_hidden_dim, 1),
        )

    def forward(self, history: torch.Tensor, day_inputs: torch.Tensor, extra: dict) -> torch.Tensor:
        """Predict the price change of every zone in every hour of a batch of days.

        history     (days, zones, 168, history_dim)   each zone's last week, up to the cutoff
        day_inputs  (days, zones, 25, day_dim)        what we know about each hour of day D
        extra       {"edge_index": the zone graph (2, number of links)}; it also holds the zone pairs of the
                    spread loss, which the model does not use
        returns     (days, zones, 25)                 the predicted change on last week's price (asinh units)
        """
        num_days, num_zones, num_hours, _ = day_inputs.shape

        # ---- Step 1: pre-processing, a node embedding for every zone and hour ----

        # 1a. Sum up each zone's last week with the GRU, then copy the summary to every hour of the day.
        week = self.history_encoder(history.reshape(num_days * num_zones, *history.shape[2:]))
        week = week.reshape(num_days, num_zones, 1, -1).expand(-1, -1, num_hours, -1)

        # 1b. Join the week summary with each hour's inputs: the node embedding x, (days, zones, hours, hidden).
        x = self.node_encoder(torch.cat([week, day_inputs], dim=-1))

        # 1c. The hour mixer lets the hours of one day share information, forwards and backwards in time.
        #     It only reads inputs known at the cutoff. Hours that do not exist (on 23- and 24-hour days) are
        #     zero inputs at the end of the day.
        mixer_input = torch.cat([week, day_inputs[..., self.mixer_columns]], dim=-1)
        mixer_input = mixer_input.reshape(num_days * num_zones, num_hours, -1)
        mixed, _ = self.hour_mixer(self.hour_mixer_in(mixer_input))
        x = x + self.dropout(mixed.reshape(num_days, num_zones, num_hours, -1))     # skip connection

        # ---- Step 2: message passing between linked zones ----

        # One node per (day, hour, zone), ordered so that all zones of the same day and hour (one snapshot) are
        # next to each other. Then the zone graph is copied once per snapshot.
        x = x.permute(0, 2, 1, 3).reshape(num_days * num_hours * num_zones, -1)
        edge_index = batch_snapshots(extra["edge_index"], num_snapshots=num_days * num_hours, num_zones=num_zones)

        for layer in self.gnn_layers:
            x = layer(x, edge_index)

        # ---- Step 3: post-processing, one number per node ----

        out = self.post_mp(self.norm_out(x))                                         # (nodes, 1)
        return out.reshape(num_days, num_hours, num_zones).permute(0, 2, 1)         # (days, zones, hours)


def zone_edge_index(cfg: dict, zones: list[str]) -> tuple[torch.Tensor, dict]:
    """The zone graph chosen by config key graph, as an edge_index (2, number of links) over zone positions,
    and a few facts about it for the results file."""
    graph_type = cfg.get("graph", "interconnects")
    if graph_type not in GRAPHS:
        raise ValueError(f"unknown graph {graph_type!r}; use one of {GRAPHS}")

    # "self": no links; GATv2Conv adds a self-loop to every zone, so each zone only listens to itself
    if graph_type == "self":
        return torch.zeros((2, 0), dtype=torch.long), {}

    real_links = graph.zone_graph(zones)
    graph_seed = cfg.get("graph_seed", cfg.get("seed", 0))
    if graph_type == "shuffled":
        links = graph.zone_graph(zones, shuffled=True, seed=graph_seed)
    elif graph_type == "wrong":
        links = graph.zone_graph(zones, wrong=True, seed=graph_seed)
    else:
        links = real_links

    # how many links the graph shares with the real one (all of them, unless rewired)
    shared = set(map(tuple, links.T.tolist())) & set(map(tuple, real_links.T.tolist()))
    info = {"links": int(links.shape[1]), "links_shared_with_real_graph": len(shared)}

    # for the wrong graph: how far apart its linked zones are on the real graph
    if graph_type == "wrong":
        hops = graph.hop_distances(real_links, len(zones))[links[0], links[1]]
        info["mean_hops_between_linked_zones"] = round(float(hops.mean()), 2)
        info["min_hops_between_linked_zones"] = int(hops.min())
    return torch.as_tensor(links), info


def mixer_columns(cfg: dict, day_columns: list[str]) -> list[int]:
    """Positions of the day-D input columns the hour mixer may read (config key mixer_inputs: known or all)."""
    mixer_inputs = cfg.get("mixer_inputs", "known")
    if mixer_inputs not in ("known", "all"):
        raise ValueError(f"unknown mixer_inputs {mixer_inputs!r}")

    allowed = features.KNOWN_AT_CUTOFF
    if mixer_inputs == "all":
        allowed = allowed + features.ENGINEERED_AT_CUTOFF
    return [position for position, column in enumerate(day_columns) if column in allowed]


# ---- Step 2 of the pipeline (epgnn.prepare): what the model reads, and the input scaling ----
PREPARE_FAMILY = "torch"
PREPARE_KEYS = ("feature_set", "history_window")


def prepare(cfg: dict, split_samples: samples.Samples) -> dict[str, np.ndarray]:
    """The arrays this model reads for one split: history windows, day-D inputs and the target."""
    return tensors.arrays(split_samples, cfg)


def prepare_scaling(fit_arrays: list[dict]) -> dict[str, np.ndarray]:
    """The mean and standard deviation of every input, from the training splits only."""
    return tensors.fit_scaling(fit_arrays)


# ---- Step 3 of the pipeline (epgnn.run): train, forecast, and fine-tune every month if asked ----
def run(cfg: dict, data: dict) -> tuple[dict[str, np.ndarray], dict]:
    """Build ZoneGAT from the config, train it (or load the weights of init_from), and forecast the eval splits.

    data: the prepared data from epgnn.prepare.load: {"splits": {split: arrays}, "scaling": the input scaling}.
    Returns ({split: forecast prices (samples, 25)}, info about the run for the results file)."""
    torch.manual_seed(cfg.get("seed", 0))
    zones = cfg.get("zones") or tables.zones()
    fit_splits, eval_splits = cfg["fit_splits"], cfg["eval_splits"]
    split_arrays = data["splits"]

    # 1. The inputs: scaled tensors of every split, ordered (days, zones, ...).
    split_tensors = {split: tensors.to_tensors(arrays, data["scaling"], zones) for split, arrays in split_arrays.items()}
    for arrays in split_arrays.values():          # free the unscaled copies, they are large
        arrays.pop("history", None)
        arrays.pop("day_inputs", None)

    # the training data: all fit splits joined along the day axis
    train_tensors = {}
    for name in split_tensors[fit_splits[0]]:
        train_tensors[name] = torch.cat([split_tensors[split][name] for split in fit_splits])

    # 2. The graph, and the tensors every batch shares: the zone graph (for the model) and the linked zone pairs
    #    (for the spread loss).
    edge_index, graph_info = zone_edge_index(cfg, zones)
    extra = {"edge_index": edge_index, "spread_pairs": tensors.spread_pairs(zones)}

    # 3. The model.
    day_columns = [str(column) for column in split_arrays[fit_splits[0]]["day_columns"]]
    model = ZoneGAT(
        history_dim=train_tensors["history"].shape[-1],
        day_dim=train_tensors["day_inputs"].shape[-1],
        mixer_columns=mixer_columns(cfg, day_columns),
        hidden_dim=cfg.get("hidden", 64),
        heads=cfg.get("heads", 4),
        num_layers=cfg.get("layers", 2),
        mlp_hidden_dim=cfg.get("mlp_hidden", 128),
        dropout=cfg.get("dropout", 0.1),
        ffn_mult=cfg.get("ffn_mult", 2),
    )

    # 4. Train with early stopping on the validation split, or load the weights of an earlier run.
    batch_days = cfg.get("batch_days", 16)
    train_batches = loop.DayBatches(train_tensors, batch_days, shuffle=True, seed=cfg.get("seed", 0))
    val_batches = None
    if "val" in split_tensors:
        val_batches = loop.DayBatches(split_tensors["val"], batch_days, shuffle=False)

    init_from = cfg.get("init_from")
    if init_from:
        model.load_state_dict(torch.load(loop.run_dir(init_from) / "model.pt", map_location="cpu"))
        info = {"epochs": 0, "init_from": init_from}
        print(f"  weights of runs/{init_from}/model.pt, no fit", flush=True)
    else:
        info = loop.fit(model, train_batches, val_batches, cfg, extra, loop.run_dir(cfg.get("name", "gat")))

    info["n_params"] = sum(parameter.numel() for parameter in model.parameters())
    info["graph"] = cfg.get("graph", "interconnects")
    info.update(graph_info)
    info["mixer_columns"] = len(model.mixer_columns)

    # 5. Forecast every eval split, and turn the model output back into prices.
    forecasts = {}
    for split in eval_splits:
        batches = loop.DayBatches(split_tensors[split], batch_days, shuffle=False)
        output = loop.predict(model, batches, extra, cfg.get("device"))
        forecasts[split] = tensors.to_prices(output, split_arrays[split])

    # a model loaded from an earlier run must give that run's forecasts again
    if init_from:
        info["init_check"] = {}
        for split, forecast in forecasts.items():
            saved_file = loop.run_dir(init_from) / f"pred_{split}.npy"
            if saved_file.exists():
                mask = split_arrays[split]["mask"]
                difference = float(np.abs(np.load(saved_file)[mask] - forecast[mask]).max())
                info["init_check"][split] = difference
                print(f"  {split}: largest difference from the forecasts of {init_from}: {difference:.4f} EUR/MWh", flush=True)

    # 6. Monthly fine-tuning over the eval splits, if the config asks for it.
    rolling_settings = rolling.config(cfg)
    if rolling_settings is not None:
        forecasts = _fine_tune_monthly(model, cfg, rolling_settings, split_arrays, split_tensors, forecasts, extra, info)

    return forecasts, info


def _fine_tune_monthly(model: nn.Module, cfg: dict, settings: dict, split_arrays: dict[str, dict],
                       split_tensors: dict[str, dict], first_forecasts: dict[str, np.ndarray], extra: dict,
                       info: dict) -> dict[str, np.ndarray]:
    """Forecast the eval splits month by month, training the model a little before every month
    (epgnn.training.rolling). Returns the fine-tuned forecasts. The forecasts of the first fit are saved as
    pred_<split>_static.npy and scored in info["static_metrics"]."""
    fit_splits, eval_splits = cfg["fit_splits"], cfg["eval_splits"]

    # the delivery days of a split, in the order of its tensors
    def days_of(split: str) -> list[str]:
        num_zones = split_tensors[split]["history"].shape[1]
        sample_days = split_arrays[split]["day"]
        return [str(day) for day in sample_days[:len(sample_days) // num_zones]]

    # put all fit and eval days in date order and remember where each split's days are
    splits_in_order = sorted(dict.fromkeys(fit_splits + eval_splits), key=lambda split: days_of(split)[0])
    all_days = [day for split in splits_in_order for day in days_of(split)]
    if any(earlier >= later for earlier, later in zip(all_days, all_days[1:])):
        raise ValueError("rolling needs fit and eval splits that do not overlap")

    position_of = {day: i for i, day in enumerate(all_days)}
    positions = {split: np.array([position_of[day] for day in days_of(split)]) for split in splits_in_order}
    last_fit_day = max(int(positions[split].max()) for split in fit_splits)
    eval_positions = np.concatenate([positions[split] for split in eval_splits])
    if eval_positions.min() <= last_fit_day:
        raise ValueError("rolling needs eval splits that start after the last fit day")

    # roll through the eval months
    all_tensors = {}
    for name in split_tensors[splits_in_order[0]]:
        all_tensors[name] = torch.cat([split_tensors[split][name] for split in splits_in_order])
    output, monthly_log = rolling.roll(model, all_tensors, all_days, eval_positions, last_fit_day, settings, cfg,
                                       extra, cfg.get("batch_days", 16))
    forecasts = {split: tensors.to_prices(output[positions[split]], split_arrays[split]) for split in eval_splits}

    # keep the log, the forecasts of the first fit with their scores, and the final weights
    info["rolling"] = {**settings, "months": monthly_log}
    info["static_metrics"] = {}
    run_dir = loop.run_dir(cfg.get("name", "gat"))
    run_dir.mkdir(parents=True, exist_ok=True)
    for split, forecast in first_forecasts.items():
        np.save(run_dir / f"pred_{split}_static.npy", forecast)
        split_samples = samples.from_arrays(split_arrays[split])
        info["static_metrics"][split] = metrics.score(split_samples, forecast, split_arrays[split]["lag168"])
        print(f"  static {split}: mae={info['static_metrics'][split]['all']['mae']:.2f}", flush=True)
    torch.save(model.state_dict(), run_dir / "model_rolled.pt")

    return forecasts
