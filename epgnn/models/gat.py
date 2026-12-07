"""Checkpoints 3 and 3': GRU + GATv2 over the zone graph (no constraint nodes; those belong to hetero.py, 4b).

One graph per delivery hour:
  zone nodes     h_v = GRU(168-hour history) joined with the hour's day-D inputs x_t (checkpoint 2.5 encoder),
                 optionally the zone's Laplacian position (zone_pe) and cyclic calendar (time_encoding)
  interconnects  zone <-> zone over the physical interconnector list (epgnn.data.graph.zone_graph), no edge features
`layers` (2) pre-norm residual blocks, each LayerNorm -> GATv2 -> skip, then LayerNorm -> feed-forward -> skip
(Block); a final LayerNorm, then the checkpoint-2.5 head -> residual price target (epgnn.data.scaling), masked L1
+ spread loss (epgnn.train). Same data pipeline as gru_mlp, so the variants differ only in the graph:

  graph: interconnects   checkpoint 3   GRU + GATv2 on the zone graph
  graph: shuffled        control: links rewired at random, every zone keeps its number of links
  graph: self            control: every zone attends only to itself. Same layers and weights as the real
                         graph, so (interconnects - self) is the value of the connections alone
  graph: none            the GATv2 layers removed: feed-forward blocks only (fewer parameters)

Node inputs: the GRU summary, the hour's day-D inputs (time_encoding "cyclic" turns hour/weekday/month into
sin/cos pairs), and with zone_pe = k the zone's k Laplacian eigenvectors of the interconnector graph
(epgnn.data.graph.laplacian_pe; signs flipped at random in training). Both are off by default.

Cross-hour layer (hour_mixer: bigru, off by default). Without it the 25 hours of day D never exchange
information: each hour sees the week summary and its own inputs. With it, a bidirectional GRU runs over each
zone's 25 delivery hours before the graph blocks and its output is added to every hour's state (skip), so an
hour also knows yesterday's whole price curve and tomorrow's whole load-forecast curve. It reads the week
summary and only the columns in epgnn.data.features.KNOWN_AT_CUTOFF, never the lag-24 weather, so nothing
that is observed after the cutoff can travel from one hour to another (tests/test_no_peek.py). With
mixer_inputs: all it also reads the engineered columns of the feature set (features.ENGINEERED_AT_CUTOFF:
cutoff-safe weather, yesterday's price statistics, load-forecast shape, JAO exposure), which are known at
the cutoff too (tests/test_engineered_inputs.py).

Link features (edge_feats: flows, off by default): every link carries the lagged flows in both directions
(epgnn.data.graph.edge_inputs; columns in features.EDGE_KNOWN_AT_CUTOFF). How they are used depends on `message`:
  message: gat    GATv2 with the link features inside the attention score: they change how much weight a
                  neighbour gets, the message itself is still a transform of the neighbour's state
  message: pair   pairwise messages (PairConv): a small network reads both ends and the link and writes a
                  message for that pair; a zone sums the messages of its links
On the shuffled graph each link gets the feature series of a random real link.

Link capacity (edge_capacity, off by default; needs edge_feats: flows): three more link features from JAO's
maximum bilateral exchange (features.EDGE_CAPACITY; Core borders from June 2022) - the capacity in both
directions and a 0/1 "has a capacity" column, which also covers the other borders and the years before.
  edge_capacity: day        the capacity of the delivery hour itself, published on D-1 before the cutoff
  edge_capacity: lag24      the capacity 24 hours earlier (published on D-2): the strictly safe version
  edge_capacity: scrambled  control: days permuted, so the values and the 0/1 column stay but say nothing about the day

Output head (zone_head, "none" by default). By default every weight of the model is shared by all zones: a
zone is told apart only by its inputs. zone_head gives each zone output weights of its own:
  zone_head: linear   the head's two hidden layers stay shared, the last layer (128 -> 1) is one per zone
  zone_head: mlp      the whole head (64 -> 128 -> 128 -> 1) is one per zone (ZoneHeads)
The zone order is the sorted zone list, the same in training and evaluation.

Flow-based constraints (constraints, off by default; epgnn.data.constraints). The constraints of the same UTC
hour one day earlier, in one of three forms, with the base inputs unchanged:
  constraints: {form: links, message: att | pair}
      numbers on the interconnector links between Core zones (how an exchange across the link loads the
      constraints). att: inside the GATv2 attention score; pair: inside pairwise messages (PairConv)
  constraints: {form: meta, message: att | pair | weight}
      a second relation in every block: links between all pairs of Core zones, the two hops zone -> constraint
      -> zone folded into one. att and pair as above on those links; weight: a plain weighted sum with fixed
      weights accumulated over the shared constraints (WeightedSum), no attention
  constraints: {form: nodes, c_hidden: 32, c_heads: 4}
      the constraints as nodes: in every block the Core zones write to the constraints they load and read
      back from them (ConstraintRound), so one block is two hops on the zone-constraint graph
  control: scrambled   the domain days permuted (same values, wrong days)
Zones outside Core, hours without a domain and the years before June 2022 get no constraint message.

Structure variants (all off by default; the default model and its parameters are unchanged):
  layers: 3             a third block, so a message can travel three links
  post_mixer: bigru     a second cross-hour layer AFTER the graph blocks: per zone, a bidirectional GRU over the
                        25 hours of the final states, added as a skip. What a zone learns from its neighbours at
                        one hour then reaches its other hours. Allowed only when every day-D column is known at
                        the cutoff (all of them read by the first cross-hour layer) and with no link or
                        constraint inputs, so nothing observed after the cutoff can travel between hours
                        (tests/test_structure_variants.py)
  global_node: mean     a market-wide node in every block, beside the links: per (day, hour) snapshot the zones'
                        normalised states are averaged, passed through a small network and handed back to every
                        zone, which mixes it with its own state (a virtual node). Never mixes days or hours
  pe_signs: fixed       with zone_pe: k, the Laplacian position with a fixed sign per eigenvector and no random
                        flips in training (epgnn.data.graph.laplacian_pe); "random" (default) flips them

Monthly fine-tuning (rolling, off by default; epgnn.rolling): after the fit, the eval splits are forecast one
calendar month at a time and the model is trained a little further before each month on the days just before
it. The forecasts returned are then the rolling ones; those of the initial fit are saved as
runs/<name>/pred_<split>_static.npy and scored in info["static_metrics"].
  init_from: <run>    skip the fit and start from runs/<run>/model.pt, the best-validation weights of an
                      earlier run with the same model settings and fit splits (the input scaling is
                      recomputed from the fit splits, as in that run)

Config keys: as gru_mlp plus graph, graph_seed (seed of the shuffled graph; the model seed by default),
heads (4), layers (2), ffn_mult (2), zone_pe (0), pe_signs ("random"), hour_mixer ("none"), mixer_inputs ("known"),
post_mixer ("none"), global_node ("none"),
edge_feats ("none"), message ("gat"), edge_capacity ("none"), zone_head ("none"), constraints (off),
rolling (off), init_from.
A longer history is just history_window (168 by default): the window still ends at the cutoff and only
reaches further back.
"""
from typing import Optional

import numpy as np
import torch
from torch import nn
from torch.nn import functional as Fn
from torch_geometric.nn import GATv2Conv, MessagePassing

from epgnn import metrics
from epgnn import rolling as R
from epgnn import train as T
from epgnn.data import constraints as C
from epgnn.data import features as F
from epgnn.data import graph as G
from epgnn.data import samples as S
from epgnn.data import scaling as SC
from epgnn.data import tables
from epgnn.models import gru_mlp as M
from epgnn.models import persistence
from epgnn.models.encoders import HistoryGRU


class PairConv(MessagePassing):
    """Pairwise messages. For the link j -> i a small network reads the receiver, the sender and the link,
    m_ij = MLP([x_i, x_j, e_ij]), and zone i sums the messages of its links. Unlike GATv2 the message depends
    on both ends (so it can use differences across a link) and the sum is not normalised (several links add up)."""

    def __init__(self, hidden: int, edge_dim: int, dropout: float) -> None:
        super().__init__(aggr="add")
        self.mlp = nn.Sequential(nn.Linear(2 * hidden + edge_dim, hidden), nn.ELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden))

    # Optional[...] and not `X | None` in this class: torch_geometric inspects these signatures and cannot read the latter
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_i: torch.Tensor, x_j: torch.Tensor, edge_attr: Optional[torch.Tensor]) -> torch.Tensor:
        return self.mlp(torch.cat([x_i, x_j] if edge_attr is None else [x_i, x_j, edge_attr], dim=-1))


class WeightedSum(MessagePassing):
    """Messages with fixed weights: zone i receives sum_j w+_ij W1 x_j + sum_j w-_ij W2 x_j, where the two
    weights of a link are given (edge_weight (E, 2), here the positive and the negative part of the
    co-exposure of two zones, normalised per receiving zone). Nothing is learned about which link matters:
    the constraint data sets the weights, the two linear maps what is sent."""

    def __init__(self, hidden: int) -> None:
        super().__init__(aggr="add")
        self.pos = nn.Linear(hidden, hidden, bias=False)
        self.neg = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor) -> torch.Tensor:
        return self.propagate(edge_index, x=x, edge_weight=edge_weight)

    def message(self, x_j: torch.Tensor, edge_weight: torch.Tensor) -> torch.Tensor:
        return edge_weight[:, :1] * self.pos(x_j) + edge_weight[:, 1:] * self.neg(x_j)


class ConstraintRound(nn.Module):
    """Zones and the constraints of the hour exchange messages once, dense over one snapshot at a time.

      zones -> constraints   k_c <- k_c + MLP([k_c, sum_z p_cz W u_z, sum_z |p_cz| W u_z])
                             a constraint collects the states of the Core zones, weighted by its signed and
                             by its absolute PTDF towards them
      constraints -> zones   each Core zone attends over the constraints it loads (|p_cz| >= ptdf_min),
                             GATv2-style with the PTDF in the score and in the message:
                             score = a . LeakyReLU(Wq u_z + Wk k_c + w1 p_cz + w2 |p_cz|)
                             u_z  <- u_z + Drop(Lin(sum_c softmax(score) (Wv k_c + v p_cz)))
    Two hops on the zone-constraint graph, so after one round a zone has heard from every zone that loads
    one of its constraints. A zone that loads no constraint (all non-Core zones, hours without a domain)
    is left unchanged. Shapes: u (S, Z, hidden), k (S, C, c_hidden), p (S, C, Zc), mask (S, C), core (Zc,)."""

    def __init__(self, hidden: int, c_hidden: int, heads: int, dropout: float, ptdf_min: float) -> None:
        super().__init__()
        assert c_hidden % heads == 0
        self.heads, self.ptdf_min = heads, ptdf_min
        self.ln_u, self.ln_k, self.ln_k2 = nn.LayerNorm(hidden), nn.LayerNorm(c_hidden), nn.LayerNorm(c_hidden)
        self.z2c = nn.Linear(hidden, c_hidden, bias=False)
        self.upd = nn.Sequential(nn.Linear(3 * c_hidden, c_hidden), nn.ELU(), nn.Linear(c_hidden, c_hidden))
        self.q = nn.Linear(hidden, c_hidden, bias=False)
        self.key = nn.Linear(c_hidden, c_hidden)
        self.val = nn.Linear(c_hidden, c_hidden, bias=False)
        self.wp = nn.Parameter(torch.zeros(2, c_hidden))             # the PTDF and its size in the score
        self.vp = nn.Parameter(torch.zeros(c_hidden))                # the signed PTDF in the message
        self.att = nn.Parameter(torch.empty(heads, c_hidden // heads))
        nn.init.xavier_uniform_(self.att)
        self.out = nn.Linear(c_hidden, hidden)
        self.drop = nn.Dropout(dropout)

    def forward(self, u: torch.Tensor, k: torch.Tensor, p: torch.Tensor, mask: torch.Tensor,
                core: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        S, n_c, n_z = p.shape
        uc = self.ln_u(u[:, core])                                                    # (S, Zc, hidden)
        z = self.z2c(uc)                                                              # (S, Zc, c_hidden)
        k = k + self.upd(torch.cat([self.ln_k(k), p @ z, p.abs() @ z], dim=-1)) * mask[..., None]
        kn = self.ln_k2(k)
        pt = p.transpose(1, 2)[..., None]                                             # (S, Zc, C, 1)
        e = self.q(uc)[:, :, None, :] + self.key(kn)[:, None, :, :] + pt * self.wp[0] + pt.abs() * self.wp[1]
        score = (Fn.leaky_relu(e, 0.2).view(S, n_z, n_c, self.heads, -1) * self.att).sum(-1)       # (S, Zc, C, heads)
        loads = (p.abs().transpose(1, 2) >= self.ptdf_min) & mask[:, None, :]                      # (S, Zc, C)
        score = score.masked_fill(~loads[..., None], float("-inf"))
        score = score.masked_fill(~loads.any(-1)[:, :, None, None], 0.0)              # a zone that loads nothing: finite, then zeroed
        alpha = torch.softmax(score, dim=2) * loads[..., None]
        v = (self.val(kn)[:, None, :, :] + pt * self.vp).view(S, n_z, n_c, self.heads, -1)
        m = (alpha[..., None] * v).sum(2).reshape(S, n_z, -1)                         # (S, Zc, c_hidden)
        delta = self.drop(self.out(m)) * loads.any(-1, keepdim=True)
        return u.index_add(1, core, delta), k


class Block(nn.Module):
    """One message-passing block, pre-norm residual (the lecture-7 layer recipe of normalisation, dropout,
    activation and skip connections, in the Transformer / GraphGPS order so the residual stream itself is
    never normalised and gradients reach the GRU unchanged):

      u <- u + Drop(MSG(LN(u)))        messages from interconnected zones: GATv2 (with the zone's own
                                       self-loop; link features in the attention if given) or PairConv
      u <- u + Drop(FFN(LN(u)))        per-node feed-forward, 64 -> 128 -> 64 with ELU

    LayerNorm, not BatchNorm: batches mix eras and zones, and LayerNorm keeps no running statistics that
    could differ between training and evaluation. With use_zz=False the message step is skipped.

    Constraint forms (module doc): `meta` adds the messages of a second relation to the first step, from the
    same normalised states, u <- u + Drop(MSG(LN(u))) + Drop(META(LN(u))), with no self-loops and no bias,
    so a zone without meta links receives nothing from it. `nodes` puts a ConstraintRound between the two steps.
    """

    def __init__(self, hidden: int, heads: int, dropout: float, use_zz: bool, ffn_mult: int = 2,
                 edge_dim: int = 0, message: str = "gat", meta: str = "none", meta_dim: int = 0,
                 nodes: dict | None = None, glob: bool = False) -> None:
        super().__init__()
        self.ln_u = nn.LayerNorm(hidden)
        self.meta_kind = meta
        self.meta: nn.Module | None = None
        if meta == "att":
            self.meta = GATv2Conv(hidden, hidden // heads, heads=heads, dropout=dropout, add_self_loops=False,
                                  edge_dim=meta_dim, bias=False)
        elif meta == "pair":
            self.meta = PairConv(hidden, meta_dim, dropout)
        elif meta == "weight":
            self.meta = WeightedSum(hidden)
        elif meta != "none":
            raise ValueError(f"unknown meta message {meta!r}")
        self.cround = ConstraintRound(hidden, nodes["c_hidden"], nodes["c_heads"], dropout, nodes["ptdf_min"]) if nodes else None
        self.zz: nn.Module | None = None
        if use_zz and message == "pair":
            self.zz = PairConv(hidden, edge_dim, dropout)
        elif use_zz and edge_dim:
            self.zz = GATv2Conv(hidden, hidden // heads, heads=heads, dropout=dropout, add_self_loops=True,
                                edge_dim=edge_dim, fill_value=0.0)
        elif use_zz:
            self.zz = GATv2Conv(hidden, hidden // heads, heads=heads, dropout=dropout, add_self_loops=True)
        self.ln_ffn = nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(nn.Linear(hidden, ffn_mult * hidden), nn.ELU(), nn.Dropout(dropout),
                                 nn.Linear(ffn_mult * hidden, hidden))
        self.drop = nn.Dropout(dropout)
        self.glob: nn.Module | None = None                     # global_node: the market-wide node (module doc)
        if glob:
            self.ln_g = nn.LayerNorm(hidden)
            self.glob = nn.Sequential(nn.Linear(hidden, ffn_mult * hidden), nn.ELU(), nn.Linear(ffn_mult * hidden, hidden))
            self.glob_out = nn.Linear(2 * hidden, hidden)

    def forward(self, u: torch.Tensor, edge_index: torch.Tensor | None, edge_attr: torch.Tensor | None = None,
                aux: dict | None = None, n_zones: int = 0) -> torch.Tensor:
        """aux (constraint forms only): meta_index, meta_attr or meta_weight for `meta`; for `nodes` the keys
        sel (the snapshots that have a domain), k, p, mask (of those snapshots), core, shape = (S, Z); "k" is
        replaced by the constraints' new states. n_zones (global_node only): zones per snapshot; the rows of u
        are snapshot-major, so rows s*Z .. s*Z+Z-1 are snapshot s."""
        if self.zz is not None or self.meta is not None:
            un = self.ln_u(u)
            upd = 0.0
            if self.zz is not None:
                upd = self.drop(self.zz(un, edge_index) if edge_attr is None else self.zz(un, edge_index, edge_attr))
            if self.meta is not None:
                assert aux is not None
                upd = upd + self.drop(self.meta(un, aux["meta_index"], aux["meta_weight" if self.meta_kind == "weight" else "meta_attr"]))
            u = u + upd
        if self.glob is not None:                                     # one mean per snapshot: never across days or hours
            assert n_zones > 0 and u.shape[0] % n_zones == 0
            un = self.ln_g(u).reshape(-1, n_zones, u.shape[-1])
            g = self.glob(un.mean(dim=1, keepdim=True)).expand(-1, n_zones, -1)
            u = u + self.drop(self.glob_out(torch.cat([un, g], dim=-1))).reshape(u.shape)
        if self.cround is not None:
            assert aux is not None
            S, Z = aux["shape"]
            if len(aux["sel"]):                                       # snapshots without a domain are not touched
                u3 = u.reshape(S, Z, -1)
                un, aux["k"] = self.cround(u3[aux["sel"]], aux["k"], aux["p"], aux["mask"], aux["core"])
                u = u3.index_copy(0, aux["sel"], un).reshape(S * Z, -1)
        return u + self.drop(self.ffn(self.ln_ffn(u)))


class ZoneHeads(nn.Module):
    """One stack of linear layers per zone: layer k of zone z has its own weight (dims[k], dims[k+1]) and bias.
    Input (N, Z, dims[0]) with the zones on the second axis, output (N, Z, dims[-1]); zone z's output is
    computed from zone z's input with zone z's weights only. ReLU between layers and dropout after the first,
    as in the shared head; each layer starts like an nn.Linear of the same size."""

    def __init__(self, n_zones: int, dims: list[int], dropout: float) -> None:
        super().__init__()
        self.w = nn.ParameterList(nn.Parameter(torch.empty(n_zones, a, b)) for a, b in zip(dims, dims[1:]))
        self.b = nn.ParameterList(nn.Parameter(torch.empty(n_zones, b)) for b in dims[1:])
        for w, b in zip(self.w, self.b):
            bound = w.shape[1] ** -0.5
            nn.init.uniform_(w, -bound, bound)
            nn.init.uniform_(b, -bound, bound)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        last = len(self.w) - 1
        for k, (w, b) in enumerate(zip(self.w, self.b)):
            x = torch.einsum("nzi,zio->nzo", x, w) + b
            if k < last:
                x = torch.relu(x)
                if k == 0:
                    x = self.drop(x)
        return x


class ZoneGAT(nn.Module):
    def __init__(self, n_hist: int, n_day: int, hidden: int = 64, heads: int = 4, layers: int = 2,
                 mlp_hidden: int = 128, dropout: float = 0.1, use_zz: bool = True, ffn_mult: int = 2,
                 n_pe: int = 0, mix_cols: list[int] | None = None, edge_dim: int = 0, message: str = "gat",
                 zone_head: str = "none", n_zones: int = 0, meta: str = "none", meta_dim: int = 0,
                 nodes: dict | None = None, post_mix: bool = False, global_node: bool = False,
                 pe_flip: bool = True) -> None:
        super().__init__()
        if zone_head not in ("none", "linear", "mlp"):
            raise ValueError(f"unknown zone_head {zone_head!r}")
        if zone_head != "none" and n_zones < 1:
            raise ValueError("zone_head needs n_zones")
        self.edge_dim = edge_dim
        self.meta, self.nodes = meta, nodes
        self.needs_batch = bool(edge_dim) or meta != "none" or bool(nodes)    # per-hour inputs are looked up by the batch's hour index
        self.c_in = nn.Sequential(nn.Linear(nodes["c_dim"], nodes["c_hidden"]), nn.ELU(),
                                  nn.Linear(nodes["c_hidden"], nodes["c_hidden"])) if nodes else None
        self.enc = HistoryGRU(n_hist, hidden)
        self.n_pe, self.pe_flip = n_pe, pe_flip
        self.inp = nn.Linear(hidden + n_day + n_pe, hidden)          # embedding into the residual stream
        self.mix_cols = list(mix_cols or [])                         # day-D columns the cross-hour layer may read
        if self.mix_cols:
            self.mix_in = nn.Linear(hidden + len(self.mix_cols), hidden)
            self.mix = nn.GRU(hidden, hidden // 2, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList(Block(hidden, heads, dropout, use_zz, ffn_mult, edge_dim, message, meta, meta_dim, nodes,
                                          glob=global_node) for _ in range(layers))
        self.post_mix: nn.GRU | None = None                          # post_mixer: the second cross-hour layer (module doc)
        if post_mix:
            if len(self.mix_cols) != n_day:
                raise ValueError("post_mixer needs every day-D column to be known at the cutoff and read by the "
                                 "first cross-hour layer (hour_mixer: bigru, mixer_inputs: all, no lag-24 weather)")
            if edge_dim or meta != "none" or nodes:
                raise ValueError("post_mixer is not allowed with link or constraint inputs")
            self.ln_post = nn.LayerNorm(hidden)
            self.post_mix = nn.GRU(hidden, hidden // 2, batch_first=True, bidirectional=True)
        self.ln_out = nn.LayerNorm(hidden)                           # pre-norm stacks end with a norm
        self.zone_out: ZoneHeads | None = None
        if zone_head == "none":                                      # one head shared by all zones
            self.head: nn.Module = nn.Sequential(nn.Linear(hidden, mlp_hidden), nn.ReLU(), nn.Dropout(dropout),
                                                 nn.Linear(mlp_hidden, mlp_hidden), nn.ReLU(), nn.Linear(mlp_hidden, 1))
        elif zone_head == "linear":                                  # shared hidden layers, last layer per zone
            self.head = nn.Sequential(nn.Linear(hidden, mlp_hidden), nn.ReLU(), nn.Dropout(dropout),
                                      nn.Linear(mlp_hidden, mlp_hidden), nn.ReLU())
            self.zone_out = ZoneHeads(n_zones, [mlp_hidden, 1], dropout)
        else:                                                        # the whole head per zone
            self.head = nn.Identity()
            self.zone_out = ZoneHeads(n_zones, [hidden, mlp_hidden, mlp_hidden, 1], dropout)

    def forward(self, hist: torch.Tensor, xday: torch.Tensor, extra: dict, batch: dict | None = None) -> torch.Tensor:
        B, Z, H, _ = xday.shape
        dev = xday.device
        h = self.enc(hist.reshape(B * Z, *hist.shape[2:])).reshape(B, Z, 1, -1).expand(-1, -1, H, -1)
        parts = [h, xday]
        if self.n_pe:
            pe = extra["zone_pe"]                                                       # (Z, k)
            if self.training and self.pe_flip:    # eigenvector signs are arbitrary: flip each one at random (lecture 8)
                pe = pe * (torch.randint(0, 2, (1, pe.shape[1]), device=dev) * 2 - 1)
            parts.append(pe[None, :, None, :].expand(B, -1, H, -1))
        u = self.inp(torch.cat(parts, dim=-1))                                        # (B, Z, H, hidden)
        if self.mix_cols:
            # Cross-hour layer: per zone, a GRU walks forwards and backwards over the H delivery hours. Slots
            # that do not exist (23/24-hour days) sit at the end with all-zero inputs; they only change the
            # backward start state, which then depends on the day's length (calendar, not future data).
            seq = torch.cat([h, xday[..., self.mix_cols]], dim=-1).reshape(B * Z, H, -1)
            mixed, _ = self.mix(self.mix_in(seq))                                     # (B*Z, H, hidden)
            u = u + self.drop(mixed.reshape(B, Z, H, -1))
        u = u.permute(0, 2, 1, 3).reshape(B * H * Z, -1)                               # snapshot-major nodes
        edge_index = None
        zz = extra.get("zz")
        if zz is not None:              # the zone graph copied once per (day, hour) snapshot, as one disjoint union
            offs = torch.arange(B * H, device=dev) * Z
            edge_index = (zz[:, None, :] + offs[None, :, None]).reshape(2, zz.shape[1] * B * H)
        edge_attr = None
        if self.edge_dim:
            assert batch is not None and zz is not None
            hidx = batch["hidx"]                                                       # (B, H), -1 = no such slot
            ea = extra["edge_x"][hidx.clamp(min=0)] * (hidx >= 0)[..., None, None]     # (B, H, E, F)
            edge_attr = ea.reshape(B * H * zz.shape[1], -1)                            # same order as edge_index
        aux: dict | None = None
        if self.meta != "none":
            assert batch is not None
            hidx = batch["hidx"]
            has = (extra["meta_has"][hidx.clamp(min=0)] & (hidx >= 0)).reshape(B * H)          # snapshots with a domain
            me = extra["meta_ei"]
            offs = torch.arange(B * H, device=dev)[has] * Z
            aux = {"meta_index": (me[:, None, :] + offs[None, :, None]).reshape(2, -1)}        # no links without a domain
            key = "meta_w" if self.meta == "weight" else "meta_x"
            aux["meta_weight" if self.meta == "weight" else "meta_attr"] = extra[key][hidx.clamp(min=0)].reshape(B * H, me.shape[1], -1)[has].reshape(-1, extra[key].shape[-1])
        if self.nodes:
            assert batch is not None and self.c_in is not None
            hidx = batch["hidx"]
            row = torch.where(hidx >= 0, extra["c_row"][hidx.clamp(min=0)], hidx).reshape(B * H)   # -1: no slot or no domain
            sel = torch.nonzero(row >= 0).squeeze(1)                                           # the snapshots with a domain
            row = row[sel]
            n = extra["c_n"][row]
            n_c = max(int(n.max()), 1) if len(sel) else 1                                      # pad to the batch's largest hour
            mask = torch.arange(n_c, device=dev)[None, :] < n[:, None]
            aux = {"sel": sel, "k": self.c_in(extra["c_x"][row, :n_c].float()) * mask[..., None],
                   "p": extra["c_p"][row, :n_c].float(), "mask": mask, "core": extra["c_core"], "shape": (B * H, Z)}
        for layer in self.layers:
            u = layer(u, edge_index, edge_attr, aux, Z)
        if self.post_mix is not None:       # per zone and day, over its H hours: (B, H, Z) rows -> (B*Z, H) sequences
            seq = self.ln_post(u).reshape(B, H, Z, -1).permute(0, 2, 1, 3).reshape(B * Z, H, -1)
            mixed, _ = self.post_mix(seq)
            u = u + self.drop(mixed.reshape(B, Z, H, -1).permute(0, 2, 1, 3).reshape(B * H * Z, -1))
        out = self.head(self.ln_out(u))
        if self.zone_out is not None:                                # nodes are snapshot-major: (B*H, Z, .)
            out = self.zone_out(out.reshape(B * H, Z, -1))
        return out.reshape(B, H, Z).permute(0, 2, 1)


CONSTRAINT_DEFAULTS = {"form": None, "message": "att", "control": "none", "lag_hours": 24, "c_hidden": 32, "c_heads": 4}
CONSTRAINT_MESSAGES = {"links": ("att", "pair"), "meta": ("att", "pair", "weight"), "nodes": ("att",)}


def constraint_config(cfg: dict) -> dict | None:
    """The `constraints` settings of a run config with defaults filled in; None when the key is absent."""
    spec = cfg.get("constraints")
    if not spec:
        return None
    c = dict(CONSTRAINT_DEFAULTS)
    unknown = set(spec) - set(c)
    if unknown:
        raise ValueError(f"unknown constraints keys {sorted(unknown)}")
    c.update(spec)
    if c["form"] not in CONSTRAINT_MESSAGES or c["control"] not in ("none", "scrambled"):
        raise ValueError(f"constraints: form must be links, meta or nodes and control none or scrambled, got {c}")
    if c["message"] not in CONSTRAINT_MESSAGES[c["form"]]:
        raise ValueError(f"constraints form {c['form']}: message must be one of {CONSTRAINT_MESSAGES[c['form']]}, got {c['message']!r}")
    return c


def _hour_index(raws: dict[str, dict], zones: list[str]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Unique sorted delivery hours over all splits and, per split, the (days, H) index into them (-1 = no slot)."""
    per = {sp: M._day_major(r["s"], r["s"].hours, zones).max(axis=1) for sp, r in raws.items()}    # slots are shared by zones
    hours = np.unique(np.concatenate([v[v >= 0] for v in per.values()]))
    return hours, {sp: np.where(v >= 0, np.searchsorted(hours, np.where(v >= 0, v, hours[0])), -1) for sp, v in per.items()}


def run(cfg: dict, fit_splits: list[str], eval_splits: list[str]) -> dict[str, np.ndarray]:
    torch.manual_seed(cfg.get("seed", 0))
    zones = cfg.get("zones") or tables.zones()
    graph = cfg.get("graph", "interconnects")

    fit_raw = {sp: M.raw(sp, cfg, zones) for sp in fit_splits}
    ev_raw = {sp: M.raw(sp, cfg, zones) for sp in eval_splits}
    scalers = M.fit_scalers(list(fit_raw.values()))
    tens = {sp: M.to_tensors(r, scalers, zones) for sp, r in {**fit_raw, **ev_raw}.items()}
    for r in (*fit_raw.values(), *ev_raw.values()):                # the unscaled copies are not needed any more
        r.pop("hist", None)
        r.pop("xday", None)

    extra: dict = {"spread_pairs": M.spread_pairs(zones)}
    if graph not in ("interconnects", "shuffled", "self", "none"):
        raise ValueError(f"unknown graph {graph!r}")
    graph_info: dict = {}
    graph_seed = cfg.get("graph_seed", cfg.get("seed", 0))
    if graph == "self":
        extra["zz"] = torch.zeros((2, 0), dtype=torch.long)       # no links; GATv2 adds each zone's self-loop
    elif graph != "none":
        real = G.zone_graph(zones)
        ei = G.zone_graph(zones, shuffled=True, seed=graph_seed) if graph == "shuffled" else real
        extra["zz"] = torch.as_tensor(ei)
        kept = len(set(map(tuple, ei.T.tolist())) & set(map(tuple, real.T.tolist())))
        graph_info = {"links": int(ei.shape[1]), "links_shared_with_real_graph": kept}
    pe_signs, post_mixer, global_node = cfg.get("pe_signs", "random"), cfg.get("post_mixer", "none"), cfg.get("global_node", "none")
    if pe_signs not in ("random", "fixed") or post_mixer not in ("none", "bigru") or global_node not in ("none", "mean"):
        raise ValueError(f"unknown pe_signs {pe_signs!r}, post_mixer {post_mixer!r} or global_node {global_node!r}")
    if cfg.get("zone_pe", 0):
        extra["zone_pe"] = torch.as_tensor(G.laplacian_pe(zones, cfg["zone_pe"], fix_signs=pe_signs == "fixed"))

    edge_feats, message, edge_dim = cfg.get("edge_feats", "none"), cfg.get("message", "gat"), 0
    capacity = cfg.get("edge_capacity", "none")
    if edge_feats not in ("none", "flows") or message not in ("gat", "pair") or capacity not in G.CAPACITY_MODES:
        raise ValueError(f"unknown edge_feats {edge_feats!r}, message {message!r} or edge_capacity {capacity!r}")
    if capacity != "none" and edge_feats != "flows":
        raise ValueError("edge_capacity needs edge_feats: flows")
    if edge_feats == "flows":
        if graph not in ("interconnects", "shuffled"):
            raise ValueError("edge_feats: flows needs graph: interconnects or shuffled")
        hours, hidx = _hour_index({**fit_raw, **ev_raw}, zones)
        ex = G.edge_inputs(zones, hours, shuffled=graph == "shuffled", seed=graph_seed, capacity=capacity)
        fit_rows = np.unique(np.concatenate([hidx[sp][hidx[sp] >= 0] for sp in fit_splits]))
        ex = SC.ZScaler().fit(ex[fit_rows]).transform(ex)             # statistics from the fit hours only; missing -> 0
        extra["edge_x"], edge_dim = torch.as_tensor(ex), ex.shape[-1]
        for sp in tens:
            tens[sp]["hidx"] = torch.as_tensor(hidx[sp])
    cons = constraint_config(cfg)
    meta, meta_dim, nodes = "none", 0, None
    if cons is not None:
        if graph != "interconnects" or edge_feats != "none":
            raise ValueError("constraints needs graph: interconnects and edge_feats: none")
        hours, hidx = _hour_index({**fit_raw, **ev_raw}, zones)
        fit_rows = np.unique(np.concatenate([hidx[sp][hidx[sp] >= 0] for sp in fit_splits]))
        scramble = graph_seed if cons["control"] == "scrambled" else None
        if cons["form"] == "links":                                   # statistics from the fit hours only; missing -> 0
            ex = C.link_features(zones, hours, cons["lag_hours"], scramble)
            extra["edge_x"], edge_dim = torch.as_tensor(SC.ZScaler().fit(ex[fit_rows]).transform(ex)), ex.shape[-1]
            message = {"att": "gat", "pair": "pair"}[cons["message"]]
        elif cons["form"] == "meta":
            mx, mw = C.meta_features(zones, hours, cons["lag_hours"], scramble)
            extra.update(meta_ei=torch.as_tensor(C.meta_graph(zones)), meta_has=torch.as_tensor(mx[:, 0, -1] > 0),
                         meta_x=torch.as_tensor(SC.ZScaler().fit(mx[fit_rows]).transform(mx)), meta_w=torch.as_tensor(mw))
            meta, meta_dim = cons["message"], mx.shape[-1]
        else:
            st = C.node_store(zones, hours, cons["lag_hours"], scramble)
            extra.update(c_row=torch.as_tensor(st["row"]), c_x=torch.as_tensor(st["x"]), c_p=torch.as_tensor(st["p"]),
                         c_n=torch.as_tensor(st["n"]), c_core=torch.as_tensor(st["core"]))
            nodes = {"c_dim": st["x"].shape[-1], "c_hidden": cons["c_hidden"], "c_heads": cons["c_heads"], "ptdf_min": C.PTDF_MIN}
        for sp in tens:
            tens[sp]["hidx"] = torch.as_tensor(hidx[sp])
        C.table.cache_clear()                                         # the table itself is no longer needed
    train_t = {k: torch.cat([tens[sp][k] for sp in fit_splits]) for k in tens[fit_splits[0]]}

    mix_cols: list[int] = []
    if cfg.get("hour_mixer", "none") == "bigru":
        mixer_inputs = cfg.get("mixer_inputs", "known")
        if mixer_inputs not in ("known", "all"):
            raise ValueError(f"unknown mixer_inputs {mixer_inputs!r}")
        readable = F.KNOWN_AT_CUTOFF + (F.ENGINEERED_AT_CUTOFF if mixer_inputs == "all" else [])
        mix_cols = [i for i, c in enumerate(fit_raw[fit_splits[0]]["xday_cols"]) if c in readable]
    elif cfg.get("hour_mixer", "none") != "none":
        raise ValueError(f"unknown hour_mixer {cfg['hour_mixer']!r}")

    model = ZoneGAT(n_hist=train_t["hist"].shape[-1], n_day=train_t["xday"].shape[-1], hidden=cfg.get("hidden", 64),
                    heads=cfg.get("heads", 4), layers=cfg.get("layers", 2), mlp_hidden=cfg.get("mlp_hidden", 128),
                    dropout=cfg.get("dropout", 0.1), use_zz=graph != "none", ffn_mult=cfg.get("ffn_mult", 2),
                    n_pe=extra["zone_pe"].shape[1] if "zone_pe" in extra else 0, mix_cols=mix_cols,
                    edge_dim=edge_dim, message=message, zone_head=cfg.get("zone_head", "none"), n_zones=len(zones),
                    meta=meta, meta_dim=meta_dim, nodes=nodes, post_mix=post_mixer == "bigru",
                    global_node=global_node == "mean", pe_flip=pe_signs == "random")
    bd = cfg.get("batch_days", 16)
    train_b = T.DayBatches(train_t, bd, shuffle=True, seed=cfg.get("seed", 0))
    val_b = T.DayBatches(tens["val"], bd, shuffle=False) if "val" in tens else None
    init_from = cfg.get("init_from")
    if init_from:                       # the best-validation weights of an earlier run instead of a new fit
        model.load_state_dict(torch.load(T.run_dir(init_from) / "model.pt", map_location="cpu"))
        info = {"epochs": 0, "init_from": init_from}
        print(f"  weights of runs/{init_from}/model.pt, no fit", flush=True)
    else:
        info = T.fit(model, train_b, val_b, cfg, extra, T.run_dir(cfg.get("name", "gat")))
    info.update(n_params=sum(p.numel() for p in model.parameters()), graph=graph, **graph_info,
                zone_pe=cfg.get("zone_pe", 0), time_encoding=cfg.get("time_encoding", "raw"),
                hour_mixer=cfg.get("hour_mixer", "none"), history_window=cfg.get("history_window", 168),
                edge_feats=edge_feats, message=message, edge_capacity=capacity,
                feature_set=cfg.get("feature_set", "own"), mixer_inputs=cfg.get("mixer_inputs", "known"),
                mixer_columns=len(mix_cols), heads=cfg.get("heads", 4), zone_head=cfg.get("zone_head", "none"),
                constraints=cons, layers=cfg.get("layers", 2), post_mixer=post_mixer, global_node=global_node,
                pe_signs=pe_signs)
    run.info = info  # type: ignore[attr-defined]

    out = {}
    for sp, r in ev_raw.items():
        pred = T.predict(model, T.DayBatches(tens[sp], bd, shuffle=False), extra, cfg.get("device"))
        pred = pred.swapaxes(0, 1).reshape(len(r["s"]), S.H)
        out[sp] = SC.residual_to_price(pred, r["base"]).astype("float32")
    if init_from:                       # the loaded model must forecast what the run it comes from forecast
        info["init_check"] = {}
        for sp, yhat in out.items():
            f = T.run_dir(init_from) / f"pred_{sp}.npy"
            if f.exists():
                m = ev_raw[sp]["s"].mask
                info["init_check"][sp] = float(np.abs(np.load(f)[m] - yhat[m]).max())
                print(f"  {sp}: largest difference from the forecasts of {init_from}: {info['init_check'][sp]:.4f} EUR/MWh", flush=True)
    roll_cfg = R.config(cfg)
    if roll_cfg is not None:
        out = _rolled(model, cfg, roll_cfg, fit_splits, eval_splits, {**fit_raw, **ev_raw}, tens, out, extra, bd, info)
    return out


def _rolled(model: nn.Module, cfg: dict, r: dict, fit_splits: list[str], eval_splits: list[str], raws: dict[str, dict],
            tens: dict[str, dict], static: dict[str, np.ndarray], extra: dict, bd: int, info: dict) -> dict[str, np.ndarray]:
    """Monthly fine-tuning over the eval splits (epgnn.rolling). Returns the rolling forecasts per split; the
    forecasts of the initial fit are saved as pred_<split>_static.npy and scored in info["static_metrics"]."""
    def split_days(sp: str) -> list[str]:          # the day order of the split's day-major tensors
        s = raws[sp]["s"]
        return [str(d) for d in s.day[:len(s) // tens[sp]["hist"].shape[1]]]
    order = sorted(dict.fromkeys(fit_splits + eval_splits), key=lambda sp: split_days(sp)[0])
    days = [d for sp in order for d in split_days(sp)]
    if any(a >= b for a, b in zip(days, days[1:])):
        raise ValueError("rolling needs fit and eval splits that do not overlap")
    pos = {d: i for i, d in enumerate(days)}
    where = {sp: np.array([pos[d] for d in split_days(sp)]) for sp in order}
    last_fit = max(int(where[sp].max()) for sp in fit_splits)
    eval_idx = np.concatenate([where[sp] for sp in eval_splits])
    if eval_idx.min() <= last_fit:
        raise ValueError("rolling needs eval splits that start after the last fit day")
    all_t = {k: torch.cat([tens[sp][k] for sp in order]) for k in tens[order[0]]}
    pred, log = R.roll(model, all_t, days, eval_idx, last_fit, r, cfg, extra, bd)
    out = {}
    for sp in eval_splits:
        p = pred[where[sp]].swapaxes(0, 1).reshape(len(raws[sp]["s"]), S.H)
        out[sp] = SC.residual_to_price(p, raws[sp]["base"]).astype("float32")
    info["rolling"] = {**r, "months": log}
    info["static_metrics"] = {}
    rdir = T.run_dir(cfg.get("name", "gat"))
    rdir.mkdir(parents=True, exist_ok=True)
    for sp, yhat in static.items():
        np.save(rdir / f"pred_{sp}_static.npy", yhat)
        info["static_metrics"][sp] = metrics.score(raws[sp]["s"], yhat, persistence.predict(raws[sp]["s"]))
        print(f"  static {sp}: mae={info['static_metrics'][sp]['all']['mae']:.2f}", flush=True)
    torch.save(model.state_dict(), rdir / "model_rolled.pt")
    return out
