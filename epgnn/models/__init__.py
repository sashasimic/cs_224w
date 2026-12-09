"""The models. Each module has the same two parts, one for each step after loading the data:

  step 2 (epgnn.prepare)  PREPARE_FAMILY, PREPARE_KEYS and prepare(cfg, samples): the arrays the model reads
                          for one split; the torch models also have prepare_scaling(fit_parts)
  step 3 (epgnn.run)      run(cfg, data) -> ({split: prices in EUR/MWh, shaped like Samples.y (n, H)}, info)

persistence  baseline_persistence                         the price one week earlier
xgb          baseline_xgb_zone, baseline_xgb_neighbours  gradient-boosted trees per zone, without and with the
                                                          neighbours' inputs
gru_mlp      baseline_gru_mlp                             GRU + MLP per zone, no graph
gat          ZoneGAT (zonegat_*) and baseline_gat         GRU + GATv2 on the zone graph; the best model is one of its
                                                          configurations
encoders     the GRU history encoder of gru_mlp and gat
"""
