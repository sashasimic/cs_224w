"""Training of the two neural networks (ZoneGAT and baseline_gru_mlp).

loss      L1 error on the target, plus the error of the price differences between linked zones
loop      batches of days, training with early stopping on the validation loss, and forecasting
rolling   monthly fine-tuning over the evaluation period (config key rolling)
"""
