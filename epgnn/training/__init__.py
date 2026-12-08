"""Training of the torch models (gru_mlp, gat).

loss      masked L1 on the residual target plus the spread term over interconnected zone pairs
loop      day batches, the fit with early stopping on the validation loss, prediction
rolling   monthly fine-tuning over the evaluation period (config key rolling of the gat model)
"""
