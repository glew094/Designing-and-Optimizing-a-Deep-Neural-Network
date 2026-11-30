| hyperparameter | n_levels | values |
|---|---|---|
| hidden_layers | 8 | (16, 16), (32, 32), (64, 64), (32, 16, 8), (64, 32, 16), (128, 64, 32), (64, 64, 64), (128, 128, 128) |
| activation | 4 | relu, leakyrelu, tanh, sigmoid |
| learning_rate | 5 | 0.0001, 0.0003, 0.001, 0.003, 0.01 |
| batch_size | 4 | 16, 32, 64, 128 |
| weight_decay | 5 | 0.0, 0.0001, 0.001, 0.01, 0.1 |
| TOTAL GRID SIZE | 3200 | 8 x 4 x 5 x 4 x 5 |
| STAGE 1 SETS SEARCHED (random sample) | 60 | 1.9% of the grid |
| STAGE 2 SETS RE-EVALUATED (top-k) | 5 |  |
| TOTAL SETS EVALUATED | 65 |  |
