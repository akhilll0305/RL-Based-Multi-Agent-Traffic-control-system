"""Validation error of the 8-channel LSTM forecaster per training seed (Section 4.3).

Reads each seed's lstm_training_history.csv and takes the epoch with the lowest validation MSE (the saved
checkpoint). Values are vehicle counts (collect_data.py stores expm1 of the log1p features; train_lstm.py does
not rescale), averaged over all 8 channels and all one-step forecasts of the held-out clean episodes.
Run from the repository root: python tools/paper_figs/lstm_error.py
"""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).parent))
from paths import OUT, TEX  # noqa: E402,F401
import numpy as np
import pandas as pd

ROOT = 'outputs/results/main_turn18_dynamic/security_full'
rows = []
for seed in [42, 1042, 2042, 3042, 4042]:
    h = pd.read_csv(f"{ROOT}{'' if seed == 42 else f'_s{seed}'}/lstm_training_history.csv")
    b = h.loc[h.val_mse.idxmin()]
    rows.append(dict(seed=seed, epoch=int(b.epoch), val_mae_veh=b.val_mae, val_rmse_veh=float(np.sqrt(b.val_mse))))
d = pd.DataFrame(rows)
d.to_csv(OUT / 'lstm_error.csv', index=False)
print(d.to_string(index=False))
print(f"MAE {d.val_mae_veh.mean():.2f} ± {d.val_mae_veh.std(ddof=1):.2f} veh, "
      f"RMSE {d.val_rmse_veh.mean():.2f} ± {d.val_rmse_veh.std(ddof=1):.2f} veh")
