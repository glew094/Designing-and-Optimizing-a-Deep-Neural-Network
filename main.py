# =====================================================================
# MAIN PROGRAM
# Your code starts here. This is the file that will be run.
# =====================================================================

import argparse
import os
import random
import shutil

import numpy as np
import pandas as pd
import torch

import src.functions as sf  # This allows you to access functions from functions.py using sf.function_name()
import src.constants as c
from src.constants import *  # This imports all constants from constants.py.


def main(mode=None, figures_only=False, fresh=False):
    mode = mode or c.RUN_MODE
    cfg = c.SETTINGS[mode]
    # Dev and full results go to separate folders so they never get mixed up
    tables_dir = os.path.join(c.TABLES_DIR, mode)
    figures_dir = os.path.join(c.FIGURES_DIR, mode)

    # Set random seeds for reproducibility
    random.seed(c.RANDOM_STATE)
    np.random.seed(c.RANDOM_STATE)
    torch.manual_seed(c.RANDOM_STATE)

    if figures_only:
        sf.make_all_figures(tables_dir, figures_dir)
        print(f"Figures redrawn from tables in {tables_dir}")
        sf.print_summary(tables_dir)
        return

    if fresh:  # start from scratch so every number comes from one consistent run
        for d in (tables_dir, figures_dir):
            shutil.rmtree(d, ignore_errors=True)

    # 1. Data ---------------------------------------------------------------
    df = sf.load_initial_conditions()
    x, y = sf.prepare_xy(df, cfg["subset_frac"])
    x_train, x_test, y_train, y_test = sf.split_train_test(x, y)
    print(f"[{mode}] samples: {len(x)} (train {len(x_train)}, test {len(x_test)}), "
          f"features: {x.shape[1]}, targets: {y.shape[1]}")
    search_csv = os.path.join(tables_dir, "hyperparameter_search.csv")

    # 2. Stage 1: random search, few epochs, k-fold CV on the TRAIN set ------
    configs = sf.sample_configs(c.SEARCH_SPACES[mode], cfg["n_iter"])
    stage1 = sf.run_search(configs, x_train, y_train, stage=1,
                           n_splits=cfg["n_splits_s1"], epochs=cfg["epochs_s1"],
                           csv_path=search_csv)

    # 3. Stage 2: re-evaluate the top-k configs with more epochs and folds ---
    top = sf.select_top(stage1, cfg["top_k"])
    stage2 = sf.run_search(top, x_train, y_train, stage=2,
                           n_splits=cfg["n_splits_s2"], epochs=cfg["epochs_s2"],
                           csv_path=search_csv)
    best_params = sf.select_top(stage2, 1)[0]
    print("Best hyperparameters:", best_params)

    # 4. Final model on the full train set, scored once on the test set -----
    model, metrics = sf.final_fit_and_evaluate(best_params, x_train, y_train,
                                               x_test, y_test,
                                               cfg["epochs_final"], tables_dir)
    sf.save_table(pd.read_csv(search_csv).sort_values("cv_nrmse_mean"),
                  "hyperparameter_search_sorted", tables_dir)
    sf.save_search_space_table(c.SEARCH_SPACES[mode], cfg, tables_dir)
    sf.save_search_marginals(tables_dir)

    # 5. 4-fold CV of the optimal network (mean/std + loss curves per fold) --
    sf.cv_optimal(best_params, x_train, y_train, c.N_FOLDS_OPTIMAL,
                  cfg["epochs_final"], tables_dir)

    # 6. One-hyperparameter-at-a-time study, 3-fold CV ----------------------
    sf.run_sensitivity(best_params, x_train, y_train, c.N_FOLDS_SENSITIVITY,
                       cfg["epochs_final"], tables_dir)

    # 7. Polynomial regression baseline + comparison ------------------------
    sf.run_polynomial(x_train, y_train, x_test, y_test, c.POLY_GRIDS[mode],
                      c.N_FOLDS_OPTIMAL, tables_dir)
    sf.build_model_comparison(tables_dir)

    # 8. Figures (from the saved tables) ------------------------------------
    sf.make_all_figures(tables_dir, figures_dir)
    sf.print_summary(tables_dir)

    # 9. The 3 predicted rates for the conditions listed in constants.py ----
    sf.predict_new_conditions(model, c.NEW_CONDITIONS, tables_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=list(c.SETTINGS), default=None)
    parser.add_argument("--figures-only", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    main(args.mode, args.figures_only, args.fresh)