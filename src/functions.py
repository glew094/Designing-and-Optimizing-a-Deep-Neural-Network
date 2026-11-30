# FUNCTIONS
# Define reusable helper functions in this file.

import ast
import gc
import itertools
import math
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

import src.constants as c
from src.classes import FullyConnectedNeuralNetwork

try:
    import torch
except ImportError:  # only needed to free GPU memory between models
    torch = None

plt.rcParams.update({"font.size": c.FONT_SIZE})

SHORT = list(c.TARGET_SHORT.values())  # ["SGR", "SDR", "SPR"]
UNITS = {t: t.split(" [")[-1][:-1] for t in c.TARGETS}


# ============================================================================
# 1. Data loading and splitting
# ============================================================================
def load_initial_conditions():
    """Load the 7-factor cell growth dataset and drop incomplete rows."""
    df = pd.read_csv(c.INITIAL_CONDITIONS_FILE)
    missing = [col for col in c.FEATURES + c.TARGETS if col not in df.columns]
    if missing:
        raise KeyError(f"Columns not found in dataset: {missing}\n"
                       f"Available columns: {list(df.columns)}")
    return df.dropna(subset=c.FEATURES + c.TARGETS).reset_index(drop=True)


def prepare_xy(df, subset_frac=1.0, seed=c.RANDOM_STATE):
    """Return x (n, 7) and y (n, 3) arrays, optionally using a random subset."""
    if subset_frac < 1.0:
        df = df.sample(frac=subset_frac, random_state=seed)
    return df[c.FEATURES].to_numpy(float), df[c.TARGETS].to_numpy(float)


def split_train_test(x, y, test_frac=c.TEST_FRAC, seed=c.RANDOM_STATE):
    return train_test_split(x, y, test_size=test_frac, random_state=seed)


# ============================================================================
# 2. Metrics (Unit 6: RMSE normalized to the interquartile range)
# ============================================================================
def rmse_per_target(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2, axis=0))


def nrmse_per_target(y_true, y_pred):
    """NRMSE_j = RMSE_j / IQR_j, with IQR = P75 - P25 of the true values."""
    iqr = np.percentile(y_true, 75, axis=0) - np.percentile(y_true, 25, axis=0)
    return rmse_per_target(y_true, y_pred) / np.maximum(iqr, 1e-12)


def _std(a, axis=0):
    """Sample standard deviation across folds (ddof = 1)."""
    return np.std(a, axis=axis, ddof=1) if a.shape[axis] > 1 else np.zeros(
        np.delete(a.shape, axis))


def n_parameters(hidden_layers, n_in=len(c.FEATURES), n_out=len(c.TARGETS)):
    """Number of trainable parameters of the fully connected network."""
    sizes = [n_in, *hidden_layers, n_out]
    return int(sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:])))


# ============================================================================
# 2b. Progress reporting
# ============================================================================
def progress_bar(c_iter, n_iters, t_start, prefix="", width=30):
    """Print a progress line with elapsed time and a rough ETA."""
    frac = c_iter / n_iters
    done = int(width * frac)
    elapsed = time.time() - t_start
    eta = elapsed / frac - elapsed if frac > 0 else 0
    fmt = lambda t: time.strftime("%H:%M:%S", time.gmtime(t))
    print(f"{prefix} [{'#' * done}{'-' * (width - done)}] {c_iter}/{n_iters} "
          f"({frac:.0%}) elapsed {fmt(elapsed)} ETA {fmt(eta)}")


# ============================================================================
# 3. Tables
# ============================================================================
def df_to_markdown(df):
    """Minimal DataFrame -> Markdown (avoids needing the 'tabulate' package)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        cells = [f"{v:.4g}" if isinstance(v, (float, np.floating)) else str(v)
                 for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def save_table(df, name, tables_dir):
    """Save a table as CSV (for plotting later) and Markdown (for reports)."""
    os.makedirs(tables_dir, exist_ok=True)
    df.to_csv(os.path.join(tables_dir, f"{name}.csv"), index=False)
    with open(os.path.join(tables_dir, f"{name}.md"), "w", encoding="utf-8") as f:
        f.write(df_to_markdown(df))


def read_table(tables_dir, name):
    return pd.read_csv(os.path.join(tables_dir, f"{name}.csv"))


def table_exists(tables_dir, name):
    return os.path.exists(os.path.join(tables_dir, f"{name}.csv"))


# ============================================================================
# 4. Cross-validation and hyperparameter search
# ============================================================================
def sample_configs(space, n_iter, seed=c.RANDOM_STATE):
    """Random sample (without replacement) of the full hyperparameter grid."""
    keys = list(space.keys())
    grid = [dict(zip(keys, values)) for values in itertools.product(*space.values())]
    if n_iter >= len(grid):
        return grid
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(grid), size=n_iter, replace=False)
    return [grid[i] for i in idx]


def config_id(params):
    return "|".join(f"{k}={params[k]}" for k in c.HYPERPARAMETERS)


def row_to_params(row):
    """Convert a results-table row back into a hyperparameter dict."""
    return dict(hidden_layers=ast.literal_eval(str(row["hidden_layers"])),
                activation=str(row["activation"]),
                learning_rate=float(row["learning_rate"]),
                batch_size=int(row["batch_size"]),
                weight_decay=float(row["weight_decay"]))


def _run_fold(params, x, y, train_idx, valid_idx, epochs, seed):
    model = FullyConnectedNeuralNetwork(**params, epochs=epochs,
                                        valid_frac=c.VALID_FRAC,
                                        random_state=seed)
    t0 = time.time()
    model.fit(x[train_idx], y[train_idx])
    fit_time = time.time() - t0
    y_true, y_pred = y[valid_idx], model.predict(x[valid_idx])
    return {"rmse": rmse_per_target(y_true, y_pred),
            "nrmse": nrmse_per_target(y_true, y_pred),
            "history": model.history_, "best_epoch": model.best_epoch_,
            "fit_time": fit_time}


def cross_validate_folds(params, x, y, n_splits, epochs, seed=c.RANDOM_STATE,
                         n_jobs=c.N_JOBS):
    """k-fold CV. Returns one result dict per fold (errors + loss history)."""
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return Parallel(n_jobs=n_jobs)(
        delayed(_run_fold)(params, x, y, tr, va, epochs, seed)
        for tr, va in kfold.split(x))


def summarize_folds(folds):
    """Mean / std across folds of RMSE and NRMSE, per target and overall."""
    nr = np.array([f["nrmse"] for f in folds])  # (folds, targets)
    rm = np.array([f["rmse"] for f in folds])
    overall = nr.mean(axis=1)  # mean over targets, per fold
    out = {"cv_nrmse_mean": overall.mean(),
           "cv_nrmse_std": float(_std(overall[:, None])[0])}
    nr_sd, rm_sd = _std(nr), _std(rm)
    for j, s in enumerate(SHORT):
        out[f"cv_nrmse_{s}"] = nr[:, j].mean()
        out[f"cv_nrmse_{s}_std"] = nr_sd[j]
        out[f"cv_rmse_{s}"] = rm[:, j].mean()
        out[f"cv_rmse_{s}_std"] = rm_sd[j]
    out["best_epoch_mean"] = float(np.mean([f["best_epoch"] for f in folds]))
    out["fit_time_s"] = float(np.mean([f["fit_time"] for f in folds]))
    return out


def cross_validate(params, x, y, n_splits, epochs, seed=c.RANDOM_STATE,
                   n_jobs=c.N_JOBS):
    return summarize_folds(cross_validate_folds(params, x, y, n_splits, epochs,
                                                seed, n_jobs))


def run_search(configs, x, y, stage, n_splits, epochs, csv_path,
               seed=c.RANDOM_STATE, n_jobs=c.N_JOBS):
    """
    Evaluate each config with CV and append the result to csv_path right away.
    Already-evaluated configs (same stage, epochs, folds) are skipped, so an
    interrupted search can simply be re-run.
    """
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    done = pd.read_csv(csv_path) if os.path.exists(csv_path) else pd.DataFrame()
    rows = done.to_dict("records")
    finished = {(r["config_id"], r["stage"], r["epochs"], r["n_splits"])
                for r in rows}

    t_start = time.time()
    for i, params in enumerate(configs, start=1):
        cid = config_id(params)
        if (cid, stage, epochs, n_splits) in finished:
            continue
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
        t0 = time.time()
        res = cross_validate(params, x, y, n_splits, epochs, seed, n_jobs)
        row = {"config_id": cid, "stage": stage, "epochs": epochs,
               "n_splits": n_splits,
               **{k: str(v) if k == "hidden_layers" else v
                  for k, v in params.items()},
               "n_parameters": n_parameters(params["hidden_layers"]),
               **res, "time_s": time.time() - t0}
        rows.append(row)
        pd.DataFrame(rows).to_csv(csv_path, index=False)  # save progress
        print(f"[stage {stage}] {i}/{len(configs)}  "
              f"NRMSE={res['cv_nrmse_mean']:.3f} ± {res['cv_nrmse_std']:.3f}  "
              f"({row['time_s']:.0f} s)  {cid}")
        progress_bar(i, len(configs), t_start, prefix=f"Stage {stage}")

    table = pd.DataFrame(rows)
    return table[(table["stage"] == stage) & (table["epochs"] == epochs)
                 & (table["n_splits"] == n_splits)]


def select_top(table, k):
    """Return the k best configs (lowest CV NRMSE) as a list of param dicts."""
    best = table.sort_values("cv_nrmse_mean").head(k)
    return [row_to_params(r) for _, r in best.iterrows()]


def save_search_space_table(space, cfg, tables_dir):
    """Search space + how many sets were searched (evidence for the README)."""
    rows = [{"hyperparameter": k, "n_levels": len(v),
             "values": ", ".join(map(str, v))} for k, v in space.items()]
    grid_size = int(np.prod([len(v) for v in space.values()]))
    n1 = min(cfg["n_iter"], grid_size)
    rows += [{"hyperparameter": "TOTAL GRID SIZE", "n_levels": grid_size,
              "values": " x ".join(str(len(v)) for v in space.values())},
             {"hyperparameter": "STAGE 1 SETS SEARCHED (random sample)",
              "n_levels": n1, "values": f"{n1 / grid_size:.1%} of the grid"},
             {"hyperparameter": "STAGE 2 SETS RE-EVALUATED (top-k)",
              "n_levels": min(cfg["top_k"], n1), "values": ""},
             {"hyperparameter": "TOTAL SETS EVALUATED",
              "n_levels": n1 + min(cfg["top_k"], n1), "values": ""}]
    save_table(pd.DataFrame(rows), "search_space", tables_dir)


def save_search_marginals(tables_dir):
    """Stage-1 CV error grouped by each hyperparameter value."""
    df = read_table(tables_dir, "hyperparameter_search")
    df = df[df["stage"] == 1]
    rows = []
    for hp in c.HYPERPARAMETERS:
        for value, g in df.groupby(hp):
            rows.append({"hyperparameter": hp, "value": str(value),
                         "n_sets": len(g),
                         "cv_nrmse_mean_of_sets": g["cv_nrmse_mean"].mean(),
                         "cv_nrmse_best_of_sets": g["cv_nrmse_mean"].min()})
    save_table(pd.DataFrame(rows), "search_marginals", tables_dir)


# ============================================================================
# 5. Final model: fit, save, evaluate on the held-out test set
# ============================================================================
def final_fit_and_evaluate(params, x_train, y_train, x_test, y_test, epochs,
                           tables_dir, seed=c.RANDOM_STATE):
    model = FullyConnectedNeuralNetwork(**params, epochs=epochs,
                                        valid_frac=c.VALID_FRAC,
                                        random_state=seed)
    t0 = time.time()
    model.fit(x_train, y_train)
    fit_time = time.time() - t0
    y_pred = model.predict(x_test)

    # Metrics table (one row per target + overall)
    nrmse = nrmse_per_target(y_test, y_pred)
    rmse = rmse_per_target(y_test, y_pred)
    rows = []
    for j, t in enumerate(c.TARGETS):
        rows.append({"target": t, "units": UNITS[t], "RMSE": float(rmse[j]),
                     "NRMSE": float(nrmse[j]),
                     "R2": float(r2_score(y_test[:, j], y_pred[:, j]))})
    rows.append({"target": "Overall (mean)", "units": "-", "RMSE": np.nan,
                 "NRMSE": float(nrmse.mean()),
                 "R2": float(np.mean([r["R2"] for r in rows]))})
    metrics = pd.DataFrame(rows)
    save_table(metrics, "test_metrics", tables_dir)

    # Predictions table (inputs + measured + predicted; parity plots read it)
    pred = pd.DataFrame(x_test, columns=c.FEATURES)
    for j, t in enumerate(c.TARGETS):
        pred[f"true_{c.TARGET_SHORT[t]}"] = y_test[:, j]
    for j, t in enumerate(c.TARGETS):
        pred[f"pred_{c.TARGET_SHORT[t]}"] = y_pred[:, j]
    save_table(pred, "test_predictions", tables_dir)

    # Learning curve + best hyperparameters
    save_table(pd.DataFrame(model.history_), "learning_curve", tables_dir)
    best = {k: str(v) if k == "hidden_layers" else v for k, v in params.items()}
    best.update(epochs=epochs, best_epoch=model.best_epoch_,
                n_parameters=count_parameters(model), fit_time_s=fit_time)
    save_table(pd.DataFrame([best]), "best_hyperparameters", tables_dir)
    return model, metrics


def predict_rates(model, conditions):
    """
    THE DELIVERABLE: from the 7 process conditions, return the 3 predicted
    rates. `conditions` is a DataFrame with the 7 feature columns (any extra
    columns are ignored). Returns the conditions + the 3 predicted rates.
    """
    missing = [col for col in c.FEATURES if col not in conditions.columns]
    if missing:
        raise KeyError(f"Missing input columns: {missing}")
    y = model.predict(conditions[c.FEATURES].to_numpy(float))
    out = conditions[c.FEATURES].copy()
    for j, t in enumerate(c.TARGETS):
        out[t] = y[:, j]
    return out


def predict_new_conditions(model, conditions, tables_dir):
    """Predict the 3 rates for new conditions, print them and save a table."""
    result = predict_rates(model, pd.DataFrame(conditions))
    save_table(result, "predicted_rates", tables_dir)
    print("\n=== Predicted rates for the conditions in constants.NEW_CONDITIONS ===")
    for _, row in result.iterrows():
        print("Conditions:")
        for col in c.FEATURES:
            print(f"  {col:<45s} {row[col]:g}")
        print("Predicted rates:")
        for t in c.TARGETS:
            print(f"  {t:<45s} {row[t]:.4g}")
    return result


def count_parameters(model):
    return int(sum(p.numel() for p in model.model.parameters()))


# ============================================================================
# 5a. 4-fold CV of the optimal network (+ loss history of every fold)
# ============================================================================
def cv_optimal(params, x, y, n_splits, epochs, tables_dir, seed=c.RANDOM_STATE,
               n_jobs=c.N_JOBS):
    cid = config_id(params)
    if table_exists(tables_dir, "cv_optimal_folds"):
        old = read_table(tables_dir, "cv_optimal_folds")
        if (old["config_id"] == cid).all() and (old["epochs"] == epochs).all() \
                and old["fold"].nunique() == n_splits:
            print("cv_optimal: using saved table (use --fresh to recompute)")
            return read_table(tables_dir, "cv_optimal_summary")

    folds = cross_validate_folds(params, x, y, n_splits, epochs, seed, n_jobs)
    rows_fold, rows_hist = [], []
    for k, f in enumerate(folds, start=1):
        for j, t in enumerate(c.TARGETS):
            rows_fold.append({"config_id": cid, "fold": k, "target": t,
                              "units": UNITS[t], "RMSE": f["rmse"][j],
                              "NRMSE": f["nrmse"][j], "epochs": epochs,
                              "best_epoch": f["best_epoch"],
                              "fit_time_s": f["fit_time"]})
        rows_hist += [{"fold": k, **h} for h in f["history"]]
    folds_df = pd.DataFrame(rows_fold)
    save_table(folds_df, "cv_optimal_folds", tables_dir)
    save_table(pd.DataFrame(rows_hist), "cv_optimal_history", tables_dir)

    # Mean and standard deviation (sample std, ddof = 1) across the folds
    rows = []
    for t in c.TARGETS:
        g = folds_df[folds_df["target"] == t]
        rows.append({"target": t, "units": UNITS[t],
                     "RMSE_mean": g["RMSE"].mean(),
                     "RMSE_std": g["RMSE"].std(ddof=1),
                     "NRMSE_mean": g["NRMSE"].mean(),
                     "NRMSE_std": g["NRMSE"].std(ddof=1)})
    per_fold = folds_df.groupby("fold")["NRMSE"].mean()
    rows.append({"target": "Overall (mean of targets)", "units": "-",
                 "RMSE_mean": np.nan, "RMSE_std": np.nan,
                 "NRMSE_mean": per_fold.mean(), "NRMSE_std": per_fold.std(ddof=1)})
    summary = pd.DataFrame(rows)
    save_table(summary, "cv_optimal_summary", tables_dir)

    # Did training finish inside the epochs used? (best epoch near the end of
    # the run means the loss was still improving -> increase the epochs)
    be = folds_df.groupby("fold")["best_epoch"].first()
    late = be[be > 0.9 * epochs]
    if len(late):
        print(f"WARNING: best epoch is in the last 10% of {epochs} epochs for "
              f"fold(s) {list(late.index)} -> increase the number of epochs.")
    else:
        print(f"Best epochs per fold: {be.tolist()} (of {epochs}): training "
              f"completed within the epochs used.")
    return summary


# ============================================================================
# 5b. One-hyperparameter-at-a-time study around the optimum
# ============================================================================
def _window(ladder, value, n_each=2):
    """5 consecutive ladder values containing `value` (2 lower + 2 greater)."""
    n = 2 * n_each + 1
    i = ladder.index(value)
    lo = max(0, min(i - n_each, len(ladder) - n))
    return ladder[lo:lo + n]


def sensitivity_candidates(best):
    """List of (hyperparameter, value, role) to compare with the optimum."""
    out = []
    # Architectures ordered by complexity (number of trainable parameters)
    archs = set(tuple(a) for a in c.SEARCH_SPACES["full"]["hidden_layers"])
    archs |= set(c.ARCH_EXTRAS) | {tuple(best["hidden_layers"])}
    ladder = sorted(archs, key=lambda a: (n_parameters(a), a))
    opt = tuple(best["hidden_layers"])
    for a in _window(ladder, opt):
        role = ("optimal" if a == opt else "less complex"
                if n_parameters(a) < n_parameters(opt) else "more complex")
        out.append(("hidden_layers", a, role))
    for act in c.ACTIVATIONS:
        out.append(("activation", act, "optimal" if act == best["activation"]
                    else "alternative"))
    for hp, ladder in c.SENSITIVITY_LADDERS.items():
        ladder = sorted(set(ladder) | {best[hp]})
        for v in _window(ladder, best[hp]):
            out.append((hp, v, "optimal" if v == best[hp]
                        else "lower" if v < best[hp] else "greater"))
    return out


def run_sensitivity(best, x, y, n_splits, epochs, tables_dir,
                    seed=c.RANDOM_STATE, n_jobs=c.N_JOBS):
    """Vary ONE hyperparameter at a time; all others stay at the optimum."""
    cid = config_id(best)
    name = "sensitivity_results"
    done = read_table(tables_dir, name).to_dict("records") \
        if table_exists(tables_dir, name) else []
    done = [r for r in done if r["baseline_id"] == cid and r["epochs"] == epochs
            and r["n_splits"] == n_splits]
    cache = {(r["hyperparameter"], str(r["value"])): r for r in done}
    by_config = {}  # the optimum appears in every group but is trained once

    cands = sensitivity_candidates(best)
    t_start = time.time()
    rows = []
    for i, (hp, value, role) in enumerate(cands, start=1):
        key = (hp, str(value))
        if key in cache:
            rows.append(cache[key])
            continue
        params = {**best, hp: value}
        pid = config_id(params)
        if pid not in by_config:
            by_config[pid] = cross_validate(params, x, y, n_splits, epochs,
                                            seed, n_jobs)
        res = by_config[pid]
        rows.append({"baseline_id": cid, "hyperparameter": hp,
                     "value": str(value), "role": role, "epochs": epochs,
                     "n_splits": n_splits,
                     "n_parameters": n_parameters(params["hidden_layers"]),
                     **res})
        save_table(pd.DataFrame(rows), name, tables_dir)  # save progress
        print(f"[sensitivity] {hp} = {value} ({role}): "
              f"NRMSE={res['cv_nrmse_mean']:.3f} ± {res['cv_nrmse_std']:.3f}")
        progress_bar(i, len(cands), t_start, prefix="Sensitivity")
    save_table(pd.DataFrame(rows), name, tables_dir)
    return pd.DataFrame(rows)


# ============================================================================
# 5c. Polynomial regression baseline
# ============================================================================
def _poly_model(degree, alpha):
    return make_pipeline(StandardScaler(), PolynomialFeatures(degree),
                         Ridge(alpha=alpha))


def run_polynomial(x_train, y_train, x_test, y_test, grid, n_splits,
                   tables_dir, seed=c.RANDOM_STATE):
    """Grid search (degree, ridge alpha) with the SAME CV folds as the NN."""
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(kfold.split(x_train))
    rows = []
    t_grid = time.perf_counter()
    for degree, alpha in itertools.product(grid["degree"], grid["alpha"]):
        rm, nr, times = [], [], []
        for tr, va in splits:
            model = _poly_model(degree, alpha)
            t0 = time.perf_counter()
            model.fit(x_train[tr], y_train[tr])
            times.append(time.perf_counter() - t0)
            pred = model.predict(x_train[va])
            rm.append(rmse_per_target(y_train[va], pred))
            nr.append(nrmse_per_target(y_train[va], pred))
        rm, nr = np.array(rm), np.array(nr)
        row = {"degree": degree, "alpha": alpha,
               "n_terms": int(model.named_steps["polynomialfeatures"]
                              .n_output_features_),
               "cv_nrmse_mean": nr.mean(axis=1).mean(),
               "cv_nrmse_std": float(_std(nr.mean(axis=1)[:, None])[0]),
               "fit_time_s": float(np.mean(times))}
        for j, s in enumerate(SHORT):
            row[f"cv_nrmse_{s}"], row[f"cv_nrmse_{s}_std"] = nr[:, j].mean(), _std(nr)[j]
            row[f"cv_rmse_{s}"], row[f"cv_rmse_{s}_std"] = rm[:, j].mean(), _std(rm)[j]
        rows.append(row)
    tuning_time = time.perf_counter() - t_grid
    search = pd.DataFrame(rows)
    save_table(search, "poly_search", tables_dir)

    best = search.sort_values("cv_nrmse_mean").iloc[0]
    model = _poly_model(int(best["degree"]), float(best["alpha"]))
    t0 = time.perf_counter()
    model.fit(x_train, y_train)
    fit_time = time.perf_counter() - t0
    pred = model.predict(x_test)
    rm, nr = rmse_per_target(y_test, pred), nrmse_per_target(y_test, pred)
    out = []
    for j, t in enumerate(c.TARGETS):
        s = c.TARGET_SHORT[t]
        out.append({"target": t, "units": UNITS[t], "degree": int(best["degree"]),
                    "alpha": best["alpha"], "n_terms": best["n_terms"],
                    "CV_RMSE_mean": best[f"cv_rmse_{s}"],
                    "CV_RMSE_std": best[f"cv_rmse_{s}_std"],
                    "CV_NRMSE_mean": best[f"cv_nrmse_{s}"],
                    "CV_NRMSE_std": best[f"cv_nrmse_{s}_std"],
                    "Test_RMSE": rm[j], "Test_NRMSE": nr[j]})
    save_table(pd.DataFrame(out), "poly_best", tables_dir)
    save_table(pd.DataFrame([{"tuning_time_s": tuning_time,
                              "n_models_trained": len(rows) * n_splits,
                              "final_fit_time_s": fit_time}]),
               "poly_timing", tables_dir)
    return pd.DataFrame(out)


def build_model_comparison(tables_dir):
    """Neural network vs polynomial regression: accuracy and training time."""
    nn_cv = read_table(tables_dir, "cv_optimal_summary")
    nn_test = read_table(tables_dir, "test_metrics")
    poly = read_table(tables_dir, "poly_best")
    rows = []
    for t in c.TARGETS:
        a = nn_cv[nn_cv["target"] == t].iloc[0]
        b = nn_test[nn_test["target"] == t].iloc[0]
        p = poly[poly["target"] == t].iloc[0]
        rows.append({"target": t, "units": UNITS[t], "model": "Neural network",
                     "CV_RMSE_mean": a["RMSE_mean"], "CV_RMSE_std": a["RMSE_std"],
                     "CV_NRMSE_mean": a["NRMSE_mean"], "CV_NRMSE_std": a["NRMSE_std"],
                     "Test_RMSE": b["RMSE"], "Test_NRMSE": b["NRMSE"]})
        rows.append({"target": t, "units": UNITS[t], "model": "Polynomial (ridge)",
                     **{k: p[k] for k in ["CV_RMSE_mean", "CV_RMSE_std",
                                          "CV_NRMSE_mean", "CV_NRMSE_std",
                                          "Test_RMSE", "Test_NRMSE"]}})
    save_table(pd.DataFrame(rows), "model_comparison", tables_dir)

    search = read_table(tables_dir, "hyperparameter_search")
    best = read_table(tables_dir, "best_hyperparameters").iloc[0]
    pt = read_table(tables_dir, "poly_timing").iloc[0]
    timing = pd.DataFrame([
        {"model": "Neural network", "tuning_time_s": search["time_s"].sum(),
         "n_models_trained": int(search["n_splits"].sum()),
         "final_fit_time_s": best["fit_time_s"]},
        {"model": "Polynomial (ridge)", "tuning_time_s": pt["tuning_time_s"],
         "n_models_trained": int(pt["n_models_trained"]),
         "final_fit_time_s": pt["final_fit_time_s"]}])
    save_table(timing, "model_timing", tables_dir)


# ============================================================================
# 5d. Readable summary of the saved tables (no retraining needed)
# ============================================================================
def print_summary(tables_dir, n_top=5, n_pred=10):
    read = lambda name: read_table(tables_dir, name)
    pd.set_option("display.width", 250, "display.max_columns", 50,
                  "display.float_format", lambda v: f"{v:.4g}")

    print("\n=== Best hyperparameters (final model) ===")
    print(read("best_hyperparameters").T.to_string(header=False))

    search = read("hyperparameter_search")
    cols = c.HYPERPARAMETERS + ["epochs", "n_splits", "cv_nrmse_mean",
                                "cv_nrmse_std"] + [f"cv_nrmse_{v}" for v in SHORT]
    for stage, label in ((2, "finalists re-evaluated with more epochs/folds"),
                         (1, "broad random search")):
        sub = search[search["stage"] == stage].sort_values("cv_nrmse_mean")
        print(f"\n=== Stage {stage} ({label}): best {min(n_top, len(sub))} "
              f"of {len(sub)} configurations ===")
        print(sub.head(n_top)[cols].to_string(index=False))

    print("\n=== Test-set performance (data never used for training/tuning) ===")
    print(read("test_metrics").to_string(index=False, na_rep="-"))

    for name, title in (("cv_optimal_summary", "CV of the optimal network (mean / std over folds)"),
                        ("sensitivity_results", "One-at-a-time hyperparameter study"),
                        ("model_comparison", "Neural network vs polynomial regression"),
                        ("model_timing", "Training time (seconds)")):
        if table_exists(tables_dir, name):
            df = read(name)
            keep = [k for k in df.columns if k not in ("baseline_id", "epochs") and
                    not (name == "sensitivity_results" and
                         (k.startswith("cv_rmse_") or k.endswith("_std")
                          and k != "cv_nrmse_std"))]
            print(f"\n=== {title} ===")
            print(df[keep].to_string(index=False, na_rep="-"))

    print(f"\n=== Predicted rates for the first {n_pred} test conditions "
          f"(measured value in brackets) ===")
    pred = read("test_predictions").head(n_pred)
    show = pred[c.FEATURES].copy()
    show.columns = ["T [C]", "pH", "GLC [mM]", "GLN [mM]", "LAC [mM]",
                    "AMM [mM]", "VCD [cells/mL]"]
    for t in c.TARGETS:
        s_ = c.TARGET_SHORT[t]
        show[f"{s_} [{UNITS[t]}]"] = [f"{p_:.4g} ({m_:.4g})" for p_, m_ in
                                      zip(pred[f"pred_{s_}"], pred[f"true_{s_}"])]
    print(show.to_string(index=False))
    print(f"\n(All {len(read('test_predictions'))} predictions: "
          f"{os.path.join(tables_dir, 'test_predictions.csv')})")


# ============================================================================
# 6. Figures (read ONLY from saved tables, so no retraining is needed)
# ============================================================================
def plot_hyperparameter_effects(tables_dir, figures_dir):
    df = read_table(tables_dir, "hyperparameter_search")
    df = df[df["stage"] == 1]
    fig, axes = plt.subplots(1, len(c.HYPERPARAMETERS), sharey=True, dpi=c.FIG_DPI,
                             figsize=(c.FIG_W_IN * 1.6, c.FIG_H_IN),
                             layout="constrained")
    for ax, hp in zip(np.atleast_1d(axes), c.HYPERPARAMETERS):
        groups = {str(k): g["cv_nrmse_mean"].to_numpy()
                  for k, g in df.groupby(hp)}
        labels = list(groups.keys())
        ax.boxplot([groups[k] for k in labels], tick_labels=labels)
        for i, k in enumerate(labels, start=1):  # raw points on top
            ax.scatter(np.full(len(groups[k]), i), groups[k], s=14, alpha=0.6)
        ax.set_xlabel(hp)
        ax.tick_params(axis="x", rotation=45)
    np.atleast_1d(axes)[0].set_ylabel("CV NRMSE (mean of targets)")
    _save_fig(fig, figures_dir, "hyperparameter_effects.png")


def plot_parity(tables_dir, figures_dir):
    pred = read_table(tables_dir, "test_predictions")
    metrics = read_table(tables_dir, "test_metrics")
    fig, axes = plt.subplots(1, 3, figsize=(3 * c.FIG_W_IN, c.FIG_H_IN),
                             dpi=c.FIG_DPI, layout="constrained")
    for ax, t in zip(axes, c.TARGETS):
        s = c.TARGET_SHORT[t]
        yt, yp = pred[f"true_{s}"], pred[f"pred_{s}"]
        lo, hi = min(yt.min(), yp.min()), max(yt.max(), yp.max())
        ax.scatter(yt, yp, s=25, color="tab:orange", edgecolors="black", zorder=3)
        ax.plot([lo, hi], [lo, hi], color="black", lw=1, zorder=2)
        m = metrics[metrics["target"] == t].iloc[0]
        message = f"RMSE:  {m['RMSE']:.3g}\nNRMSE: {m['NRMSE']:.3f}\nR2:    {m['R2']:.3f}"
        ax.text(x=0.02, y=0.97, s=message, va="top", ha="left",
                transform=ax.transAxes, fontname="monospace")
        ax.set_title(s)
        ax.set_xlabel(f"Measured {s} [{UNITS[t]}]")
        ax.set_ylabel(f"Predicted {s} [{UNITS[t]}]")
    _save_fig(fig, figures_dir, "parity_plots.png")


def plot_learning_curve(tables_dir, figures_dir):
    lc = read_table(tables_dir, "learning_curve")
    fig, ax = plt.subplots(figsize=(c.FIG_W_IN, c.FIG_H_IN), dpi=c.FIG_DPI,
                           layout="constrained")
    ax.plot(lc["epoch"], lc["loss_train"], label="Training")
    ax.plot(lc["epoch"], lc["loss_valid"], label="Validation")
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE (standardized targets)")
    ax.legend()
    _save_fig(fig, figures_dir, "learning_curve.png")


def plot_target_nrmse(tables_dir, figures_dir):
    m = read_table(tables_dir, "test_metrics")
    fig, ax = plt.subplots(figsize=(c.FIG_W_IN, c.FIG_H_IN), dpi=c.FIG_DPI,
                           layout="constrained")
    ax.bar([c.TARGET_SHORT.get(t, t) for t in m["target"]], m["NRMSE"])
    ax.set_ylabel("Test NRMSE (RMSE / IQR)")
    _save_fig(fig, figures_dir, "test_nrmse_by_target.png")


def plot_cv_loss_curves(tables_dir, figures_dir):
    """2 x 2 figure: training and validation loss vs epoch for each CV fold."""
    hist = read_table(tables_dir, "cv_optimal_history")
    folds = read_table(tables_dir, "cv_optimal_folds")
    epochs = int(folds["epochs"].iloc[0])
    n = hist["fold"].nunique()
    nrows = math.ceil(n / 2)
    fig, axes = plt.subplots(nrows, 2, figsize=(2 * c.FIG_W_IN, nrows * c.FIG_H_IN),
                             dpi=c.FIG_DPI, layout="constrained", squeeze=False)
    for ax, (k, g) in zip(axes.flat, hist.groupby("fold")):
        best = int(folds.loc[folds["fold"] == k, "best_epoch"].iloc[0])
        ax.plot(g["epoch"], g["loss_train"], label="loss_train", color="tab:blue")
        ax.plot(g["epoch"], g["loss_valid"], label="loss_valid", color="tab:orange")
        ax.axvline(best, color="black", ls="--", lw=1, label=f"best epoch = {best}")
        ax.set_yscale("log")
        ax.set_xlim(0, epochs)
        ax.set_title(f"Fold {k} ({epochs} epochs)")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss (MSE, standardized targets)")
        ax.legend(loc="upper right", fontsize=c.FONT_SIZE - 3)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    _save_fig(fig, figures_dir, "cv_loss_curves.png")


def plot_sensitivity(tables_dir, figures_dir):
    """One panel per hyperparameter: CV NRMSE vs the values compared."""
    df = read_table(tables_dir, "sensitivity_results")
    hps = list(dict.fromkeys(df["hyperparameter"]))
    fig, axes = plt.subplots(2, 3, figsize=(3 * c.FIG_W_IN, 2 * c.FIG_H_IN),
                             dpi=c.FIG_DPI, layout="constrained")
    for ax, hp in zip(axes.flat, hps):
        g = df[df["hyperparameter"] == hp].reset_index(drop=True)
        xs = np.arange(len(g))
        for s in SHORT:  # per-target error (thin lines)
            ax.plot(xs, g[f"cv_nrmse_{s}"], marker="o", ms=4, lw=1, alpha=0.8,
                    label=s)
        ax.errorbar(xs, g["cv_nrmse_mean"], yerr=g["cv_nrmse_std"], color="black",
                    marker="s", lw=2, capsize=3, label="mean of targets ± std")
        opt = g.index[g["role"] == "optimal"][0]
        ax.axvline(opt, color="gray", ls="--", lw=1)
        labels = [v.replace("), (", ")\n(") if hp == "hidden_layers" else v
                  for v in g["value"]]
        ax.set_xticks(xs, labels, rotation=30, ha="right",
                      fontsize=c.FONT_SIZE - 3)
        ax.set_xlabel(hp + "  (dashed line = optimal)")
        ax.set_ylabel("CV NRMSE")
        ax.set_yscale("log")
    for ax in list(axes.flat)[len(hps):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=c.FONT_SIZE - 3)
    _save_fig(fig, figures_dir, "sensitivity_hyperparameters.png")


def plot_model_comparison(tables_dir, figures_dir):
    df = read_table(tables_dir, "model_comparison")
    fig, axes = plt.subplots(1, 2, figsize=(2 * c.FIG_W_IN, c.FIG_H_IN),
                             dpi=c.FIG_DPI, layout="constrained")
    width = 0.38
    for ax, (what, ycol, ecol) in zip(axes, (("4-fold CV", "CV_NRMSE_mean", "CV_NRMSE_std"),
                                              ("Test set", "Test_NRMSE", None))):
        for i, model in enumerate(["Neural network", "Polynomial (ridge)"]):
            g = df[df["model"] == model]
            ax.bar(np.arange(len(g)) + (i - 0.5) * width, g[ycol], width,
                   yerr=g[ecol] if ecol else None, capsize=3, label=model)
        ax.set_xticks(np.arange(3), SHORT)
        ax.set_ylabel(f"NRMSE ({what})")
        ax.legend()
    _save_fig(fig, figures_dir, "model_comparison.png")


FIGURES = [
    (plot_hyperparameter_effects, ["hyperparameter_search"]),
    (plot_parity, ["test_predictions", "test_metrics"]),
    (plot_learning_curve, ["learning_curve"]),
    (plot_target_nrmse, ["test_metrics"]),
    (plot_cv_loss_curves, ["cv_optimal_history", "cv_optimal_folds"]),
    (plot_sensitivity, ["sensitivity_results"]),
    (plot_model_comparison, ["model_comparison"]),
]


def make_all_figures(tables_dir, figures_dir):
    for func, needed in FIGURES:
        if all(table_exists(tables_dir, n) for n in needed):
            func(tables_dir, figures_dir)
        else:
            print(f"Skipping {func.__name__}: missing table(s) {needed}")


def _save_fig(fig, figures_dir, name):
    os.makedirs(figures_dir, exist_ok=True)
    fig.savefig(os.path.join(figures_dir, name))
    plt.close(fig)