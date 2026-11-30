# CONSTANTS
# Define constant values that do not change throughout your program.
# =======================================================================

import os

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
PROVIDED_DIR = "datasets"
INITIAL_CONDITIONS_FILE = os.path.join(PROVIDED_DIR, "dataset_cell_growth_7factor.csv")
FIGURES_DIR = "figures"  # PNG figures
TABLES_DIR = "tables"  # CSV and Markdown tables

# ----------------------------------------------------------------------------
# Column names
# ----------------------------------------------------------------------------
COL_SGR = "Specific Growth Rate [d^-1]"
COL_SDR = "Specific Death Rate [d^-1]"
COL_SPR = "Specific Production Rate [pg cell^-1 d^-1]"
COL_TEM = "Temperature [C]"
COL_PH = "pH"
COL_GLC = "Glucose [mM]"
COL_GLN = "Glutamine [mM]"
COL_LAC = "Lactate [mM]"
COL_AMM = "Ammonia [mM]"
COL_VCD = "Viable Cell Density [cells/mL]"

# Inputs (p = 7 features) and outputs (q = 3 targets), in a fixed order
FEATURES = [COL_TEM, COL_PH, COL_GLC, COL_GLN, COL_LAC, COL_AMM, COL_VCD]
TARGETS = [COL_SGR, COL_SDR, COL_SPR]

# Short names used in table headers / figure labels
TARGET_SHORT = {COL_SGR: "SGR", COL_SDR: "SDR", COL_SPR: "SPR"}

# ----------------------------------------------------------------------------
# Reproducibility / data splitting
# ----------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_FRAC = 0.20  # held-out test set, never touched during hyperparameter search
VALID_FRAC = 0.20  # validation split INSIDE fit() (used to keep the best epoch)
N_JOBS = -1  # CV folds are run in parallel (one torch thread per worker)

# ----------------------------------------------------------------------------
# Run modes: start with "dev", switch to "full" once everything runs.
#   subset_frac  : fraction of the dataset used
#   n_splits_s1  : CV folds in stage 1 (broad search -> cheaper, fewer folds)
#   n_splits_s2  : CV folds in stage 2 (top configs -> more folds, more reliable)
#   epochs_s1    : epochs per model in stage 1
#   n_iter       : number of random hyperparameter combinations in stage 1
#   top_k        : best stage-1 configs re-evaluated in stage 2
#   epochs_s2    : epochs per model in stage 2
#   epochs_final : epochs for the final model fitted on the full training set
# ----------------------------------------------------------------------------
RUN_MODE = "full"
SETTINGS = {
    "dev": dict(subset_frac=0.10, n_splits_s1=3, n_splits_s2=3, epochs_s1=10,
                n_iter=4, top_k=2, epochs_s2=10, epochs_final=10),
    "full": dict(subset_frac=1.00, n_splits_s1=3, n_splits_s2=5, epochs_s1=150,
                 n_iter=60, top_k=5, epochs_s2=400, epochs_final=600),
}

# ----------------------------------------------------------------------------
# Hyperparameter search spaces. hidden_layers is a tuple: (32, 16, 8) means
# 3 hidden layers with 32, 16 and 8 neurons.
#   dev  : small set of hyperparameters, only to check that the code runs
#   full : the complete set
# ----------------------------------------------------------------------------
SEARCH_SPACES = {
    "dev": {
        "hidden_layers": [(16, 16), (32, 16, 8)],
        "activation": ["relu", "tanh"],
        "learning_rate": [1e-3, 1e-2],
        "batch_size": [32, 64],
        "weight_decay": [0.0, 1e-2],
    },
    "full": {
        "hidden_layers": [
            (16, 16), (32, 32), (64, 64),
            (32, 16, 8), (64, 32, 16), (128, 64, 32),
            (64, 64, 64), (128, 128, 128),
        ],
        "activation": ["relu", "leakyrelu", "tanh", "sigmoid"],
        "learning_rate": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
        "batch_size": [16, 32, 64, 128],
        "weight_decay": [0.0, 1e-4, 1e-3, 1e-2, 1e-1],
    },
}
HYPERPARAMETERS = list(SEARCH_SPACES["full"].keys())

# ----------------------------------------------------------------------------
# Figure style
# ----------------------------------------------------------------------------
FIG_W_IN = 14.4 / 2.54
FIG_H_IN = 10.24 / 2.54
FIG_DPI = 300
FONT_SIZE = 12

# ----------------------------------------------------------------------------
# Report sections
# ----------------------------------------------------------------------------
N_FOLDS_OPTIMAL = 4  # CV of the optimal network
N_FOLDS_SENSITIVITY = 3  # one-hyperparameter-at-a-time study

# Ladders used to pick "2 lower / 2 greater" values around the optimum in the
# sensitivity study. They extend beyond the search space so the optimum can sit
# at the edge of the search space and still have neighbours on both sides.
# Architectures are ordered by number of trainable parameters (complexity).
ARCH_EXTRAS = [(8,), (16,), (256, 256, 256), (256, 256, 256, 256)]
SENSITIVITY_LADDERS = {
    "learning_rate": [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1],
    "batch_size": [4, 8, 16, 32, 64, 128, 256, 512],
    "weight_decay": [0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0],
}
ACTIVATIONS = ["sigmoid", "tanh", "relu", "leakyrelu"]

# Polynomial regression baseline: StandardScaler -> PolynomialFeatures -> Ridge
POLY_GRIDS = {
    "dev": {"degree": [1, 2], "alpha": [1e-2, 1.0]},
    "full": {"degree": [1, 2, 3, 4, 5], "alpha": [1e-3, 1e-2, 1e-1, 1.0, 10.0]},
}

# ----------------------------------------------------------------------------
# New process conditions for which main.py prints the 3 predicted rates
# (specific growth, death and production rate) using the final model.
# Edit these values or add more dictionaries (one per set of conditions).
# ----------------------------------------------------------------------------
NEW_CONDITIONS = [
    {COL_TEM: 37.0, COL_PH: 7.1, COL_GLC: 20.0, COL_GLN: 3.0,
     COL_LAC: 10.0, COL_AMM: 2.0, COL_VCD: 2e6},
]