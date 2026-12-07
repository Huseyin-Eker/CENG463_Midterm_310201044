"""Shared data loading, splitting and preprocessing for CENG463 take-home (Q1, Q2, Q4, Q5)."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# ---------------- Global constants ----------------
SEED = 42
ROOT = Path(__file__).resolve().parents[1]          # project root
DATA_DIR = ROOT / "data"
TABLE_DIR = ROOT / "results" / "tables"
FIG_DIR = ROOT / "results" / "figures"

TARGET = "income"
DROP_COLS = ["fnlwgt", "education"]                 # justified in Q1
PLAIN_NUM_COLS = ["age", "education-num", "hours-per-week"]
SKEWED_COLS = ["capital-gain", "capital-loss"]
NUM_COLS = PLAIN_NUM_COLS + SKEWED_COLS
CAT_COLS = ["workclass", "marital-status", "occupation", "relationship",
            "race", "sex", "native-country"]
N_ROWS_EXPECTED = 48_790


# ---------------- Data ----------------
def load_data():
    """Load Adult (OpenML v2), binarize target, drop exact duplicates.
    Returns the full cleaned DataFrame (all columns, incl. dropped ones)."""
    df = fetch_openml("adult", version=2, as_frame=True).frame.copy()
    df = df.rename(columns={"class": TARGET})
    y_raw = df[TARGET].astype(str).str.strip().str.rstrip(".")
    df[TARGET] = (y_raw == ">50K").astype(int)
    df = df.drop_duplicates().reset_index(drop=True)
    assert len(df) == N_ROWS_EXPECTED, f"Unexpected row count: {len(df)}"
    return df


def load_splits(df=None):
    """Return X_train, X_val, X_test, y_train, y_val, y_test using the saved Q1 indices."""
    if df is None:
        df = load_data()
    idx = np.load(DATA_DIR / "splits.npz")
    X = df.drop(columns=[TARGET] + DROP_COLS)
    y = df[TARGET]
    parts = []
    for name in ("train", "val", "test"):
        parts.append((X.loc[idx[name]], y.loc[idx[name]]))
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = parts
    return X_tr, X_va, X_te, y_tr, y_va, y_te


def get_cv(n_splits=5):
    """The single CV splitter used by every experiment."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)


# ---------------- Preprocessing ----------------
def make_preprocessor(kind="linear"):
    """kind='linear': median impute + log1p (skewed) + scaling; 'Missing' + one-hot.
       kind='tree'  : median impute only for numerics; 'Missing' + one-hot."""
    if kind == "linear":
        plain = Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())])
        skewed = Pipeline([("impute", SimpleImputer(strategy="median")),
                           ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                           ("scale", StandardScaler())])
    elif kind == "tree":
        plain = SimpleImputer(strategy="median")
        skewed = SimpleImputer(strategy="median")
    else:
        raise ValueError(f"Unknown kind: {kind}")

    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        [("num", plain, PLAIN_NUM_COLS),
         ("skew", skewed, SKEWED_COLS),
         ("cat", categorical, CAT_COLS)],
        remainder="drop",
        verbose_feature_names_out=False,
    )