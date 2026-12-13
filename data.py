"""Data loading and preprocessing.

If creditcard.csv (Kaggle ULB dataset) is in the data/ folder, it is used.
Otherwise a synthetic, anonymized look-alike is generated so the pipeline
always runs. Results on synthetic data are NOT real-world results.
"""
import os
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif

CSV_PATH = os.path.join("data", "creditcard.csv")


def load_data(n_samples=20000, fraud_rate=0.01, seed=42):
    if os.path.exists(CSV_PATH):
        df = pd.read_csv(CSV_PATH)
        return df, "real (creditcard.csv)"
    X, y = make_classification(
        n_samples=n_samples, n_features=28, n_informative=6,
        n_redundant=0, n_clusters_per_class=2,
        weights=[1 - fraud_rate, fraud_rate], class_sep=2.0,
        flip_y=0.002, random_state=seed)
    cols = []
    for i in range(28):
        cols.append("V" + str(i + 1))
    df = pd.DataFrame(X, columns=cols)
    df["Amount"] = np.abs(np.random.RandomState(seed).normal(80, 120, n_samples))
    df["Class"] = y
    return df, "synthetic look-alike"


def prepare(df, n_qubits=4, n_train_per_class=150, seed=42, reduction="pca"):
    """Split, scale, reduce to n_qubits features, balance the training set.

    reduction = "pca"    -> PCA with n_qubits components
    reduction = "select" -> keep the n_qubits most informative original features
    """
    y = df["Class"].values
    feature_df = df.drop(columns=["Class", "Time"], errors="ignore")
    feature_names = list(feature_df.columns)
    X = feature_df.values
    idx = np.arange(len(df))

    # 1. stratified split (test keeps the real, imbalanced ratio)
    X_tr, X_te, y_tr, y_te, i_tr, i_te = train_test_split(
        X, y, idx, test_size=0.3, stratify=y, random_state=seed)
    # validation split taken from the training part only
    X_tr, X_val, y_tr, y_val, i_tr, i_val = train_test_split(
        X_tr, y_tr, i_tr, test_size=0.2, stratify=y_tr, random_state=seed)

    # 2. scale (fit on train only)
    sc = StandardScaler().fit(X_tr)
    X_tr, X_val, X_te = sc.transform(X_tr), sc.transform(X_val), sc.transform(X_te)

    # 3. reduce to n_qubits features (fit on train only)
    if reduction == "pca":
        reducer = PCA(n_components=n_qubits, random_state=seed).fit(X_tr)
        variance_kept = float(reducer.explained_variance_ratio_.sum())
        chosen = []
        for i in range(n_qubits):
            chosen.append("PC" + str(i + 1))
    else:
        reducer = SelectKBest(f_classif, k=n_qubits).fit(X_tr, y_tr)
        mask = reducer.get_support()
        chosen = []
        for i in range(len(feature_names)):
            if mask[i]:
                chosen.append(feature_names[i])
        variance_kept = None
    X_tr, X_val, X_te = reducer.transform(X_tr), reducer.transform(X_val), reducer.transform(X_te)

    # 4. scale to [0, pi] for the quantum feature map
    mm = MinMaxScaler(feature_range=(0, np.pi)).fit(X_tr)
    X_tr, X_val, X_te = mm.transform(X_tr), mm.transform(X_val), mm.transform(X_te)
    X_val, X_te = np.clip(X_val, 0, np.pi), np.clip(X_te, 0, np.pi)

    # 5. balance the TRAINING set only (undersample legit)
    rng = np.random.RandomState(seed)
    fraud_idx = np.where(y_tr == 1)[0]
    legit_idx = np.where(y_tr == 0)[0]
    n = min(n_train_per_class, len(fraud_idx))
    fraud_pick = rng.choice(fraud_idx, n, replace=False)
    legit_pick = rng.choice(legit_idx, n, replace=False)
    pick = np.concatenate([fraud_pick, legit_pick])
    rng.shuffle(pick)

    return {
        "X_train": X_tr[pick], "y_train": y_tr[pick],
        "X_val": X_val, "y_val": y_val,
        "X_test": X_te, "y_test": y_te,
        "test_index": i_te,
        "pipeline": {"scaler": sc, "reducer": reducer, "minmax": mm,
                     "feature_names": feature_names},
        "reduction": reduction,
        "features_used": chosen,
        "explained_variance": variance_kept,
    }
