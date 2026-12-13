"""QSVM and the classical baselines."""
import time
import numpy as np
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from quantum_kernel import build_feature_map, encode, kernel_matrix


def train_qsvm(d, n_qubits=4, reps=2, C=1.0):
    fm = build_feature_map(n_qubits, reps)
    t0 = time.time()
    s_train = encode(d["X_train"], fm)
    K_train = kernel_matrix(s_train, s_train)
    clf = SVC(kernel="precomputed", C=C, class_weight="balanced")
    clf.fit(K_train, d["y_train"])
    fit_time = time.time() - t0

    def predict(X):
        s = encode(X, fm)
        K = kernel_matrix(s, s_train)
        return clf.decision_function(K)
    predict.bundle = {"kind": "qsvm", "clf": clf, "s_train": s_train,
                      "n_qubits": n_qubits, "reps": reps}
    return predict, fit_time, fm


def train_rbf_svm(d, C=1.0):
    t0 = time.time()
    clf = SVC(kernel="rbf", C=C, gamma="scale", class_weight="balanced")
    clf.fit(d["X_train"], d["y_train"])

    def predict(X):
        return clf.decision_function(X)
    predict.bundle = {"kind": "rbf", "clf": clf}
    return predict, time.time() - t0


def train_rf(d):
    t0 = time.time()
    clf = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                 random_state=42, n_jobs=-1)
    clf.fit(d["X_train"], d["y_train"])

    def predict(X):
        return clf.predict_proba(X)[:, 1]
    predict.bundle = {"kind": "rf", "clf": clf}
    return predict, time.time() - t0
