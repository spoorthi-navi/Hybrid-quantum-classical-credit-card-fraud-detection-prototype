"""Metrics, threshold tuning (validation only) and plots."""
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             average_precision_score, confusion_matrix,
                             precision_recall_curve)


def best_threshold(scores, y):
    """Pick the score threshold with best F1 on VALIDATION data."""
    best_t, best_f1 = 0.0, -1.0
    for t in np.unique(np.quantile(scores, np.linspace(0.5, 0.999, 150))):
        f1 = f1_score(y, (scores >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t


def evaluate(name, predict, d):
    thr = best_threshold(predict(d["X_val"]), d["y_val"])
    t0 = time.time()
    scores = predict(d["X_test"])
    infer = time.time() - t0
    pred = (scores >= thr).astype(int)
    y = d["y_test"]
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "model": name,
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y, scores)),
        "fpr": float(fp / (fp + tn)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "inference_seconds": float(infer),
        "_scores": scores,
    }


def plot_confusion(res, path):
    fig, axes = plt.subplots(1, len(res), figsize=(4 * len(res), 3.6))
    for ax, r in zip(np.atleast_1d(axes), res):
        m = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
        ax.imshow(m, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, m[i, j], ha="center", va="center", fontsize=12)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Legit", "Fraud"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Legit", "Fraud"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_title(r["model"])
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_pr(res, y_test, path):
    plt.figure(figsize=(5.5, 4))
    for r in res:
        p, rc, _ = precision_recall_curve(y_test, r["_scores"])
        plt.plot(rc, p, label=r["model"] + " (AP=%.2f)" % r["pr_auc"])
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title("Precision-Recall curves (same test set)")
    plt.legend(); plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
