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
    val_scores = predict(d["X_val"])
    thr = best_threshold(val_scores, d["y_val"])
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
        "_threshold": float(thr),
        "_val_std": float(np.std(val_scores)),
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


def top_flagged(r, d, df, n=20):
    """Return the n highest-risk test transactions as a list of dict rows.

    risk_score is a sigmoid of (score - threshold) / spread, so 0.5 is exactly
    the decision threshold: risk_score >= 0.5 means "flag for review".
    """
    scores = r["_scores"]
    spread = r["_val_std"]
    if spread == 0:
        spread = 1.0
    order = np.argsort(-scores)[:n]
    rows = []
    rank = 1
    for pos in order:
        z = (scores[pos] - r["_threshold"]) / spread
        z = min(max(z, -50.0), 50.0)
        risk = 1.0 / (1.0 + np.exp(-z))
        tid = int(d["test_index"][pos])
        amount = None
        if "Amount" in df.columns:
            amount = float(df["Amount"].iloc[tid])
        rows.append({
            "model": r["model"],
            "rank": rank,
            "transaction_id": tid,
            "risk_score": round(float(risk), 4),
            "predicted": "Fraud" if scores[pos] >= r["_threshold"] else "Legit",
            "actual": "Fraud" if d["y_test"][pos] == 1 else "Legit",
            "amount": amount,
        })
        rank += 1
    return rows
