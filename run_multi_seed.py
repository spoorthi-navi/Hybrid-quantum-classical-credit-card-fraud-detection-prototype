"""Repeats the experiment over several random seeds and reports mean +/- std.

Usage:  python run_multi_seed.py        (5 seeds)
        python run_multi_seed.py 3      (3 seeds)
Compares both reduction methods: PCA and feature selection.
"""
import json
import sys
import numpy as np
from data import load_data
from run_experiment import run_once

METRICS = ["precision", "recall", "f1", "pr_auc"]
MODELS = ["QSVM", "RBF-SVM", "Random Forest"]


def main(n_seeds=5, n_qubits=4, reps=2, n_train=150):
    df, source = load_data()
    print("Data source:", source, "| seeds:", n_seeds)
    summary = []

    for reduction in ["pca", "select"]:
        # collected[model][metric] = list of values, one per seed
        collected = {}
        for m in MODELS:
            collected[m] = {}
            for k in METRICS:
                collected[m][k] = []

        for seed in range(1, n_seeds + 1):
            print("Running reduction=%s seed=%d ..." % (reduction, seed))
            results, d, fm = run_once(df, n_qubits, reps, n_train, seed, reduction)
            for r in results:
                for k in METRICS:
                    collected[r["model"]][k].append(r[k])

        for m in MODELS:
            row = {"reduction": reduction, "model": m}
            for k in METRICS:
                row[k + "_mean"] = float(np.mean(collected[m][k]))
                row[k + "_std"] = float(np.std(collected[m][k]))
            summary.append(row)

    print("\n%-7s %-14s %-15s %-15s %-15s %-15s" % (
        "Reduce", "Model", "Precision", "Recall", "F1", "PR-AUC"))
    for row in summary:
        line = "%-7s %-14s" % (row["reduction"], row["model"])
        for k in METRICS:
            line += " %.3f +/- %.3f" % (row[k + "_mean"], row[k + "_std"])
        print(line)

    with open("results/multi_seed.json", "w") as f:
        json.dump({"data_source": source, "n_seeds": n_seeds,
                   "n_qubits": n_qubits, "summary": summary}, f, indent=2)
    print("\nSaved results/multi_seed.json")


if __name__ == "__main__":
    seeds = 5
    if len(sys.argv) > 1:
        seeds = int(sys.argv[1])
    main(seeds)
