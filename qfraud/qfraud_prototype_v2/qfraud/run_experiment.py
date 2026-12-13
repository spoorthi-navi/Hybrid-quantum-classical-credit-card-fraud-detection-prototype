"""Runs the benchmark: QSVM vs RBF-SVM vs Random Forest on one test split."""
import json
import pandas as pd
from data import load_data, prepare
from models import train_qsvm, train_rbf_svm, train_rf
from evaluate import evaluate, plot_confusion, plot_pr, top_flagged


def run_once(df, n_qubits=4, reps=2, n_train=150, seed=42, reduction="pca"):
    """One full experiment. Returns (results, prepared data, feature map)."""
    d = prepare(df, n_qubits, n_train, seed, reduction)
    q_pred, q_time, fm = train_qsvm(d, n_qubits, reps)
    s_pred, s_time = train_rbf_svm(d)
    r_pred, r_time = train_rf(d)
    results = [evaluate("QSVM", q_pred, d),
               evaluate("RBF-SVM", s_pred, d),
               evaluate("Random Forest", r_pred, d)]
    times = [q_time, s_time, r_time]
    for i in range(3):
        results[i]["train_seconds"] = float(times[i])
    return results, d, fm


def main(n_qubits=4, reps=2, n_train_per_class=150, reduction="pca", seed=42):
    df, source = load_data()
    print("Data source:", source, "| rows:", len(df),
          "| fraud rate: %.3f%%" % (100 * df["Class"].mean()))
    print("Reduction:", reduction, "| qubits:", n_qubits)

    results, d, fm = run_once(df, n_qubits, reps, n_train_per_class, seed, reduction)
    print("Train size:", len(d["y_train"]), "| Test size:", len(d["y_test"]),
          "| Test frauds:", int(d["y_test"].sum()))
    print("Features used:", ", ".join(d["features_used"]))

    plot_confusion(results, "results/confusion_matrices.png")
    plot_pr(results, d["y_test"], "results/pr_curves.png")
    fm.decompose().draw("mpl", filename="results/quantum_circuit.png")

    # risk-score table: top 20 flagged transactions per model
    flagged = []
    for r in results:
        flagged.extend(top_flagged(r, d, df, n=20))
    pd.DataFrame(flagged).to_csv("results/top_flagged.csv", index=False)

    out = []
    for r in results:
        row = {}
        for key in r:
            if not key.startswith("_"):
                row[key] = r[key]
        out.append(row)
    with open("results/metrics.json", "w") as f:
        json.dump({"data_source": source, "n_qubits": n_qubits, "reps": reps,
                   "reduction": reduction, "features_used": d["features_used"],
                   "pca_variance_kept": d["explained_variance"],
                   "results": out}, f, indent=2)

    print("\n%-14s %9s %7s %7s %7s" % ("Model", "Precision", "Recall", "F1", "PR-AUC"))
    for r in out:
        print("%-14s %9.3f %7.3f %7.3f %7.3f" % (
            r["model"], r["precision"], r["recall"], r["f1"], r["pr_auc"]))


if __name__ == "__main__":
    main()
