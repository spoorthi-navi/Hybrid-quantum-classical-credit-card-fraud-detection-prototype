"""Runs the full benchmark: QSVM vs RBF-SVM vs Random Forest on one test split."""
import json
import sys
from data import load_data, prepare
from models import train_qsvm, train_rbf_svm, train_rf
from evaluate import evaluate, plot_confusion, plot_pr


def main(n_qubits=4, reps=2, n_train_per_class=150):
    df, source = load_data()
    print("Data source:", source, "| rows:", len(df),
          "| fraud rate: %.3f%%" % (100 * df["Class"].mean()))
    d = prepare(df, n_qubits, n_train_per_class)
    print("Train size:", len(d["y_train"]), "| Test size:", len(d["y_test"]),
          "| Test frauds:", int(d["y_test"].sum()))

    print("Training QSVM ...")
    q_pred, q_time, fm = train_qsvm(d, n_qubits, reps)
    print("Training RBF-SVM and Random Forest ...")
    s_pred, s_time = train_rbf_svm(d)
    r_pred, r_time = train_rf(d)

    results = [evaluate("QSVM", q_pred, d),
               evaluate("RBF-SVM", s_pred, d),
               evaluate("Random Forest", r_pred, d)]
    for r, t in zip(results, [q_time, s_time, r_time]):
        r["train_seconds"] = float(t)

    plot_confusion(results, "results/confusion_matrices.png")
    plot_pr(results, d["y_test"], "results/pr_curves.png")
    fm.decompose().draw("mpl", filename="results/quantum_circuit.png")

    out = [{k: v for k, v in r.items() if k != "_scores"} for r in results]
    with open("results/metrics.json", "w") as f:
        json.dump({"data_source": source, "n_qubits": n_qubits, "reps": reps,
                   "pca_variance_kept": d["explained_variance"],
                   "results": out}, f, indent=2)

    print("\n%-14s %9s %7s %7s %7s" % ("Model", "Precision", "Recall", "F1", "PR-AUC"))
    for r in out:
        print("%-14s %9.3f %7.3f %7.3f %7.3f" % (
            r["model"], r["precision"], r["recall"], r["f1"], r["pr_auc"]))


if __name__ == "__main__":
    main()
