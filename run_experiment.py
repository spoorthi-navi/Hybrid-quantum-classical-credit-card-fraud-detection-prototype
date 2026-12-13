"""Runs the benchmark: QSVM vs RBF-SVM vs Random Forest on one test split."""
import json
import joblib
import numpy as np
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
    preds = [q_pred, s_pred, r_pred]
    for i in range(3):
        results[i]["train_seconds"] = float(times[i])
        results[i]["_bundle"] = preds[i].bundle
    return results, d, fm


def save_demo_files(results, d, df):
    """Save trained models + a few real test transactions for the live demo tab."""
    models = {}
    for r in results:
        b = dict(r["_bundle"])
        b["threshold"] = r["_threshold"]
        b["val_std"] = r["_val_std"]
        models[r["model"]] = b
    joblib.dump({"pipeline": d["pipeline"], "models": models},
                "results/model_bundle.joblib")

    rng = np.random.RandomState(0)
    names = d["pipeline"]["feature_names"]
    rows = []
    for label_value, label_name in [(1, "Fraud"), (0, "Legit")]:
        positions = np.where(d["y_test"] == label_value)[0]
        n = min(25, len(positions))
        chosen = rng.choice(positions, n, replace=False)
        for pos in chosen:
            tid = int(d["test_index"][pos])
            row = {"transaction_id": tid, "label": label_name}
            for name in names:
                row[name] = float(df[name].iloc[tid])
            rows.append(row)
    pd.DataFrame(rows).to_csv("results/demo_transactions.csv", index=False)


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

    save_demo_files(results, d, df)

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
