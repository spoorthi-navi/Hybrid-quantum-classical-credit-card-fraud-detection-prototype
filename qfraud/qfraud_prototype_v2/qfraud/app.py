"""Streamlit demo:  streamlit run app.py"""
import json
import os
import pandas as pd
import streamlit as st
from run_experiment import main as run_experiment

st.set_page_config(page_title="Hybrid Quantum-Classical Fraud Detection", layout="wide")
st.title("Hybrid Quantum-Classical Credit Card Fraud Detection")
st.caption("Team Silicon Symphony | CODERED'26 | Track 5, PS 07")

st.sidebar.header("Experiment settings")
n_qubits = st.sidebar.slider("Qubits (reduced features)", 2, 6, 4)
reps = st.sidebar.slider("Feature map repetitions", 1, 3, 2)
n_train = st.sidebar.slider("Train samples per class", 50, 300, 150, step=50)
reduction_label = st.sidebar.selectbox(
    "Dimensionality reduction", ["PCA", "Feature selection"])
reduction = "pca"
if reduction_label == "Feature selection":
    reduction = "select"

if st.sidebar.button("Run experiment"):
    with st.spinner("Training QSVM and baselines..."):
        run_experiment(n_qubits, reps, n_train, reduction)

if not os.path.exists("results/metrics.json"):
    st.info("Click 'Run experiment' in the sidebar to start.")
    st.stop()

with open("results/metrics.json") as f:
    data = json.load(f)

info = "Data source: **" + data["data_source"] + "** | qubits: " + str(data["n_qubits"])
info += " | reduction: **" + data.get("reduction", "pca") + "**"
if data.get("pca_variance_kept") is not None:
    info += " | PCA variance kept: %.1f%%" % (100 * data["pca_variance_kept"])
st.write(info)
if data.get("features_used"):
    st.write("Features fed to the quantum circuit: " + ", ".join(data["features_used"]))
if "synthetic" in data["data_source"]:
    st.warning("Synthetic data in use. Put creditcard.csv in data/ for real results.")

table = pd.DataFrame(data["results"])
st.subheader("Metrics on the same held-out test set")
st.dataframe(table[["model", "precision", "recall", "f1", "pr_auc", "fpr",
                    "train_seconds", "inference_seconds"]].round(3),
             width="stretch")

c1, c2 = st.columns(2)
c1.image("results/confusion_matrices.png", caption="Confusion matrices")
c2.image("results/pr_curves.png", caption="Precision-Recall curves")

# ---- risk score table (matches slide 2: label + risk score for review) ----
if os.path.exists("results/top_flagged.csv"):
    st.subheader("Top 20 highest-risk transactions (for analyst review)")
    flagged = pd.read_csv("results/top_flagged.csv")
    names = list(flagged["model"].unique())
    chosen = st.selectbox("Model", names)
    view = flagged[flagged["model"] == chosen].drop(columns=["model"])
    st.dataframe(view, width="stretch", hide_index=True)
    st.caption("risk_score = 0.5 is the decision threshold; higher means more suspicious. "
               "'actual' is the true label, shown only to check the model.")

# ---- multi-seed results ----
if os.path.exists("results/multi_seed.json"):
    with open("results/multi_seed.json") as f:
        ms = json.load(f)
    st.subheader("Mean +/- std over " + str(ms["n_seeds"]) + " random seeds")
    rows = []
    for row in ms["summary"]:
        line = {"reduction": row["reduction"], "model": row["model"]}
        for k in ["precision", "recall", "f1", "pr_auc"]:
            line[k] = "%.3f +/- %.3f" % (row[k + "_mean"], row[k + "_std"])
        rows.append(line)
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
else:
    st.caption("Run `python run_multi_seed.py` to add a multi-seed comparison here.")

st.subheader("Quantum feature map (ZZ feature map, decomposed)")
st.image("results/quantum_circuit.png")

st.subheader("Honest limitations")
st.markdown(
    "- Simulator only (exact statevectors); no real quantum hardware used.\n"
    "- Small training set, because kernel cost grows with training size.\n"
    "- No quantum advantage is claimed; results are an experiment to validate."
)
