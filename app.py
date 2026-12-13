"""Streamlit demo:  streamlit run app.py"""
import json
import os
import subprocess
import sys
import pandas as pd
import streamlit as st
from predictor import load_bundle, score_all

HERE = os.path.dirname(os.path.abspath(__file__))


def run_experiment(n_qubits, reps, n_train, reduction):
    """Runs run_experiment.main in a separate Python process (safer than inside Streamlit)."""
    code = ("from run_experiment import main; main(%d, %d, %d, '%s')"
            % (n_qubits, reps, n_train, reduction))
    done = subprocess.run([sys.executable, "-c", code], cwd=HERE,
                          capture_output=True, text=True)
    if done.returncode != 0:
        st.error("Experiment failed:\n" + done.stderr[-1500:])

st.set_page_config(page_title="Hybrid Quantum-Classical Fraud Detection",
                   page_icon="🛡️", layout="wide")

# ---------- styling ----------
st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.hero {background: linear-gradient(90deg, #1e1b4b, #4338ca); color: white;
       padding: 22px 28px; border-radius: 14px; margin-bottom: 18px;}
.hero h1 {color: white; margin: 0; font-size: 1.9rem;}
.hero p {color: #c7d2fe; margin: 4px 0 0 0;}
.pipe {display: flex; gap: 6px; align-items: stretch; margin: 6px 0 18px 0; flex-wrap: wrap;}
.step {flex: 1; min-width: 120px; background: #eef2ff; border: 1px solid #c7d2fe;
       border-radius: 10px; padding: 8px 10px; text-align: center; color: #1e1b4b;}
.step b {display: block; font-size: 0.85rem;}
.step span {font-size: 0.72rem; color: #4b5563;}
.qstep {background: #4338ca; border-color: #4338ca; color: white;}
.qstep span {color: #c7d2fe;}
.arrow {align-self: center; color: #6366f1; font-weight: bold;}
.card {border: 1px solid #e5e7eb; border-radius: 12px; padding: 14px 16px; background: white;
       box-shadow: 0 1px 3px rgba(0,0,0,0.06); color: #111827;}
.card h4 {margin: 0 0 8px 0; color: #4338ca;}
.row {display: flex; justify-content: space-between; padding: 2px 0; font-size: 0.95rem;}
.best {color: #047857; font-weight: 700;}
.small {color: #6b7280; font-size: 0.8rem; margin-top: 6px;}
</style>
""", unsafe_allow_html=True)

st.markdown(
    "<div class='hero'><h1>Hybrid Quantum-Classical Credit Card Fraud Detection</h1>"
    "<p>Team Silicon Symphony | CODERED'26 | Track 5, Problem Statement 07</p></div>",
    unsafe_allow_html=True)

# ---------- pipeline diagram (slide 5) ----------
stages = [("DATA", "Anonymized transactions", False),
          ("PREPARE", "Clean, scale, stratify", False),
          ("REDUCE", "PCA / feature selection", False),
          ("ENCODE", "Quantum feature map", True),
          ("QSVM", "Quantum kernel SVM", True),
          ("EVALUATE", "Metrics + risk score", False)]
html = "<div class='pipe'>"
for i in range(len(stages)):
    name, desc, quantum = stages[i]
    css = "step"
    if quantum:
        css = "step qstep"
    html += "<div class='" + css + "'><b>" + name + "</b><span>" + desc + "</span></div>"
    if i < len(stages) - 1:
        html += "<div class='arrow'>&#10140;</div>"
html += "</div>"
st.markdown(html, unsafe_allow_html=True)

# ---------- sidebar ----------
st.sidebar.header("Experiment settings")
n_qubits = st.sidebar.slider("Qubits (reduced features)", 2, 6, 4)
reps = st.sidebar.slider("Feature map repetitions", 1, 3, 2)
n_train = st.sidebar.slider("Train samples per class", 50, 300, 150, step=50)
reduction_label = st.sidebar.selectbox(
    "Dimensionality reduction", ["PCA", "Feature selection"])
reduction = "pca"
if reduction_label == "Feature selection":
    reduction = "select"
st.sidebar.caption("Change settings, then click Run. Larger values run slower.")

if st.sidebar.button("Run experiment", type="primary"):
    with st.spinner("Training QSVM and baselines..."):
        run_experiment(n_qubits, reps, n_train, reduction)

if not os.path.exists("results/metrics.json"):
    st.info("Click 'Run experiment' in the sidebar to start.")
    st.stop()

with open("results/metrics.json") as f:
    data = json.load(f)
results = data["results"]

info = "**Data:** " + data["data_source"] + "  |  **Qubits:** " + str(data["n_qubits"])
info += "  |  **Reduction:** " + data.get("reduction", "pca")
if data.get("pca_variance_kept") is not None:
    info += "  |  **PCA variance kept:** %.1f%%" % (100 * data["pca_variance_kept"])
st.markdown(info)
if data.get("features_used"):
    st.caption("Features fed to the quantum circuit: " + ", ".join(data["features_used"]))
if "synthetic" in data["data_source"]:
    st.warning("Synthetic data in use. Put creditcard.csv in data/ for real results.")

# ---------- headline cards ----------
shown = [("recall", "Recall"), ("f1", "F1-score"), ("pr_auc", "PR-AUC")]
best = {}
for key, label in shown:
    top = -1.0
    for r in results:
        if r[key] > top:
            top = r[key]
    best[key] = top

cols = st.columns(len(results))
for i in range(len(results)):
    r = results[i]
    card = "<div class='card'><h4>" + r["model"] + "</h4>"
    for key, label in shown:
        css = "row"
        star = ""
        if r[key] == best[key]:
            css = "row best"
            star = " &#9733;"
        card += ("<div class='" + css + "'><span>" + label + "</span><span>%.3f" % r[key]
                 + star + "</span></div>")
    card += ("<div class='small'>Precision %.3f | False-positive rate %.4f</div>"
             % (r["precision"], r["fpr"]))
    card += "</div>"
    cols[i].markdown(card, unsafe_allow_html=True)
st.caption("★ = best of the three models on that metric (same held-out test set).")

# ---------- tabs ----------
tab1, tab_try, tab2, tab3, tab4 = st.tabs(
    ["Results", "Try a transaction", "Risk review", "Multi-seed", "Circuit & limitations"])

with tab1:
    table = pd.DataFrame(results)
    st.dataframe(table[["model", "precision", "recall", "f1", "pr_auc", "fpr",
                        "train_seconds", "inference_seconds"]].round(3),
                 width="stretch", hide_index=True)
    st.image("results/confusion_matrices.png", caption="Confusion matrices", width="stretch")
    st.image("results/pr_curves.png", caption="Precision-Recall curves (same test set)")

with tab_try:
    st.subheader("Score a transaction live")
    if not (os.path.exists("results/model_bundle.joblib")
            and os.path.exists("results/demo_transactions.csv")):
        st.info("Run `run_experiment.py` once (or click Run experiment) to create the trained models.")
    else:
        bundle = load_bundle()
        demo = pd.read_csv("results/demo_transactions.csv")
        feature_names = bundle["pipeline"]["feature_names"]

        def load_example(label):
            subset = demo[demo["label"] == label]
            row = subset.sample(1).iloc[0]
            values = []
            for name in feature_names:
                values.append(float(row[name]))
            st.session_state["example"] = {
                "tid": int(row["transaction_id"]), "label": label, "values": values}
            st.session_state["editor_n"] = st.session_state.get("editor_n", 0) + 1

        if "example" not in st.session_state:
            load_example("Fraud")

        st.write("1. Load a real transaction the models never saw in training "
                 "(or edit any value below).  2. Click **Score transaction**.")
        b1, b2, _ = st.columns([1, 1, 3])
        b1.button("Load random FRAUD example", on_click=load_example, args=("Fraud",))
        b2.button("Load random LEGIT example", on_click=load_example, args=("Legit",))

        ex = st.session_state["example"]
        st.caption("Loaded transaction #" + str(ex["tid"]) + " | original dataset label: "
                   + ex["label"] + " (the label is hidden from the models)")

        table_in = pd.DataFrame({"feature": feature_names, "value": ex["values"]})
        edited = st.data_editor(
            table_in, key="editor_" + str(st.session_state.get("editor_n", 0)),
            disabled=["feature"], hide_index=True, height=240, width="stretch")

        if st.button("Score transaction", type="primary"):
            values = list(edited["value"])
            results_live, reduced = score_all(values, bundle)
            st.markdown("**What the quantum circuit receives** (the reduced features, as angles "
                        "between 0 and \u03c0): " + ", ".join("%.2f" % v for v in reduced))
            live_cols = st.columns(len(results_live))
            for i in range(len(results_live)):
                r = results_live[i]
                with live_cols[i]:
                    st.markdown("### " + r["model"])
                    st.progress(float(r["risk"]), text="Risk score %.2f" % r["risk"])
                    if r["decision"] == "Fraud":
                        st.error("Decision: FRAUD - flag for review")
                    else:
                        st.success("Decision: Legit")
            st.caption("Risk 0.5 is each model's decision threshold (tuned on validation data). "
                       "Edit a value above and score again to see the decision change.")

with tab2:
    st.subheader("Highest-risk transactions for analyst review")
    if os.path.exists("results/top_flagged.csv"):
        flagged = pd.read_csv("results/top_flagged.csv")
        names = list(flagged["model"].unique())
        chosen = st.selectbox("Model", names)
        view = flagged[flagged["model"] == chosen].drop(columns=["model"]).reset_index(drop=True)

        hits = 0
        for i in range(len(view)):
            if view["actual"][i] == "Fraud":
                hits += 1
        c1, c2, c3 = st.columns(3)
        c1.metric("Transactions shown", len(view))
        c2.metric("Real frauds among them", hits)
        c3.metric("Precision @ top 20", "%.0f%%" % (100.0 * hits / max(len(view), 1)))

        def shade_row(row):
            if row["actual"] == "Fraud":
                return ["background-color: #fee2e2"] * len(row)
            return [""] * len(row)

        st.dataframe(
            view.style.apply(shade_row, axis=1),
            width="stretch", hide_index=True,
            column_config={
                "risk_score": st.column_config.ProgressColumn(
                    "Risk score", min_value=0.0, max_value=1.0, format="%.2f"),
                "amount": st.column_config.NumberColumn("Amount", format="%.2f"),
            })
        st.caption("Risk score 0.5 is the decision threshold; higher means more suspicious. "
                   "Red rows are truly fraudulent. The 'actual' column is shown only to "
                   "check the model.")
    else:
        st.info("Run the experiment to generate the risk table.")

with tab3:
    if os.path.exists("results/multi_seed.json"):
        with open("results/multi_seed.json") as f:
            ms = json.load(f)
        st.subheader("Mean ± std over " + str(ms["n_seeds"]) + " random seeds")
        rows = []
        for row in ms["summary"]:
            line = {"reduction": row["reduction"], "model": row["model"]}
            for k in ["precision", "recall", "f1", "pr_auc"]:
                line[k] = "%.3f ± %.3f" % (row[k + "_mean"], row[k + "_std"])
            rows.append(line)
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.caption("Each seed uses a different train/validation/test split, so the spread "
                   "shows how much the results depend on luck.")
    else:
        st.info("Run `python run_multi_seed.py` in the terminal to add this table.")

with tab4:
    st.subheader("Quantum feature map (ZZ feature map, decomposed)")
    st.image("results/quantum_circuit.png")
    st.subheader("Honest limitations")
    st.markdown(
        "- Simulator only (exact statevectors); no real quantum hardware used.\n"
        "- Small training set, because kernel cost grows with training size.\n"
        "- QSVM scoring is much slower than the classical models.\n"
        "- No quantum advantage is claimed; results are an experiment to validate.")
