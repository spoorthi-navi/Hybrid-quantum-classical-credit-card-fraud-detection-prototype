# Hybrid Quantum–Classical Credit Card Fraud Detection

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Qiskit](https://img.shields.io/badge/Qiskit-quantum%20kernel-6929C4)
![scikit-learn](https://img.shields.io/badge/scikit--learn-baselines-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-demo%20UI-FF4B4B?logo=streamlit&logoColor=white)

**Does a quantum kernel help detect credit card fraud?** This project builds a Quantum SVM (QSVM) fraud detector, scores every transaction with a fraud label and a risk score, and benchmarks it **fairly** against two classical models on the same data.

> Built for **CODERED’26** · Track 5 · Problem Statement 07 · Team **Silicon Symphony**

![Dashboard](docs/dashboard.png)

---

## Why this project

- Fraud is rare: about **0.17%** of transactions in the dataset we use. A model that always says "legitimate" is 99.8% accurate and catches nothing, so we judge models on **recall, precision, F1 and PR-AUC**.
- Fraud patterns are subtle and non-linear, which is where kernel methods are interesting.
- Quantum results are easy to over-claim. We treat quantum performance as **an experiment to validate**, and report what we measure, including the unflattering parts.

## How it works

```mermaid
flowchart LR
    A[Data<br/>284,807 transactions] --> B[Prepare<br/>split, scale]
    B --> C[Reduce<br/>PCA or feature selection<br/>to 4 features]
    C --> D[Encode<br/>ZZ quantum feature map]
    D --> E[QSVM<br/>quantum kernel + SVM]
    E --> F[Evaluate<br/>metrics + risk score]
    style D fill:#ED2024,color:#fff
    style E fill:#ED2024,color:#fff
```

1. **Reduce:** the ~29 transaction features are squeezed to 4 numbers (one per qubit) with PCA or by keeping the 4 most informative original features.
2. **Encode:** each transaction becomes a quantum state using Qiskit's ZZ feature map. The 4 numbers are rotation angles; gates between qubits combine pairs of features.
3. **Kernel:** two transactions are compared by the overlap of their quantum states, `K(a, b) = |⟨φ(a)|φ(b)⟩|²`.
4. **Classify:** a classical SVM takes that similarity table (a precomputed kernel) and learns the fraud boundary.
5. **Score:** each model outputs a decision and a **0–1 risk score** (0.5 is the model's decision threshold).

Everything runs on a **simulator** (exact statevectors). No quantum hardware is used.

## Results

Real data (Kaggle ULB Credit Card Fraud), single run, seed 42. All three models train on the **same 300 balanced samples** (150 fraud, 150 legitimate) and are tested on the **same 85,443 held-out transactions** (148 are fraud).

| Model | Precision | Recall | F1 | PR-AUC | Frauds caught | Missed | False alarms | Scoring time |
|---|---|---|---|---|---|---|---|---|
| **QSVM** | 0.202 | 0.459 | 0.281 | 0.213 | 68 | 80 | 268 | ~155 s |
| RBF-SVM | 0.429 | 0.243 | 0.310 | **0.292** | 36 | 112 | 48 | ~3.2 s |
| Random Forest | 0.339 | **0.561** | **0.422** | 0.238 | 83 | 65 | 162 | ~0.5 s |

**What this tells us**

- **No quantum advantage observed.** Random Forest is best overall on F1 and recall.
- QSVM catches more fraud than the RBF-SVM (recall 0.46 vs 0.24) but raises more false alarms.
- QSVM is much slower to score, because every transaction needs its own quantum state simulation.
- Caveats: one run, only 300 training samples, 4 qubits, and PCA keeps just 17.5% of the variance. Differences between models are small relative to the noise in a single split. `run_multi_seed.py` repeats the experiment over several splits to measure that spread.

<p align="center">
  <img src="results/confusion_matrices.png" width="48%" alt="Confusion matrices">
  <img src="results/pr_curves.png" width="48%" alt="Precision-recall curves">
</p>

## The demo app

A Streamlit dashboard with five tabs:

| Tab | What it shows |
|---|---|
| **Results** | Metrics table, confusion matrices, precision–recall curves |
| **Try a transaction** | Load a real unseen transaction, edit any value, and see each model's risk score and decision live |
| **Risk review** | The 20 highest-risk transactions per model, like an analyst review queue |
| **Multi-seed** | Mean ± spread over several random splits (PCA vs feature selection) |
| **Circuit & limitations** | The decomposed quantum circuit and an honest list of limits |

![Live scoring](docs/live_scoring.png)

## Quick start

```bash
# 1. Install
pip install -r requirements.txt

# 2. (Recommended) add the real dataset, see "Data" below

# 3. Run the full benchmark (trains models, saves results/ and the live demo model)
python run_experiment.py

# 4. Launch the demo
streamlit run app.py
```

On Windows, if `python` isn't recognised, use `py` instead (for example `py -m streamlit run app.py`).

Optional extras:

```bash
python run_multi_seed.py 3     # repeat over 3 random splits, PCA vs feature selection (slow)
python test_numpy_state.py     # checks the live-demo circuit against Qiskit (should print PASS)
```

Allow about **5 minutes** for `run_experiment.py` on the full dataset. Most of that is QSVM scoring 85,000 test transactions.

## Data

1. Download **Credit Card Fraud Detection** (ULB) from Kaggle: `creditcard.csv` (284,807 rows, 31 columns, 0.173% fraud).
2. Create a `data` folder in the project root and place the file at `data/creditcard.csv`.

The CSV is not included in this repo (150 MB). **Without it, the code generates a synthetic look-alike dataset** so everything still runs, and the app shows a warning. Results on synthetic data are not real-world results.

## Project structure

```
├── app.py                # Streamlit demo (5 tabs)
├── data.py               # load data, split, scale, reduce (PCA / feature selection), balance
├── quantum_kernel.py     # ZZ feature map -> quantum states -> kernel matrix
├── models.py             # QSVM, RBF-SVM, Random Forest
├── evaluate.py           # threshold tuning, metrics, risk scores, plots
├── predictor.py          # live scoring of a single transaction
├── run_experiment.py     # runs the whole benchmark once
├── run_multi_seed.py     # repeats it over several seeds
├── test_numpy_state.py   # NumPy circuit vs Qiskit check
├── requirements.txt
├── docs/                 # README images
└── results/              # generated metrics, plots, circuit diagram
```

## Design choices for a fair comparison

- **Same data for every model:** same training samples, same untouched test set that keeps the real imbalance.
- **No leakage:** scaling, PCA / feature selection and balancing are fit on training data only.
- **Tuning only on validation data:** the decision threshold is chosen on a validation split, and the test set is scored once.
- **Balanced training, realistic testing:** the training set is undersampled to 50/50; the test set is not.
- **Equivalent live circuit:** the live-scoring tab uses an exact NumPy version of the same ZZ circuit, verified against Qiskit's statevectors (error around 1e-14). Training and evaluation use Qiskit.

## Limitations

- Simulator only; no noise, no real quantum hardware.
- Small training set (300) and 4 qubits, because simulation cost grows quickly with both.
- QSVM scoring is slow compared with classical models.
- The headline numbers come from a single split. Use `run_multi_seed.py` for a spread.
- This is a research prototype, not a production fraud system. It needs large-scale validation and a security review before any real use.

## Roadmap

1. Scale and tune: 500–1,000 training samples, multi-seed comparison, tune qubits / depth / `C` on validation data.
2. Add realism: noisy simulation (Qiskit Aer noise models), other feature maps and kernels, more datasets.
3. Real hardware: small circuits on IBM Quantum with error mitigation.
4. Pilot: analyst feedback on the risk queue, a privacy and security review, a batch-scoring API.

## Team

**Silicon Symphony**: Sneha Sebastian (Team Leader), Spoorthi N, Soni Taj

## Acknowledgements

Dataset: [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), Worldline and the Machine Learning Group of ULB. Built with [Qiskit](https://qiskit.org), [scikit-learn](https://scikit-learn.org) and [Streamlit](https://streamlit.io).