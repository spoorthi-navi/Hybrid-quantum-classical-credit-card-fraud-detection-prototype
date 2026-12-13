# Hybrid Quantum-Classical Credit Card Fraud Detection
Team Silicon Symphony | CODERED'26 | Track 5, PS 07

## Pipeline
Data -> Prepare (scale, stratified split) -> Reduce (PCA) -> Encode (ZZ feature map)
-> QSVM (quantum kernel) -> Evaluate (precision, recall, F1, PR-AUC, confusion matrix)

QSVM is compared with an RBF-SVM and a Random Forest on the same held-out test set.

## Run
    pip install -r requirements.txt
    python run_experiment.py      # one run: metrics, plots, circuit, top-20 risk table
    python run_multi_seed.py      # 5 seeds, PCA vs feature selection, mean +/- std
    streamlit run app.py          # demo UI

## Data
Download the Kaggle "Credit Card Fraud Detection" (ULB) creditcard.csv and place it in data/.
Without it, a synthetic look-alike dataset is generated automatically (not real results).

## Files
- data.py            load + preprocess (split, scale, PCA, balance train set only)
- quantum_kernel.py  ZZ feature map and kernel K(a,b) = |<phi(a)|phi(b)>|^2
- models.py          QSVM, RBF-SVM, Random Forest
- evaluate.py        threshold tuning on validation only, metrics, plots
- run_experiment.py  runs everything
- app.py             Streamlit demo

## Limitations
Simulator only, small training set, no quantum advantage claimed.
