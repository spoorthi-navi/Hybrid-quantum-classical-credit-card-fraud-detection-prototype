"""Live scoring of one transaction with the trained models."""
import numpy as np
import joblib
from quantum_kernel import kernel_matrix


def load_bundle(path="results/model_bundle.joblib"):
    return joblib.load(path)


def numpy_state(x, n_qubits, reps):
    """Exact state of Qiskit's ZZ feature map, written with plain NumPy.

    Each repetition = Hadamard on every qubit, then a phase on every basis state:
      2*x_i                    for every qubit i that is |1>
      2*(pi-x_i)*(pi-x_j)      for every pair i<j whose bits differ (CX-P-CX)
    This is checked against Qiskit's own Statevector in test_numpy_state.py.
    It lets the live demo score a transaction without building a Qiskit circuit.
    """
    size = 2 ** n_qubits
    hadamard = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2.0)
    big_h = np.array([[1.0]])
    for _ in range(n_qubits):
        big_h = np.kron(hadamard, big_h)

    phase = np.zeros(size)
    for index in range(size):
        total = 0.0
        for i in range(n_qubits):
            bit_i = (index >> i) & 1
            if bit_i == 1:
                total += 2.0 * x[i]
            for j in range(i + 1, n_qubits):
                bit_j = (index >> j) & 1
                if bit_i != bit_j:
                    total += 2.0 * (np.pi - x[i]) * (np.pi - x[j])
        phase[index] = total
    diag = np.exp(1j * phase)

    state = np.zeros(size, dtype=complex)
    state[0] = 1.0
    for _ in range(reps):
        state = big_h @ state
        state = diag * state
    return state


def reduce_values(values, pipeline):
    """Raw feature values -> the n_qubits numbers in [0, pi] the circuit uses."""
    x = np.array(values, dtype=float).reshape(1, -1)
    x = pipeline["scaler"].transform(x)
    x = pipeline["reducer"].transform(x)
    x = pipeline["minmax"].transform(x)
    return np.clip(x, 0, np.pi)


def risk_from_score(score, threshold, spread):
    if spread == 0:
        spread = 1.0
    z = (score - threshold) / spread
    z = min(max(float(z), -50.0), 50.0)
    return 1.0 / (1.0 + np.exp(-z))


def score_all(values, bundle):
    """Returns one dict per model: score, risk (0-1) and the decision."""
    x = reduce_values(values, bundle["pipeline"])
    out = []
    for name in bundle["models"]:
        b = bundle["models"][name]
        if b["kind"] == "qsvm":
            state = numpy_state(x[0], b["n_qubits"], b["reps"])
            k = kernel_matrix(state.reshape(1, -1), b["s_train"])
            score = float(b["clf"].decision_function(k)[0])
        elif b["kind"] == "rbf":
            score = float(b["clf"].decision_function(x)[0])
        else:
            score = float(b["clf"].predict_proba(x)[0, 1])
        risk = risk_from_score(score, b["threshold"], b["val_std"])
        decision = "Legit"
        if score >= b["threshold"]:
            decision = "Fraud"
        out.append({"model": name, "score": score, "risk": risk, "decision": decision})
    return out, x[0]
