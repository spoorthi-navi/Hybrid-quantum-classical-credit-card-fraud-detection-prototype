"""Checks that the NumPy circuit matches Qiskit's ZZ feature map exactly."""
import numpy as np
from quantum_kernel import build_feature_map, encode_chunk
from predictor import numpy_state

rng = np.random.RandomState(1)
worst = 0.0
for n_qubits in [2, 3, 4, 5, 6]:
    for reps in [1, 2, 3]:
        fm = build_feature_map(n_qubits, reps)
        for _ in range(5):
            x = rng.uniform(0, np.pi, n_qubits)
            q = encode_chunk(x.reshape(1, -1), fm)[0]
            n = numpy_state(x, n_qubits, reps)
            overlap = abs(np.vdot(q, n)) ** 2
            worst = max(worst, abs(1.0 - overlap))
print("largest |1 - fidelity| over all tests: %.2e" % worst)
print("PASS" if worst < 1e-9 else "FAIL")
