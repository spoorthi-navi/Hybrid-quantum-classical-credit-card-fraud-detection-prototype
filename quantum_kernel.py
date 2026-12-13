"""Quantum kernel using a Qiskit ZZ feature map.

Kernel value K(a, b) = |<phi(a)|phi(b)>|^2, computed exactly with statevectors.
This is the same quantity Qiskit's FidelityQuantumKernel estimates, but much
faster on a simulator.
"""
import numpy as np
from joblib import Parallel, delayed
from qiskit.circuit.library import zz_feature_map
from qiskit.quantum_info import Statevector


def build_feature_map(n_qubits=4, reps=2):
    return zz_feature_map(n_qubits, reps=reps)


def encode_chunk(X, feature_map):
    """Turn a block of samples into quantum state vectors (one by one)."""
    states = []
    for row in X:
        circuit = feature_map.assign_parameters(row)
        states.append(Statevector(circuit).data)
    return np.array(states)


def encode(X, feature_map, n_jobs=-1):
    """Encode all samples. Big inputs are split into chunks and run on all CPU cores."""
    if len(X) < 1000:
        return encode_chunk(X, feature_map)
    chunks = np.array_split(X, 32)
    jobs = []
    for chunk in chunks:
        jobs.append(delayed(encode_chunk)(chunk, feature_map))
    parts = Parallel(n_jobs=n_jobs)(jobs)
    return np.vstack(parts)


def kernel_matrix(states_a, states_b):
    overlap = states_a.conj() @ states_b.T
    return np.abs(overlap) ** 2
