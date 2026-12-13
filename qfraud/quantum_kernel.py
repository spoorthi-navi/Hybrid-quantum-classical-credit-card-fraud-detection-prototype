"""Quantum kernel using a Qiskit ZZ feature map.

Kernel value K(a, b) = |<phi(a)|phi(b)>|^2, computed exactly with statevectors.
This is the same quantity Qiskit's FidelityQuantumKernel estimates, but much
faster on a simulator.
"""
import numpy as np
from qiskit.circuit.library import zz_feature_map
from qiskit.quantum_info import Statevector


def build_feature_map(n_qubits=4, reps=2):
    return zz_feature_map(n_qubits, reps=reps)


def encode(X, feature_map):
    """Turn every sample into a quantum state vector."""
    states = []
    for row in X:
        circuit = feature_map.assign_parameters(row)
        states.append(Statevector(circuit).data)
    return np.array(states)


def kernel_matrix(states_a, states_b):
    overlap = states_a.conj() @ states_b.T
    return np.abs(overlap) ** 2
