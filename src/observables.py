"""Readout features: Z-products on the reset qubits."""

from itertools import combinations

from qiskit.quantum_info import SparsePauliOp


def create_all_z_observables(num_qubits: int, measured_qubits: list) -> tuple:
    list_observables = []
    meta_observables = []
    list_measured_observables = []
    num_measured_qubits = len(measured_qubits)
    measured_qubits = tuple(measured_qubits)
    for k in range(1, len(measured_qubits) + 1):
        for subset in combinations(measured_qubits, k):
            pauli_obs = ["I"] * num_qubits
            pauli_obs_measured = ["I"] * num_measured_qubits
            for idx, q in enumerate(subset):
                pauli_obs[q] = "Z"
                index_value = measured_qubits.index(q)
                pauli_obs_measured[index_value] = "Z"
            pauli_string = "".join(pauli_obs[::-1])
            pauli_string_measured = "".join(pauli_obs_measured[::-1])
            observable = SparsePauliOp.from_list([(pauli_string, 1.0)])
            observable_measured = SparsePauliOp.from_list(
                [(pauli_string_measured, 1.0)]
            )
            list_observables.append(observable)
            list_measured_observables.append(observable_measured)
            meta_observables.append(
                {
                    "k": k,
                    "qubits": subset,
                    "pauli_str": pauli_string,
                    "measured_pauli_string": pauli_string_measured,
                }
            )
    return list_measured_observables, list_observables, meta_observables


def create_local_z_observables(
    num_qubits: int, measured_qubits: list, max_locality: int = 2
) -> tuple:
    """Like create_all_z_observables, but only Z-products on <= max_locality qubits.

    k measured qubits -> k + k(k-1)/2 features for max_locality=2 (scales to large k,
    unlike the 2^k - 1 of create_all_z_observables). Same return triple and ordering.
    """
    measured_qubits = tuple(measured_qubits)
    m = len(measured_qubits)
    measured, full, meta = [], [], []
    for k in range(1, min(max_locality, m) + 1):
        for subset in combinations(measured_qubits, k):
            pauli = ["I"] * num_qubits
            pauli_m = ["I"] * m
            for q in subset:
                pauli[q] = "Z"
                pauli_m[measured_qubits.index(q)] = "Z"
            s, s_m = "".join(pauli[::-1]), "".join(pauli_m[::-1])
            full.append(SparsePauliOp.from_list([(s, 1.0)]))
            measured.append(SparsePauliOp.from_list([(s_m, 1.0)]))
            meta.append(
                {"k": k, "qubits": subset, "pauli_str": s, "measured_pauli_string": s_m}
            )
    return measured, full, meta


def create_observables(kind: str, num_qubits: int, measured_qubits: list) -> tuple:
    """kind = 'all' (2^k - 1 Z-products) or 'local<L>', e.g. 'local2'."""
    if kind == "all":
        return create_all_z_observables(num_qubits, measured_qubits)
    if kind.startswith("local"):
        return create_local_z_observables(
            num_qubits, measured_qubits, max_locality=int(kind[len("local") :])
        )
    raise ValueError(f"unknown observable set {kind!r}")

