"""Simulation of the OLP circuit with Qiskit Aer."""

import time
from copy import deepcopy

import numpy as np
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_aer.library import SaveProbabilities


def z_signs(observables, num_qubits):
    """(num_obs, 2**num_qubits) matrix of Z-eigenvalues, so that <O> = signs @ p."""
    idx = np.arange(2**num_qubits)
    bits = (idx[:, None] >> np.arange(num_qubits)) & 1  # bits[b, q] = bit of qubit q
    signs = []
    for observable in observables:
        label = observable.paulis[0].to_label()[::-1]  # label[q] belongs to qubit q
        mask = np.array([p == "Z" for p in label])
        signs.append((-1) ** bits[:, mask].sum(axis=1))
    return np.array(signs)


def _pass_manager(backend, initial_layout):
    """Same transpilation for both runs; save_probabilities is added to the target."""
    if backend is None:
        return generate_preset_pass_manager(optimization_level=1, seed_transpiler=0)
    target = deepcopy(backend.target)
    target.add_instruction(SaveProbabilities, name="save_probabilities")
    return generate_preset_pass_manager(
        optimization_level=1,
        target=target,
        initial_layout=initial_layout,
        seed_transpiler=0,
    )


def make_simulator(backend=None, method="automatic", device="CPU", **options):
    """AerSimulator (noisy if backend is given). method: automatic / statevector /
    density_matrix / matrix_product_state; device: CPU / GPU (needs qiskit-aer-gpu)."""
    kw = dict(method=method, device=device, **options)
    return AerSimulator.from_backend(backend, **kw) if backend else AerSimulator(**kw)


def readout_error_probs(backend, physical_qubits):
    """Symmetric readout-error probability per reset qubit from backend.target['measure']."""
    eps = []
    for q in physical_qubits:
        props = backend.target["measure"].get((q,))
        eps.append(props.error if props is not None and props.error else 0.0)
    return np.array(eps)


def apply_readout_error(P, eps):
    """Apply independent symmetric bit-flip readout errors to marginals P (T, 2^k).

    Bit q of the probability index belongs to the q-th reset qubit (eps[q])."""
    k = len(eps)
    P = P.reshape(P.shape[0], *([2] * k)) 
    for q, e in enumerate(eps):
        if e == 0:
            continue
        A = np.array([[1 - e, e], [e, 1 - e]])
        axis = k - q
        P = np.moveaxis(np.tensordot(P, A, axes=([axis], [1])), -1, axis)
    return P.reshape(P.shape[0], -1)


def run_exact(
    qc_exact,
    num_timesteps,
    measured_observables,
    backend=None,
    initial_layout=None,
    device="CPU",
    io_physical_qubits=None,
):
    """Infinite-shot OLP: one density-matrix shot, reset-qubit marginals saved per step.

    qc_exact must be built with build_circuit(..., mode="exact"). measured_observables act
    on the k reset qubits (first element of create_*_observables). If io_physical_qubits is
    given (and a backend), the backend's readout error is applied analytically so that the
    result matches the shot-averaged noisy OLP.
    Returns (expectation_values (T, n_obs), P (T, 2^k) joint reset probabilities incl. readout
    error, transpilation_time, simulation_time).
    """
    simulator = make_simulator(backend, method="density_matrix", device=device)
    pm = _pass_manager(backend, initial_layout)
    start = time.perf_counter()
    scheduled_qc = pm.run(qc_exact)
    transpilation_time = time.perf_counter() - start
    start = time.perf_counter()
    data = simulator.run(scheduled_qc, shots=1).result().data(0)
    simulation_time = time.perf_counter() - start
    P = np.array([data[f"p_{t}"] for t in range(num_timesteps)])
    if backend is not None and io_physical_qubits is not None:
        P = apply_readout_error(P, readout_error_probs(backend, io_physical_qubits))
    k = int(np.log2(P.shape[1]))
    expectation_values = P @ z_signs(measured_observables, k).T
    return expectation_values, P, transpilation_time, simulation_time


def add_shot_noise(expectation_values, shots, seed=None):
    """Independent binomial finite-shot model: each <Z...> = 1 - 2 p -> 1 - 2 Binomial(S, p)/S.

    Draws independent noise per feature, so it misses the covariance between features of
    one step that share the same shots. Validation against the true shot-based OLP
    showed it underestimates the nonlinear IPC; use
    add_shot_noise_multinomial instead."""
    rng = np.random.default_rng(seed)
    p = np.clip((1 - expectation_values) / 2, 0, 1)
    return 1 - 2 * rng.binomial(shots, p) / shots


def add_shot_noise_multinomial(P, observables, shots, seed=None):
    """Correlated finite-shot model: draw S bitstrings of the k reset qubits per time step
    from the joint distribution P (T, 2^k) and compute all features from the same counts.

    This is the exact single-step statistics of the OLP (features of one step share the
    shots, Cov(O_a, O_b) = (<O_a O_b> - <O_a><O_b>) / S). Correlations between time
    steps from shared trajectories are ignored."""
    rng = np.random.default_rng(seed)
    P = np.clip(P, 0, None)
    P = P / P.sum(axis=1, keepdims=True)
    k = int(np.log2(P.shape[1]))
    P_hat = rng.multinomial(shots, P) / shots
    return P_hat @ z_signs(observables, k).T
