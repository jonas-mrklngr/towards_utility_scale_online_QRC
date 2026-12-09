"""Single evaluation entry point (experiments/production.py)."""

import time

import numpy as np
from qiskit.providers.fake_provider import GenericBackendV2

import inputs as data_mod
import observables as fc
import circuit
import simulate
from ipc import IPC
from topology import build_topology


SHOT_MODELS = ("multinomial", "binomial")


def disorder_stats(angles):
    """Realized mean/std of J, h (all bricks) and b (brickwall bricks only)."""
    enc = [v for (role, _), v in angles.items() if role == 0]
    ent = [v for (role, _), v in angles.items() if role == 1]
    Jh = np.concatenate([v[:, :2] for v in enc + ent])
    bb = np.concatenate([v[:, 2] for v in ent]) if ent else np.zeros(0)
    return {"J": (float(Jh[:, 0].mean()), float(Jh[:, 0].std())),
            "h": (float(Jh[:, 1].mean()), float(Jh[:, 1].std())),
            "b": (float(bb.mean()), float(bb.std())) if bb.size else (None, None)}


def sample_shots(model, evs, P, observables, shots, seed):
    """Finite-shot features from the exact run: evs (T, n_obs), P (T, 2^k)."""
    if model == "multinomial":
        return simulate.add_shot_noise_multinomial(P, observables, shots, seed=seed)
    return simulate.add_shot_noise(evs, shots, seed=seed)


def n_reset_qubits(n_qubits, reset_ratio):
    # epsilon guards against e.g. 0.7 * 10 = 6.9999999
    return max(1, int(n_qubits * reset_ratio + 1e-9))


def make_backend(coupling_map, device_backend, noise, backend_seed):
    """noise: 'ideal' -> None; 'device' -> the fake IBM backend if given, else seeded
    GenericBackendV2 on the coupling map."""
    if noise == "ideal":
        return None
    if noise != "device":
        raise ValueError(f"unknown noise {noise!r}")
    if device_backend is not None:
        return device_backend
    return GenericBackendV2(
        num_qubits=coupling_map.size(), coupling_map=coupling_map, seed=backend_seed
    )


def select_reset_qubits(coupling_map, k, placement="kcenter", seed=0):
    if placement == "kcenter":
        return circuit.select_kcenter_qubits(coupling_map, k)
    if placement == "periphery":
        return circuit.select_peripheral_qubits(coupling_map, k)
    if placement == "random":
        rng = np.random.default_rng(seed)
        return sorted(int(q) for q in rng.choice(coupling_map.size(), k, replace=False))
    raise ValueError(f"unknown placement {placement!r}")


def feature_effective_rank(X):
    """Participation ratio (sum s^2)^2 / sum s^4 of the standardized feature matrix
    (1 = all features move together, #features = fully independent features)."""
    std = X.std(axis=0)
    Xc = (X - X.mean(axis=0)) / np.where(std > 0, std, 1.0)
    s2 = np.linalg.svd(Xc, compute_uv=False) ** 2
    return float(s2.sum() ** 2 / (s2**2).sum()) if s2.sum() > 0 else 0.0


def capacity_by_delay(capacities, lags, max_delay, which="max"):
    """{degree: [sum of capacities whose (max|min) input lag == tau, tau = 0..max_delay-1]}.
    max lag = the oldest input a target depends on (memory depth); for degree 1 both agree."""
    idx = 1 if which == "max" else 0
    out = {}
    for d, caps in capacities.items():
        arr = np.zeros(max_delay)
        for c, lag in zip(caps, lags.get(d, [])):
            if lag[idx] < max_delay:
                arr[lag[idx]] += c
        out[d] = [float(x) for x in arr]
    return out


def ipc_metrics(evs, targets, washout, T, max_delay, max_degree, null_targets=None):
    ipc_obj = IPC(evs, targets, washout, T)
    capacities, per_degree, _ = ipc_obj.ipc(max_delay, max_degree, return_ipc=True)
    lags = ipc_obj.capacity_lags
    per_degree = {d: float(v) for d, v in per_degree.items()}
    total = sum(per_degree.values())
    return {
        "ipc_total": total,
        "ipc_normalized": total / evs.shape[1],
        "ipc_linear": per_degree.get(1, 0.0),
        "ipc_nonlinear": total - per_degree.get(1, 0.0),
        "per_degree": per_degree,
        "capacities": {d: [float(c) for c in v] for d, v in capacities.items()},
        "capacity_lags": {d: [list(l) for l in v] for d, v in lags.items()},
        "by_delay": capacity_by_delay(capacities, lags, max_delay, "max"),
        "by_delay_min": capacity_by_delay(capacities, lags, max_delay, "min"),
        "eff_rank": feature_effective_rank(evs[washout : washout + T]),
        "ipc_null": (
            None if null_targets is None
            else _null_ipc(evs, null_targets, washout, T, max_delay, max_degree)
        ),
    }


def _null_ipc(evs, null_targets, washout, T, max_delay, max_degree):
    _, per_degree, _ = IPC(evs, null_targets, washout, T).ipc(
        max_delay, max_degree, return_ipc=True
    )
    return float(sum(per_degree.values())) / evs.shape[1]


METRIC_KEYS = ["ipc_total", "ipc_normalized", "ipc_linear", "ipc_nonlinear", "eff_rank",
               "ipc_null"]


def aggregate_runs(runs):
    """Mean over data seeds (+ std of the normalized IPC)."""
    out = {key: float(np.mean([r[key] for r in runs])) for key in METRIC_KEYS
           if all(r.get(key) is not None for r in runs)}
    out["ipc_normalized_std"] = float(np.std([r["ipc_normalized"] for r in runs]))
    degrees = sorted({d for r in runs for d in r["per_degree"]})
    out["per_degree"] = {
        d: float(np.mean([r["per_degree"].get(d, 0.0) for r in runs])) for d in degrees
    }
    for key in ("by_delay", "by_delay_min"):  # IPC per input delay, mean over runs
        if all(key in r for r in runs):
            out[key] = {d: [float(x) for x in np.mean([r[key][d] for r in runs if d in r[key]],
                                                      axis=0)]
                        for d in degrees if any(d in r[key] for r in runs)}
    return out


def evaluate(
    a_in,
    J,
    h,
    b,
    *,
    topology=None,
    n_qubits=None,
    grid_structure=None,
    backend=None,
    layout_seed=None,
    noise="device",
    backend_seed=1234,
    reset_ratio=None,
    k=None,
    placement="kcenter",
    observables="local2",
    T=3000,
    washout_ratio=0.2,
    data_seeds=(1,),
    shot_budgets=None,
    shot_models=("multinomial",),
    null_check=True,
    simulator_seed=1,
    simulator_seeds=None,
    device="CPU",
    max_delay=30,
    max_degree=5,
    return_evs=False,
    J_std=0.0,
    h_std=0.0,
    b_std=0.0,
    encoding_ratio=None,
    n_enc=None,
):
    """Evaluate one parameter set; metrics are averaged over data_seeds.

    Device: either `backend` (fake IBM backend name/object -> n_qubits patch at a
    layout_seed-random place with the device noise) or `topology` ("grid"/"heavyhex" with
    GenericBackendV2 noise seeded by backend_seed), see src/topology.py::build_topology.

    The reservoir is simulated exactly (density matrix = infinite shots).
    shot_budgets           extra metric sets for these shot numbers,
                           from the same simulation -> out["by_shots"][S].
    shot_models            "multinomial" / "binomial" (str or list), see module docstring.
    null_check             also compute ipc_null against an independent input sequence.
    simulator_seeds        shot_budgets are additionally sampled with each of
                           these seeds from the same simulation -> out["by_sim_seed"][s][S]
                           (first shot model); by_shots keeps using simulator_seed.
    J_std, h_std, b_std    gate-angle disorder (see module docstring); J, h, b are the means.
    encoding_ratio / n_enc fraction / number of the maximal-matching encoding bricks that get
                           the input (spread out, circuit.select_encoding_bricks); n_enc wins,
                           n_enc = max(1, round(ratio * #bricks)). None = all (unchanged).
    """
    shot_budgets = [int(S) for S in (shot_budgets or [])]
    shot_models = [shot_models] if isinstance(shot_models, str) else list(shot_models)
    for m in shot_models:
        if m not in SHOT_MODELS:
            raise ValueError(f"unknown shot model {m!r}, choose from {SHOT_MODELS}")
    t0 = time.perf_counter()
    cmap, phys, device_backend = build_topology(topology, n_qubits, grid_structure, backend,
                                                layout_seed)
    n = cmap.size()
    backend = make_backend(cmap, device_backend, noise, backend_seed)
    # logical -> physical; trivial for GenericBackendV2 built on the sub-graph itself
    layout = phys if (device_backend is not None and backend is not None) else list(range(n))
    if k is None:
        k = n_reset_qubits(n, reset_ratio)
    io = select_reset_qubits(cmap, k, placement, seed=backend_seed)
    n_enc_total = len(circuit.brickwall_layers(cmap)[2][0])
    if n_enc is None and encoding_ratio is not None:
        n_enc = max(1, int(round(float(encoding_ratio) * n_enc_total)))
    if n_enc is not None:
        n_enc = int(n_enc)
        if n_enc == n_enc_total:
            n_enc = None  # all bricks: the default circuit
    measured_obs, _, meta_obs = fc.create_observables(observables, n, io)
    washout = int(washout_ratio * T)
    if washout < max_delay:  # the IPC targets are cyclic shifts: older inputs must exist
        raise ValueError(f"washout {washout} < max_delay {max_delay}: raise T or washout_ratio")
    stds = (float(J_std), float(h_std), float(b_std))
    angles = None
    if any(sd > 0 for sd in stds):
        angles = circuit.brick_angles(T + washout, cmap, J, h, b, stds, backend_seed, phys,
                                      n_enc=n_enc)

    runs, all_evs = [], []
    runs_by_shots = {m: {S: [] for S in shot_budgets} for m in shot_models}
    sim_seeds = [int(s) for s in (simulator_seeds or [])]
    runs_by_sim = {s: {S: [] for S in shot_budgets} for s in sim_seeds}
    for ds in data_seeds:
        u = data_mod.generate_random_sequence(T + washout, dimension=1, seed=ds)
        # independent input of the same length for the null (spurious-capacity) check
        u_null = (
            data_mod.generate_random_sequence(T + washout, dimension=1, seed=10**6 + ds)
            if null_check else None
        )
        qc = circuit.build_circuit(cmap, u, io, a_in, J, h, b, mode="exact",
                                   angles=angles, n_enc=n_enc)
        evs, P, _, _ = simulate.run_exact(
            qc,
            T + washout,
            measured_obs,
            backend,
            initial_layout=layout if backend is not None else None,
            device=device,
            io_physical_qubits=[layout[q] for q in io],
        )
        for m in shot_models:
            for S in shot_budgets:
                evs_S = sample_shots(m, evs, P, measured_obs, S, simulator_seed + ds)
                runs_by_shots[m][S].append(
                    ipc_metrics(evs_S, u, washout, T, max_delay, max_degree, u_null)
                )
        for s in sim_seeds:
            for S in shot_budgets:
                if s == simulator_seed and shot_models:  # identical to by_shots
                    runs_by_sim[s][S].append(runs_by_shots[shot_models[0]][S][-1])
                    continue
                evs_S = sample_shots(shot_models[0], evs, P, measured_obs, S, s + ds)
                runs_by_sim[s][S].append(
                    ipc_metrics(evs_S, u, washout, T, max_delay, max_degree, u_null)
                )
        runs.append(ipc_metrics(evs, u, washout, T, max_delay, max_degree, u_null))
        all_evs.append(evs)

    out = aggregate_runs(runs)
    out["by_shots_model"] = {
        m: {S: aggregate_runs(rs) for S, rs in by_S.items()} for m, by_S in runs_by_shots.items()
    }
    out["by_shots"] = out["by_shots_model"][shot_models[0]] if shot_models else {}
    out["shot_model"] = shot_models[0] if shot_models else None
    if sim_seeds:
        out["by_sim_seed"] = {
            s: {S: aggregate_runs(rs) for S, rs in by_S.items()} for s, by_S in runs_by_sim.items()
        }
    out.update(
        n_qubits=n,
        k=k,
        n_enc=n_enc if n_enc is not None else n_enc_total,
        n_enc_total=n_enc_total,
        n_features=len(measured_obs),
        io_qubits=io,
        physical_qubits=layout,
        device_qubits=phys,  # patch on the device / abstract lattice (None for grid)
        backend=getattr(device_backend, "name", None),
        topology=topology,
        layout_seed=layout_seed,
        param_mean={"J": J, "h": h, "b": b},
        param_std={"J": stds[0], "h": stds[1], "b": stds[2]},
        disorder_seed=backend_seed if angles is not None else None,
        disorder_realized=disorder_stats(angles) if angles is not None else None,
        runs=runs,
        wall_time=time.perf_counter() - t0,
    )
    if return_evs:
        out["evs"] = all_evs
        out["metadata_observables"] = meta_obs
    return out
