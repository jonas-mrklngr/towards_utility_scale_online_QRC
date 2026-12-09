"""analyze: features (Z, ZZ means over shots) from the shot bits, optional readout mitigation,
and the IPC per PUB, patch and shot budget.
"""

import os

import networkx as nx
import numpy as np

from evaluate import ipc_metrics
from hw_storage import (
    load_bits, load_plan, now, plan_runs, read_json, tag, write_json,
)


# ---------------------------------------------------------------------------- features

def feature_sets(P, kinds):
    """{kind: (singles idx, pairs [(i, j)])} over the patch's I/O index 0..k-1.
    local1, local2 (all pairs, = src/observables.py ordering), dist<d> (pairs within graph
    distance d in the patch)."""
    k = P["k"]
    G = nx.Graph(P["edges"])
    io = P["io"]
    allpairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
    out = {}
    for kind in kinds:
        if kind == "local1":
            out[kind] = allpairs[:0]
        elif kind == "local2":
            out[kind] = allpairs
        elif kind.startswith("dist"):
            d = int(kind[4:])
            sp = dict(nx.all_pairs_shortest_path_length(G, cutoff=d))
            out[kind] = [(i, j) for i, j in allpairs if io[j] in sp.get(io[i], {})]
        else:
            raise ValueError(f"unknown feature set {kind!r}")
    return out


def features_from_bits(bits, pairs, block=256):
    """bits (S, n_steps, k) -> (n_steps, k + len(pairs)): <Z_i>, <Z_i Z_j> over the shots."""
    S, n_steps, k = bits.shape
    pi = np.array([p[0] for p in pairs], dtype=int)
    pj = np.array([p[1] for p in pairs], dtype=int)
    out = np.empty((n_steps, k + len(pairs)))
    for t0 in range(0, n_steps, block):
        z = 1.0 - 2.0 * bits[:, t0:t0 + block, :].astype(np.float32)  # (S, B, k)
        out[t0:t0 + block, :k] = z.mean(axis=0)
        if len(pairs):
            zz = np.einsum("sbi,sbj->bij", z, z, optimize=True) / S  # (B, k, k)
            out[t0:t0 + block, k:] = zz[:, pi, pj]
    return out


def _props_readout(props, qubits):
    """(e0, e1) per qubit from a BackendProperties dict: e0 = P(1|0) = prob_meas1_prep0,
    e1 = P(0|1) = prob_meas0_prep1 (fallback: symmetric readout_error)."""
    e0, e1 = [], []
    for q in qubits:
        row = {x["name"]: x["value"] for x in props["qubits"][q]}
        sym = row.get("readout_error")
        a, b = row.get("prob_meas1_prep0", sym), row.get("prob_meas0_prep1", sym)
        if a is None or b is None:
            raise KeyError(f"no readout error for qubit {q}")
        e0.append(float(a))
        e1.append(float(b))
    return np.array(e0), np.array(e1)


def _target_readout(snap, qubits):
    """Symmetric (e, e) per qubit from a calibration_snapshot's target `measure` errors."""
    err = {tuple(r["qubits"]): r["error"] for r in snap["operations"]["measure"]}
    e = np.array([float(err[(q,)] or 0.0) for q in qubits])
    return e, e.copy()


def readout_errors(d, ds, source, qubits):
    """Per-qubit readout errors for the mitigation, and where they came from.
    hw : properties at run start (job_D<ds>.json) > job.properties() > calibration_submit.json.
    sim: the target `measure` error of calibration_plan.json = the symmetric readout error Aer's
         fake-device noise model applies."""
    if source == "sim":
        return (*_target_readout(read_json(os.path.join(d, "calibration_plan.json")), qubits),
                "calibration_plan.json target measure (symmetric, = Aer noise model)")
    jp = os.path.join(d, f"job_D{ds}.json")
    job = read_json(jp) if os.path.exists(jp) else {}
    for key in ("properties_at_run_start", "properties_at_run"):
        if job.get(key):
            try:
                return (*_props_readout(job[key], qubits), f"job_D{ds}.json {key}")
            except (KeyError, IndexError, TypeError):
                pass
    cs = os.path.join(d, "calibration_submit.json")
    if os.path.exists(cs):
        snap = read_json(cs)
        if snap.get("properties"):
            return (*_props_readout(snap["properties"], qubits), "calibration_submit.json properties")
        return (*_target_readout(snap, qubits), "calibration_submit.json target measure")
    raise SystemExit(f"no readout calibration found for D{ds}")


def mitigate_features(X, k, pairs, e0, e1):
    """Invert independent per-qubit readout errors on <Z_i>, <Z_i Z_j> (columns as
    features_from_bits). Measured z~ = a + c z with a = e1 - e0, c = 1 - e0 - e1 per qubit:
        <z_i>      = (<z~_i> - a_i) / c_i
        <z_i z_j>  = (<z~_i z~_j> - a_i a_j - a_i c_j <z_j> - c_i a_j <z_i>) / (c_i c_j)
    An invertible affine map on span{1, Z_i, Z_i Z_j}: the IPC (linear readout with bias)
    is unchanged; only the feature values move."""
    a, c = e1 - e0, 1.0 - e0 - e1
    Y = np.empty_like(X, dtype=np.float64)
    Y[:, :k] = (X[:, :k] - a) / c
    for col, (i, j) in enumerate(pairs, start=k):
        Y[:, col] = (X[:, col] - a[i] * a[j] - a[i] * c[j] * Y[:, j] - c[i] * a[j] * Y[:, i]) / (c[i] * c[j])
    return Y


def cmd_analyze(o):
    d, plan = load_plan(o.name)
    prefix = "" if o.source == "hw" else "sim_"
    inputs = np.load(os.path.join(d, "inputs.npz"))
    results, mitigation = [], {}
    for ds in plan["data_seeds"]:
        for r in plan_runs(plan):
            tg = tag(ds, r)
            T, washout = r["T"], r["washout"]
            path = os.path.join(d, f"{prefix}shots_{tg}.npz")
            if not os.path.exists(path):
                print(f"{tg}: no {prefix}shots file")
                continue
            u, u_null = inputs[f"u_{tg}"], inputs[f"u_null_{tg}"]
            max_delay = min(o.max_delay, max(1, washout))  # IPC needs washout >= max_delay
            feats_store, mit_store = {}, {}
            for i, P in enumerate(plan["patches"]):
                bits = load_bits(path, i, P["k"])
                S_all = bits.shape[0]
                kinds = o.feature_sets or (["local2"] if P["k"] <= 12 else ["local1", "dist2", "local2"])
                fsets = feature_sets(P, kinds)
                if o.mitigate:
                    e0, e1, src = readout_errors(d, ds, o.source, P["io_phys"])
                    mitigation[f"{tg}_p{i}"] = dict(io_phys=P["io_phys"], e0=e0.tolist(),
                                                    e1=e1.tolist(), source=src)
                    print(f"{tg} {P['label']}: readout mitigation from {src}: "
                          f"e0={np.round(e0, 4).tolist()} e1={np.round(e1, 4).tolist()}")
                subsets = sorted({min(S, S_all) for S in (o.shot_subsets or [S_all])})
                for S in subsets:
                    for kind, pairs in fsets.items():
                        X = features_from_bits(bits[:S], pairs)
                        variants = [("raw", X)]
                        if o.mitigate:
                            variants.append(("mitigated", mitigate_features(X, P["k"], pairs, e0, e1)))
                        for mode, Xv in variants:
                            if S == subsets[-1]:  # features of the largest S analysed
                                (feats_store if mode == "raw" else mit_store)[f"p{i}_{kind}"] = \
                                    Xv.astype(np.float32)
                            m = ipc_metrics(Xv, u, washout, T, max_delay, o.max_degree, u_null)
                            m.pop("capacities", None)
                            m.pop("capacity_lags", None)
                            results.append(dict(data_seed=ds, T=T, patch=i, label=P["label"],
                                                reservoir_class=P.get("reservoir_class"), n=P["n"],
                                                k=P["k"], features=kind, readout=mode,
                                                n_features=Xv.shape[1], shots=S, max_delay=max_delay,
                                                feature_mean_abs=float(np.abs(Xv[washout:]).mean()),
                                                **m))
                            print(f"{tg} {P['label']:>10} S={S:>5} {kind:>6} {mode:>9} "
                                  f"({Xv.shape[1]} feat): IPCn {m['ipc_normalized']:.3f} total "
                                  f"{m['ipc_total']:.2f} lin {m['ipc_linear']:.2f} null {m['ipc_null']:.3f}")
            np.savez_compressed(os.path.join(d, f"features_{o.source}_{tg}.npz"), **feats_store)
            if mit_store:
                np.savez_compressed(os.path.join(d, f"features_{o.source}_mit_{tg}.npz"), **mit_store)
    write_json(os.path.join(d, f"analysis_{o.source}.json"),  # max_delay used: per result
               dict(created=now(), source=o.source, max_delay_requested=o.max_delay,
                    max_degree=o.max_degree,
                    mitigation=mitigation, results=results))

