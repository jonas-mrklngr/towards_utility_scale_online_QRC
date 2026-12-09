"""Files of a hardware run (results/hardware/<name>/): JSON helpers, plan and circuit loading,
shot bit arrays (every readout bit of every shot).
"""

import gzip
import json
import os
from datetime import datetime, timezone

import numpy as np
from qiskit import qpy

from topology import load_fake_backend
from utils import HARDWARE_DIR

OUT_ROOT = HARDWARE_DIR


def outdir(name):
    return os.path.join(OUT_ROOT, name)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=json_default)


def read_json(path):
    with open(path) as f:
        return json.load(f)


def json_default(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (datetime,)):
        return x.isoformat()
    if isinstance(x, (set, frozenset, tuple)):
        return list(x)
    return str(x)


def plan_runs(plan):
    """[{T, washout, n_steps, suffix}] of a plan; old single-T plans have suffix ''."""
    if "runs" in plan:
        return plan["runs"]
    return [dict(T=plan["T"], washout=plan["washout"], n_steps=plan["n_steps"], suffix="")]


def tag(ds, run):
    return f"D{ds}{run['suffix']}"


# ---------------------------------------------------------------------------- bits

def bitarray_bits(bitarray):
    """SamplerV2 BitArray (shots, k*n_steps) -> uint8 bits in clbit order (clbit 0 first)."""
    arr = np.asarray(bitarray.array)
    nb = bitarray.num_bits
    bits = np.unpackbits(arr, axis=-1, bitorder="big")[..., -nb:]
    return bits[..., ::-1]


def save_shots(path, data_bin, patches, n_steps, extra=None):
    """Store the raw packed BitArray bytes of every patch register (lossless, compact).
    data_bin: SamplerV2 DataBin (attributes p<i>) or a dict {"p<i>": BitArray}."""
    store = {}
    for i, P in enumerate(patches):
        ba = data_bin[f"p{i}"] if isinstance(data_bin, dict) else getattr(data_bin, f"p{i}")
        store[f"p{i}_packed"] = np.asarray(ba.array)
        store[f"p{i}_num_bits"] = np.array(ba.num_bits)
        assert ba.num_bits == P["k"] * n_steps
    store["n_steps"] = np.array(n_steps)
    store["meta"] = np.array(json.dumps(extra or {}, default=json_default))
    np.savez_compressed(path, **store)


def load_bits(path, i, k):
    """(shots, n_steps, k) uint8 bits of patch i; bit j of a step = I/O qubit io[j]."""
    z = np.load(path)
    arr, nb, n_steps = z[f"p{i}_packed"], int(z[f"p{i}_num_bits"]), int(z["n_steps"])
    bits = np.unpackbits(arr, axis=-1, bitorder="big")[..., -nb:][..., ::-1]
    return np.ascontiguousarray(bits.reshape(bits.shape[0], n_steps, k))


def load_plan(name):
    d = outdir(name)
    return d, read_json(os.path.join(d, "plan.json"))


def load_circuit(d, tg):
    """tg: tag(ds, run), e.g. 'D101' or 'D101_T150'."""
    with gzip.open(os.path.join(d, f"circuit_{tg}.qpy.gz"), "rb") as f:
        return qpy.load(f)[0]


def calibration_properties(d, ds):
    """(BackendProperties dict, source) of a data seed: at run start > at run > at submit > at plan."""
    jp = os.path.join(d, f"job_D{ds}.json")
    job = read_json(jp) if os.path.exists(jp) else {}
    for key in ("properties_at_run_start", "properties_at_run"):
        if job.get(key):
            return job[key], f"job_D{ds}.json {key}"
    cs = os.path.join(d, "calibration_submit.json")
    if os.path.exists(cs) and read_json(cs).get("properties"):
        return read_json(cs)["properties"], "calibration_submit.json properties"
    cp = os.path.join(d, "calibration_plan.json")  # before the submit: the plan's calibration
    if os.path.exists(cp) and read_json(cp).get("properties"):
        return read_json(cp)["properties"], "calibration_plan.json properties (plan time)"
    raise SystemExit(f"no calibration properties for D{ds} in {d}")


# ---------------------------------------------------------------------- device

FAKE_OF = {"ibm_kingston": "FakeKingston", "ibm_fez": "FakeFez", "ibm_marrakesh": "FakeMarrakesh"}


# ---------------------------------------------------------------------------- backends

def get_backend(name=None, fake=None):
    """Live backend via the saved QiskitRuntimeService account, or a fake backend (offline)."""
    if (name is None) == (fake is None):
        raise ValueError("give exactly one of --backend (live) / --fake (offline)")
    if fake is not None:
        return load_fake_backend(fake)
    from qiskit_ibm_runtime import QiskitRuntimeService
    return QiskitRuntimeService().backend(name)


def calibration_snapshot(backend):
    """Every error / duration in the backend target, plus T1/T2 where available."""
    t = backend.target
    ops = {}
    for name in t.operation_names:
        rows = []
        for qargs, props in (t[name] or {}).items():
            if qargs is None or props is None:
                continue
            rows.append({"qubits": list(qargs), "error": props.error, "duration": props.duration})
        ops[name] = rows
    qubits = []
    for q in range(backend.num_qubits):
        qp = t.qubit_properties[q] if t.qubit_properties else None
        qubits.append({"qubit": q, "t1": getattr(qp, "t1", None), "t2": getattr(qp, "t2", None),
                       "frequency": getattr(qp, "frequency", None)})
    snap = {"backend": backend.name, "num_qubits": backend.num_qubits, "dt": getattr(backend, "dt", None),
            "taken": now(), "operations": ops, "qubits": qubits}
    try:  # live backends: full calibration incl. timestamps
        props = backend.properties()
        if props is not None:
            snap["properties"] = props.to_dict()
    except Exception as err:  # noqa: BLE001 - fake backends / API differences
        snap["properties_error"] = repr(err)
    return snap


GATES_CHECKED = ("sx", "x", "cz", "ecr", "cx")  # the only gates the ISA circuits use


def defective_qubits(backend, gate_threshold=0.05, readout_threshold=0.2, couplers=None):
    """sx/x or 2q (cz/ecr/cx) error >= gate_threshold, or `measure` error >= readout_threshold,
    or the qubit/its gates missing from the target (non-operational). Other target operations
    (measure_2, reset_2, xslow, id, ...) are never used by the circuit and are ignored."""
    t = backend.target
    bad = set()
    for name in t.operation_names:
        if name == "measure":
            thr = readout_threshold
        elif name in GATES_CHECKED:
            thr = gate_threshold
        else:
            continue
        for qargs, props in (t[name] or {}).items():
            if qargs is None or props is None or props.error is None:
                continue
            if couplers is not None and len(qargs) == 2 and frozenset(qargs) not in couplers:
                continue
            if props.error >= thr:
                bad.update(qargs)
    for q in range(backend.num_qubits):
        if (q,) not in (t["measure"] or {}) or (q,) not in (t["sx"] or {}):
            bad.add(q)
    return bad


def patch_couplers(P):
    """Physical couplers the patch's circuit uses: {frozenset(pa, pb)} over its logical edges."""
    return {frozenset((int(P["phys"][a]), int(P["phys"][c]))) for a, c in P["edges"]}


def layout_defects(backend, patches, gate_threshold, readout_threshold):
    """(defective used qubits, flagged only via couplers the patches do not use), both sorted.
    The first is edge-aware: a 2q error counts only on the patches' own couplers."""
    used = {int(q) for P in patches for q in P["phys"]}
    couplers = set().union(*(patch_couplers(P) for P in patches))
    hit = used & defective_qubits(backend, gate_threshold, readout_threshold, couplers=couplers)
    flagged = used & defective_qubits(backend, gate_threshold, readout_threshold)
    return sorted(hit), sorted(flagged - hit)
