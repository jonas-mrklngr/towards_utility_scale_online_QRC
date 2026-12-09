"""plan / simulate: reservoir patches on the chip, logical and ISA circuits (transpiled in
chunks, optional local dynamical decoupling), IBM job limits and the QPU-time estimate; Aer
simulation of the stored ISA circuits as an end-to-end test.
"""

import gzip
import json
import os
import resource
import time

import networkx as nx
import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, qpy
from qiskit.transpiler import generate_preset_pass_manager

import circuit
import inputs as data_mod
from evaluate import n_reset_qubits, select_io_qubits
from hw_storage import (
    FAKE_OF, calibration_snapshot, defective_qubits, get_backend, layout_defects, load_circuit,
    load_plan, now, outdir, plan_runs, save_shots, tag, write_json,
)
from topology import (_undirected_graph, bfs_subgraph_nodes, device_subgraph, load_fake_backend)
from utils import layout_label

MAX_2Q_PER_JOB = 5_000_000
MAX_INSTR_PER_QUBIT = 26_800_000
MAX_EXECUTIONS = 10_000_000


# ---------------------------------------------------------------------------- layouts

def candidate_patches(full_cmap, n, prefer, max_seed, bad):
    """Distinct defect-free BFS patches in layout-seed order (prefer first): [(seed, phys)]."""
    seen, out = set(), []
    for L in list(prefer) + [s for s in range(1, max_seed + 1) if s not in prefer]:
        p = tuple(bfs_subgraph_nodes(full_cmap, n, seed=L) if L is not None
                  else bfs_subgraph_nodes(full_cmap, n))
        if p in seen:
            continue
        seen.add(p)
        if not set(p) & bad:
            out.append((L, p))
    return out


def pack_patches(cands, G, n_prefer, max_patches=None, restarts=300, seed=0):
    """Greedy disjoint packing with a one-qubit gap (no coupler between two patches).

    The first n_prefer candidates are tried first, in order; the rest in random orders
    (restarts); keeps the packing with the most patches (ties: lower seeds)."""
    rng = np.random.default_rng(seed)
    head, tail = cands[:n_prefer], cands[n_prefer:]
    best = None
    for r in range(restarts):
        order = head + ([tail[i] for i in rng.permutation(len(tail))] if r else tail)
        blocked, chosen = set(), []
        for L, p in order:
            if max_patches is not None and len(chosen) >= max_patches:
                break
            if blocked & set(p):
                continue
            chosen.append((L, p))
            for q in p:
                blocked.add(q)
                blocked.update(G.neighbors(q))
        score = (len(chosen), -sum(-1 if L is None else L for L, _ in chosen))
        if best is None or score > best[0]:
            best = (score, chosen)
    return best[1]


def make_patches(o, backend, bad):
    """List of patch dicts: label, layout_seed, phys, edges (logical), io (logical), k."""
    full = backend.coupling_map
    G = _undirected_graph(full)
    patches = []
    if o.layout == "patches":
        cands = candidate_patches(full, o.n_qubits, o.prefer, o.max_seed, bad)
        n_pref = sum(1 for L, _ in cands if L in o.prefer)
        chosen = pack_patches(cands, G, n_pref, o.max_patches)
        for L, p in chosen:
            cmap, phys = device_subgraph(o.n_qubits, full, seed=L)  # exactly as evaluate()
            assert tuple(phys) == tuple(p)
            patches.append(dict(label=f"L{layout_label(L)}", layout_seed=L, cmap=cmap, phys=list(phys)))
    else:
        Gg = G.copy()
        Gg.remove_nodes_from(bad)
        n_max = max(len(c) for c in nx.connected_components(Gg))
        n = n_max if o.n_qubits is None else o.n_qubits
        if n > n_max:
            raise SystemExit(f"--n_qubits {n} > {n_max} (largest defect-free connected region)")
        cmap, phys = device_subgraph(n, full, exclude=sorted(bad))
        patches.append(dict(label=f"single{n}", layout_seed=None, cmap=cmap, phys=list(phys)))
    for P in patches:
        n = P["cmap"].size()
        k = o.k if o.k is not None else n_reset_qubits(n, o.reset_ratio)
        P["k"] = k
        P["n"] = n
        P["io"] = [int(q) for q in select_io_qubits(P["cmap"], k, o.placement, seed=o.backend_seed)]
        P["io_phys"] = [P["phys"][q] for q in P["io"]]
        P["edges"] = sorted({tuple(sorted(e)) for e in P["cmap"].get_edges()})
        _, layers, enc = circuit.brickwall_layers(P["cmap"])
        P["n_layers"], P["n_encoding_bricks"] = len(layers), len(enc[0])
        P["n_enc"] = resolve_n_enc(o, P["n_encoding_bricks"])
        P["enc_bricks"] = [list(map(int, e)) for e in circuit.encoding_layers_for(P["cmap"], P["n_enc"])[0]]
        P["enc_qubits"] = sorted({q for e in P["enc_bricks"] for q in e})
    return patches


def resolve_n_enc(o, total):
    """Encoding bricks used, as evaluate.evaluate: --n_enc, or --encoding_ratio
    (max(1, round(ratio * total))); None = all bricks (also when n_enc == total)."""
    n_enc = getattr(o, "n_enc", None)
    ratio = getattr(o, "encoding_ratio", None)
    if n_enc is None and ratio is not None:
        n_enc = max(1, int(round(float(ratio) * total)))
    if n_enc is None or int(n_enc) == total:
        return None
    if not 1 <= int(n_enc) <= total:
        raise SystemExit(f"n_enc={n_enc} outside 1..{total}")
    return int(n_enc)


# ---------------------------------------------------------------------------- circuits

def patch_angles(o, P, n_steps):
    stds = (o.J_std, o.h_std, o.b_std)
    if not any(s > 0 for s in stds):
        return None
    return circuit.brick_angles(n_steps, P["cmap"], o.J, o.h, o.b, stds, o.backend_seed, P["phys"],
                            n_enc=P.get("n_enc"))


def logical_circuit(o, patches, backend, u, angles, bell_init=True):
    """Logical circuit, one register p<i> per patch, no barriers.

    Fixed layout (o.qubit_layout == "fixed"): all patches on the device's physical qubits
    (full device width). Free layout: the single patch as an n-qubit circuit on its logical
    graph; the transpiler chooses the physical qubits."""
    free = getattr(o, "qubit_layout", "fixed") == "free"
    full = QuantumCircuit(patches[0]["n"] if free else backend.num_qubits)
    for i, P in enumerate(patches):
        sub = circuit.build_circuit(P["cmap"], u, P["io"], o.a_in, o.J, o.h, o.b, mode="olp",
                                angles=angles[i], creg_name=f"p{i}", bell_init=bell_init,
                                barriers=False, n_enc=P.get("n_enc"))
        creg = ClassicalRegister(sub.cregs[0].size, f"p{i}")
        full.add_register(creg)
        full.compose(sub, qubits=range(P["n"]) if free else P["phys"], clbits=list(creg),
                     inplace=True)
    return full


def pass_manager(backend, opt_level=3, initial_layout=None):
    """Fixed layout: the circuit is already on physical qubits (initial_layout = identity, so
    no VF2 relayout and no routing). Free layout: initial_layout None for the first chunk (VF2
    picks the qubits from the calibration), then the chosen layout for every later chunk."""
    return generate_preset_pass_manager(optimization_level=opt_level, backend=backend,
                                        initial_layout=initial_layout, seed_transpiler=0)


def _virtual_layout(isa, n_virtual):
    """Physical qubit of each of the first n_virtual (logical) qubits of a transpiled circuit."""
    if isa.layout is None:
        return list(range(n_virtual))
    return [int(q) for q in isa.layout.initial_index_layout()[:n_virtual]]


def _transpile_chunk(pm, qc, layout=None):
    """Transpile one chunk; check that it sits on `layout` (if given) and was not routed."""
    isa = pm.run(qc)
    got = _virtual_layout(isa, qc.num_qubits)
    if layout is not None and got != list(layout):
        raise RuntimeError(f"chunk landed on {got}, expected {list(layout)}")
    if isa.layout is not None and isa.layout.final_layout is not None:
        fl = isa.layout.final_index_layout()
        if fl[:qc.num_qubits] != got:
            raise RuntimeError("transpiler routed (SWAPs inserted): final layout != initial layout")
    if "swap" in isa.count_ops():
        raise RuntimeError("SWAP gates in the ISA circuit")
    return isa


def choose_layout(o, patches, backend, u, angles):
    """Free layout: transpile the first chunk without initial_layout and return the physical
    qubits level-o.opt_level picked for the patch's logical qubits 0..n-1."""
    n0 = min(len(u), o.chunk or len(u))
    ang = [None if a is None else {key: arr[:n0] for key, arr in a.items()} for a in angles]
    qc = logical_circuit(o, patches, backend, u[:n0], ang, bell_init=True)
    isa = _transpile_chunk(pass_manager(backend, o.opt_level), qc)
    return _virtual_layout(isa, qc.num_qubits)


def check_on_couplers(isa, P):
    """Every 2q gate of the ISA circuit acts on a coupler of the patch (logical edges mapped
    through P['phys']): no routing, and the reservoir graph is the intended one."""
    allowed = {frozenset((P["phys"][a], P["phys"][c])) for a, c in P["edges"]}
    idx = {q: i for i, q in enumerate(isa.qubits)}
    for inst in isa.data:
        if len(inst.qubits) == 2 and inst.operation.name not in ("barrier",):
            pair = frozenset(idx[q] for q in inst.qubits)
            if pair not in allowed:
                raise RuntimeError(f"2q gate {inst.operation.name} on {sorted(pair)}: not a patch coupler")


def isa_circuit(o, patches, backend, u, angles, chunk=250, layout=None):
    """ISA circuit for the whole input series (full device width), transpiled in chunks of
    `chunk` steps (0 = the whole circuit in one pass) and appended: peak memory ~ the final
    circuit instead of several transpiler copies of it. Chunk c covers steps [t0, t1); its
    readouts go to bits t*k.. of the full registers. layout: free mode, physical qubits of the
    logical qubits (from choose_layout), used as initial_layout of every chunk."""
    free = getattr(o, "qubit_layout", "fixed") == "free"
    if free:
        assert layout is not None and len(patches) == 1
        pm = pass_manager(backend, o.opt_level, initial_layout=list(layout))
        expect = list(layout)
    else:
        pm = pass_manager(backend, o.opt_level, initial_layout=list(range(backend.num_qubits)))
        expect = list(range(backend.num_qubits))
    n_steps = len(u)
    chunk = chunk or n_steps
    out = QuantumCircuit(backend.num_qubits)
    regs = []
    for i, P in enumerate(patches):
        regs.append(ClassicalRegister(P["k"] * n_steps, f"p{i}"))
        out.add_register(regs[-1])
    for t0 in range(0, n_steps, chunk):
        t1 = min(n_steps, t0 + chunk)
        ang = [None if a is None else {key: arr[t0:t1] for key, arr in a.items()} for a in angles]
        qc = logical_circuit(o, patches, backend, u[t0:t1], ang, bell_init=(t0 == 0))
        isa = _transpile_chunk(pm, qc, expect)
        clbits = []
        for i, P in enumerate(patches):
            clbits += list(regs[i][P["k"] * t0: P["k"] * t1])
        # isa registers are p0, p1, ... in the same order -> its clbits map onto the slices
        out.compose(isa, qubits=range(backend.num_qubits), clbits=clbits, inplace=True)
        del qc, isa
    for P in patches:
        check_on_couplers(out, P)
    return out


def apply_local_dd(isa, backend, sequence="XpXm"):
    """Dynamical decoupling applied locally (no server-side preprocessing): the same pass manager
    IBM's executor uses (TimeUnitConversion -> ALAP schedule -> PadDynamicalDecoupling -> PadDelay)
    on the whole ISA circuit in one pass, so the schedule (and the QPU time) is unchanged.
    PadDelay/DD also fill the wires of unused device qubits; those instructions are dropped, so
    only the reservoir qubits carry operations. One pass on 1.06 M instructions: ~10 min, 2.3 GB."""
    from qiskit_ibm_runtime.executor.dynamical_decoupling import generate_dd_pass_manager
    from qiskit_ibm_runtime.options_models.dynamical_decoupling import DynamicalDecouplingOptions
    used = {q for inst in isa.data for q in inst.qubits}
    pm = generate_dd_pass_manager(backend, DynamicalDecouplingOptions(
        enable=True, sequence_type=sequence, scheduling_method="alap"))
    dd = pm.run(isa)
    out = dd.copy_empty_like()
    for inst in dd.data:
        on = [q in used for q in inst.qubits]
        if all(on):
            out._append(inst)
        elif any(on):
            raise RuntimeError(f"DD instruction {inst.operation.name} mixes used and unused qubits")
    return out


def payload_mb(isa):
    """Size of the circuit as qiskit-ibm-runtime would upload it (RuntimeEncoder JSON)."""
    from qiskit_ibm_runtime.json import RuntimeEncoder
    return len(json.dumps(isa, cls=RuntimeEncoder)) / 1e6


def circuit_stats(isa):
    ops = dict(isa.count_ops())
    n2q = sum(v for k_, v in ops.items() if k_ in ("cz", "ecr", "cx", "rzz"))
    return {"ops": ops, "two_qubit": int(n2q), "size": int(isa.size()), "depth": None}


def per_step_profile(o, patches, backend, layout=None):
    """Duration and gate counts per time step, from ISA circuits with 2 and 4 steps."""
    res = {}
    for T in (2, 4):
        u = np.full((T, 1), 0.5)
        ang = [patch_angles(o, P, T) for P in patches]
        isa = isa_circuit(o, patches, backend, u, ang, chunk=0, layout=layout)
        if getattr(o, "dd_local", None):
            isa = apply_local_dd(isa, backend, o.dd_local)
        st = circuit_stats(isa)
        res[T] = dict(duration=isa.estimate_duration(backend.target, unit="s"), **st)
    per = lambda key: (res[4][key] - res[2][key]) / 2
    ops = {k_: (res[4]["ops"].get(k_, 0) - res[2]["ops"].get(k_, 0)) / 2
           for k_ in set(res[4]["ops"]) | set(res[2]["ops"])}
    return {"step_duration_s": per("duration"), "two_qubit_per_step": per("two_qubit"),
            "instructions_per_step": per("size"), "ops_per_step": ops,
            "init_duration_s": res[2]["duration"] - 2 * per("duration")}


def default_rep_delay(backend):
    for obj in (backend, getattr(backend, "configuration", lambda: None)()):
        v = getattr(obj, "default_rep_delay", None)
        if v:
            return float(v) * (1e-6 if v > 1e-2 else 1.0)  # some configs give microseconds
    return 250e-6


F_FACTORS = (1.0, 1.5, 2.0, 3.0)  # real step time / transpiler estimate (dynamic-circuit latency)


def t_max(o, prof, rep_delay):
    """Largest T (steps = T*(1+washout_ratio)) per job: by the QPU time left in
    qpu_budget - reserve at S shots for each latency factor f, and by the 2q-gate limit."""
    avail = o.qpu_budget - o.reserve - o.job_overhead
    per_shot = avail / o.shots - rep_delay - prof["init_duration_s"]
    by_time = {str(f): max(0, int(per_shot / (f * prof["step_duration_s"]) / (1 + o.washout_ratio)))
               for f in F_FACTORS}
    by_2q = int(MAX_2Q_PER_JOB / max(prof["two_qubit_per_step"], 1) / (1 + o.washout_ratio))
    return {"available_s": avail, "by_time": by_time, "by_2q": by_2q}


def f_fits(o, prof, steps_list, rep_delay):
    """Largest latency factor f for which one job (all PUBs) fits qpu_budget - reserve."""
    avail = o.qpu_budget - o.reserve - o.job_overhead
    fixed = o.shots * len(steps_list) * (rep_delay + prof["init_duration_s"])
    return (avail - fixed) / (o.shots * sum(steps_list) * prof["step_duration_s"])


def estimate(o, prof, steps_list, rep_delay):
    """QPU time of one job holding one PUB per entry of steps_list (S shots each)."""
    per_shot = [prof["init_duration_s"] + n * prof["step_duration_s"] + rep_delay for n in steps_list]
    per_job = o.shots * sum(per_shot) + o.job_overhead
    return {"per_shot_s": per_shot if len(per_shot) > 1 else per_shot[0],
            "per_pub_s": [o.shots * x for x in per_shot], "per_job_s": per_job,
            "total_s": per_job * len(o.data_seeds),
            "two_qubit_per_job": prof["two_qubit_per_step"] * sum(steps_list),
            "executions_per_job": o.shots * len(steps_list)}


def cmd_plan(o):
    d = outdir(o.name)
    if os.path.exists(os.path.join(d, "plan.json")) and not o.overwrite:
        raise SystemExit(f"{d} already has a plan (use --overwrite)")
    if (o.reset_ratio is None) == (o.k is None):
        raise SystemExit("give exactly one of --reset_ratio / --k")
    if o.n_enc is not None and o.encoding_ratio is not None:
        raise SystemExit("give at most one of --n_enc / --encoding_ratio")
    backend = get_backend(o.backend, o.fake)
    bad = defective_qubits(backend, o.bad_threshold, o.bad_readout)
    patches = make_patches(o, backend, bad)
    free = o.qubit_layout == "free"
    if free and len(patches) != 1:
        raise SystemExit("--qubit_layout free needs exactly one patch (--max_patches 1)")
    runs = []
    for T in o.T:
        w = int(o.washout_ratio * T)
        runs.append(dict(T=T, washout=w, n_steps=T + w, suffix=f"_T{T}" if len(o.T) > 1 else ""))
    steps_list = [r["n_steps"] for r in runs]
    print(f"{backend.name}: {backend.num_qubits} qubits, {len(bad)} defective {sorted(bad)}")
    print(f"{len(patches)} patch(es), {sum(P['k'] for P in patches)} I/O qubits; PUBs per job: "
          + ", ".join(f"T={r['T']} + washout {r['washout']} = {r['n_steps']} steps" for r in runs))

    # disorder angles are keyed by the reference (BFS) qubits of the patch (std=0: none)
    angles_by_run = [[patch_angles(o, P, r["n_steps"]) for P in patches] for r in runs]
    layout = None
    if free:
        P = patches[0]
        u0 = data_mod.generate_random_sequence(steps_list[0], dimension=1, seed=o.data_seeds[0])
        t0 = time.perf_counter()
        layout = choose_layout(o, patches, backend, u0, angles_by_run[0])
        P["phys_ref"], P["phys"] = P["phys"], layout
        P["io_phys"] = [P["phys"][q] for q in P["io"]]
        print(f"  level-{o.opt_level} layout (free, {time.perf_counter() - t0:.1f} s): logical 0..{P['n'] - 1}"
              f" -> {layout}; reference BFS patch {P['phys_ref']}")
        hit, ignored = layout_defects(backend, patches, o.bad_threshold, o.bad_readout)
        if ignored:
            print(f"  ignored: qubits {ignored} are flagged only via bad couplers the patch does not use")
        if hit:
            print(f"  WARNING the transpiler chose defective qubits {hit}")
            if not o.force:
                raise SystemExit("chosen layout contains defective qubits (--force to keep)")
    used = sorted(q for P in patches for q in P["phys"])
    for P in patches:
        print(f"  {P['label']:>10}: n={P['n']} k={P['k']} "
              f"enc={P['n_enc'] or P['n_encoding_bricks']}/{P['n_encoding_bricks']} phys={P['phys']} io_phys={P['io_phys']}")

    prof = per_step_profile(o, patches, backend, layout)
    rep_delay = o.rep_delay if o.rep_delay is not None else default_rep_delay(backend)
    est = estimate(o, prof, steps_list, rep_delay)
    instr_per_qubit = prof["instructions_per_step"] / max(1, len(used)) * sum(steps_list)
    checks = {
        "two_qubit_per_job": (est["two_qubit_per_job"], MAX_2Q_PER_JOB),
        "instructions_per_qubit (mean, approx)": (instr_per_qubit, MAX_INSTR_PER_QUBIT),
        "executions_per_job": (est["executions_per_job"], MAX_EXECUTIONS),
    }
    print(f"per step: {prof['step_duration_s'] * 1e6:.2f} us, {prof['two_qubit_per_step']:.0f} 2q gates,"
          f" {prof['instructions_per_step']:.0f} instructions; rep_delay {rep_delay * 1e6:.0f} us")
    print(f"QPU estimate: PUBs " + ", ".join(f"{x:.1f}" for x in est["per_pub_s"])
          + f" s -> {est['per_job_s']:.1f} s per job (S={o.shots}, +{o.job_overhead:.0f} s overhead)"
          f" x {len(o.data_seeds)} data seeds = {est['total_s']:.1f} s of the {o.qpu_budget:.0f} s budget")
    ok = True
    for key, (val, lim) in checks.items():
        flag = "OK " if val <= lim else "EXCEEDS"
        ok &= val <= lim
        print(f"  {flag} {key}: {val:,.0f} / {lim:,}")
    if est["total_s"] > o.qpu_budget:
        print(f"  WARNING estimated {est['total_s']:.0f} s > budget {o.qpu_budget:.0f} s")
    tm = t_max(o, prof, rep_delay)
    tm["fits_up_to_f"] = f_fits(o, prof, steps_list, rep_delay)
    print(f"T_max per job at S={o.shots} in {tm['available_s']:.0f} s (budget {o.qpu_budget:.0f} - "
          f"reserve {o.reserve:.0f} - overhead {o.job_overhead:.0f}): "
          + ", ".join(f"f={f}: {v:,}" for f, v in tm["by_time"].items())
          + f"; 2q limit: T <= {tm['by_2q']:,}")
    print(f"this plan fits the budget up to f = {tm['fits_up_to_f']:.2f}")
    if not ok and not o.force:
        raise SystemExit("IBM job limits exceeded: lower T or the number of qubits (or --force)")
    if o.estimate_only:
        return
    os.makedirs(d, exist_ok=True)

    # inputs, disorder and ISA circuits (one per data seed and T)
    inputs, angles_store = {}, {}
    for r, angles in zip(runs, angles_by_run):
        for i, ang in enumerate(angles):
            if ang is None:
                continue
            for (role, (a, c)), arr in ang.items():
                angles_store[f"p{i}{r['suffix']}_role{role}_{a}_{c}"] = arr
    circuits = {}
    for ds in o.data_seeds:
        for r, angles in zip(runs, angles_by_run):
            tg = tag(ds, r)
            u = data_mod.generate_random_sequence(r["n_steps"], dimension=1, seed=ds)
            inputs[f"u_{tg}"] = u
            inputs[f"u_null_{tg}"] = data_mod.generate_random_sequence(r["n_steps"], 1, seed=10**6 + ds)
            t0 = time.perf_counter()
            isa = isa_circuit(o, patches, backend, u, angles, chunk=o.chunk, layout=layout)
            dd_info = None
            if o.dd_local:
                dur0 = isa.estimate_duration(backend.target, unit="s")
                t1 = time.perf_counter()
                isa = apply_local_dd(isa, backend, o.dd_local)
                dur1 = isa.estimate_duration(backend.target, unit="s")
                for P in patches:
                    check_on_couplers(isa, P)
                dd_info = dict(sequence=o.dd_local, dd_s=time.perf_counter() - t1,
                               duration_before_s=dur0, duration_after_s=dur1)
                print(f"  {tg}: local DD ({o.dd_local}) in {dd_info['dd_s']:.0f} s; duration "
                      f"{dur0 * 1e3:.4f} -> {dur1 * 1e3:.4f} ms; peak RSS "
                      f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB")
                if abs(dur1 - dur0) > 1e-3 * dur0 and not o.force:
                    raise SystemExit("local DD changed the circuit duration by > 0.1 % (--force to keep)")
            st = circuit_stats(isa)
            with gzip.open(os.path.join(d, f"circuit_{tg}.qpy.gz"), "wb") as f:
                qpy.dump(isa, f)
            circuits[tg] = dict(data_seed=ds, T=r["T"], two_qubit=st["two_qubit"], size=st["size"],
                                ops=st["ops"], duration_s=isa.estimate_duration(backend.target, unit="s"),
                                build_s=time.perf_counter() - t0, payload_mb=payload_mb(isa),
                                qpy_gz_mb=os.path.getsize(os.path.join(d, f"circuit_{tg}.qpy.gz")) / 1e6,
                                dd_local=dd_info)
            print(f"  {tg}: {st['two_qubit']:,} 2q gates, {st['size']:,} instructions, "
                  f"{circuits[tg]['duration_s'] * 1e3:.2f} ms/shot, upload payload "
                  f"{circuits[tg]['payload_mb']:.1f} MB, built in {circuits[tg]['build_s']:.0f} s")
            del isa
            if st["two_qubit"] > MAX_2Q_PER_JOB and not o.force:
                raise SystemExit("2q-gate limit per job exceeded")
    np.savez_compressed(os.path.join(d, "inputs.npz"), **inputs)
    if angles_store:
        np.savez_compressed(os.path.join(d, "angles.npz"), **angles_store)
    write_json(os.path.join(d, "calibration_plan.json"), calibration_snapshot(backend))
    fake = o.fake or FAKE_OF.get(o.backend)
    sim_cmd = None
    if o.layout == "patches" and fake:
        seeds = ",".join(layout_label(P["layout_seed"]) for P in patches)
        dis = (f" --J_std {o.J_std} --h_std {o.h_std} --b_std {o.b_std} --backend_seeds {o.backend_seed}"
               if any((o.J_std, o.h_std, o.b_std)) else f" --backend_seed {o.backend_seed}")
        kk = f"--k {o.k}" if o.k is not None else f"--reset_ratio {o.reset_ratio}"
        if patches[0].get("n_enc"):
            kk += f" --n_enc {patches[0]['n_enc']}"
        sim_cmd = (f"python experiments/production.py --name {o.name}_sim --backend {fake} --n_qubits {o.n_qubits} "
                   f"{kk} --placement {o.placement} --a_in {o.a_in} --J {o.J} --h {o.h} --b {o.b}{dis} "
                   f"--T {max(o.T)} --washout_ratio {o.washout_ratio} --layout_seeds {seeds} "
                   f"--data_seeds {','.join(map(str, o.data_seeds))} "
                   f"--simulator_seeds 1,1001,2001,3001,4001,5001,6001,7001,8001,9001 "
                   f"--shots {o.shots} [--noise ideal]")
        if free:
            sim_cmd = ("# same reservoir graph, but on the BFS reference qubits (device noise differs from "
                       "the transpiler-chosen qubits; for those use `experiments/hardware.py simulate --noise device`)\n"
                       + sim_cmd)
    plan = dict(
        name=o.name, created=now(), backend=backend.name, fake=o.fake, layout=o.layout,
        qubit_layout=o.qubit_layout, opt_level=o.opt_level, chunk=o.chunk, barriers=False,
        dd_local=o.dd_local,
        layout_phys=layout,
        params=dict(a_in=o.a_in, J=o.J, h=o.h, b=o.b, J_std=o.J_std, h_std=o.h_std, b_std=o.b_std,
                    backend_seed=o.backend_seed, reset_ratio=o.reset_ratio, k=o.k,
                    n_enc=o.n_enc, encoding_ratio=o.encoding_ratio,
                    placement=o.placement, observables="local2", bell_init=True),
        T=o.T[0] if len(o.T) == 1 else o.T, washout=runs[0]["washout"], n_steps=runs[0]["n_steps"],
        runs=runs, data_seeds=o.data_seeds, shots=o.shots,
        rep_delay=rep_delay, defective_qubits=sorted(bad), used_qubits=used,
        layout_defects=dict(zip(("defective_in_patch", "flagged_via_unused_couplers"),
                                layout_defects(backend, patches, o.bad_threshold, o.bad_readout))),
        patches=[{k_: v for k_, v in P.items() if k_ != "cmap"} for P in patches],
        per_step=prof, estimate=est, circuits=circuits, limits=checks, t_max=tm,
        compare_simulation=sim_cmd,
        register_layout="register p<i>: bit t*k + j = step t, I/O qubit io[j] of patch i "
                        "(io sorted, logical index into phys); one PUB per entry of runs, in order",
    )
    write_json(os.path.join(d, "plan.json"), plan)
    print(f"wrote {d}/ (plan.json, circuit_*.qpy.gz, inputs.npz, calibration_plan.json)")
    if sim_cmd:
        print("simulated comparison:\n  " + sim_cmd)


def patch_subcircuit(isa, P, i):
    """The instructions of patch i only (patches share no gate), full device width, only
    register p<i>. Aer truncates the idle qubits, so this simulates as an n-qubit circuit while
    a device noise model still sees the physical qubit indices."""
    qset = {isa.qubits[q] for q in P["phys"]}
    creg = next(r for r in isa.cregs if r.name == f"p{i}")
    sub = QuantumCircuit(isa.qubits, creg)
    for inst in isa.data:
        qs = [q for q in inst.qubits if q in qset]
        if not qs:
            continue
        if inst.operation.name == "barrier":
            sub.barrier(qs)
            continue
        if len(qs) != len(inst.qubits):
            raise RuntimeError("instruction couples two patches")
        sub.append(inst.operation, inst.qubits, inst.clbits)
    return sub


def cmd_simulate(o):
    """Aer run of the stored ISA circuits, one patch at a time (patches are independent
    without crosstalk); bits are stored exactly like a hardware result."""
    from qiskit_aer import AerSimulator
    from qiskit_aer.primitives import SamplerV2 as AerSampler
    d, plan = load_plan(o.name)
    if o.noise == "device":
        fake = load_fake_backend(plan["fake"] or FAKE_OF[plan["backend"]])
        sim = AerSimulator.from_backend(fake, method=o.method)
    else:
        sim = AerSimulator(method=o.method)
    shots = o.shots or plan["shots"]
    for ds in o.data_seeds or plan["data_seeds"]:
        for r in plan_runs(plan):
            tg = tag(ds, r)
            isa = load_circuit(d, tg)
            t0 = time.perf_counter()
            data = {}
            for i, P in enumerate(plan["patches"]):
                sub = patch_subcircuit(isa, P, i)
                sampler = AerSampler.from_backend(sim, seed=o.seed + ds + 7919 * i)
                data[f"p{i}"] = getattr(sampler.run([sub], shots=shots).result()[0].data, f"p{i}")
            save_shots(os.path.join(d, f"sim_shots_{tg}.npz"), data, plan["patches"], r["n_steps"],
                       extra=dict(source="aer", noise=o.noise, method=o.method, shots=shots,
                                  seed=o.seed + ds, wall_s=time.perf_counter() - t0, created=now()))
            print(f"{tg}: {shots} shots x {len(plan['patches'])} patches simulated in "
                  f"{time.perf_counter() - t0:.1f} s")
