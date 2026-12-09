"""submit / fetch / budget / scale: SamplerV2 jobs on the QPU, download of the shot bits,
execution spans and calibration at run time, QPU usage, and the per-step time fit of a pilot.
"""

import json
import os
import time
from datetime import datetime

import numpy as np

from hw_plan import MAX_2Q_PER_JOB
from hw_storage import (
    FAKE_OF, OUT_ROOT, calibration_snapshot, get_backend, json_default, layout_defects,
    load_circuit, load_plan, now, plan_runs, read_json, save_shots, tag, write_json,
)
from topology import load_fake_backend


def options_dict(options):
    """SamplerOptions -> plain dict (pydantic model or dataclass), else its str()."""
    for fn in (lambda x: x.model_dump(), lambda x: __import__("dataclasses").asdict(x)):
        try:
            return json.loads(json.dumps(fn(options), default=json_default))
        except Exception:
            pass
    return {"repr": str(options)}


def make_sampler(mode, o, shots):
    """SamplerV2 with the run's error suppression: DD (o.dd, o.dd_sequence) and gate twirling
    (o.twirl_gates). Measurement twirling stays off: it only acts on terminal measurements and
    every measurement of the OLP circuit is a mid-circuit one (followed by a reset)."""
    import logging
    import warnings
    primitive = getattr(o, "primitive", "executor")
    if primitive == "server":
        from qiskit_ibm_runtime.server_side import SamplerV2
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            sampler = SamplerV2(mode=mode)
        for w in caught:
            print(f"(server-side sampler) {w.category.__name__}: {str(w.message)[:160]}")
    else:
        from qiskit_ibm_runtime import SamplerV2
        logging.basicConfig()
        logging.getLogger("qiskit_ibm_runtime.executor_sampler").setLevel(logging.INFO)
        sampler = SamplerV2(mode=mode)
    sampler.options.default_shots = shots
    sampler.options.execution.init_qubits = True
    if o.rep_delay is not None:
        sampler.options.execution.rep_delay = o.rep_delay
    sampler.options.dynamical_decoupling.enable = o.dd
    if o.dd:
        sampler.options.dynamical_decoupling.sequence_type = o.dd_sequence
    sampler.options.twirling.enable_gates = o.twirl_gates
    sampler.options.twirling.enable_measure = False
    if o.twirl_gates:
        sampler.options.twirling.num_randomizations = "auto"
        sampler.options.twirling.shots_per_randomization = "auto"
    sampler.options.environment.job_tags = [o.name]
    if o.max_execution_time is not None:
        sampler.options.max_execution_time = int(o.max_execution_time)
    return sampler


def cmd_dry_run(o, d, plan, runs, seeds, backend):
    """Server-side dry run: validates the PUBs with the run's options and
    prints IBM's usage estimate.."""
    sampler = make_sampler(backend, o, plan["shots"])
    for ds in seeds:
        pubs = [load_circuit(d, tag(ds, r)) for r in runs]
        t0 = time.perf_counter()
        job = sampler.run(pubs, dry_run=True)
        print(f"D{ds}: dry-run job sent in {time.perf_counter() - t0:.0f} s; waiting ...")
        try:
            print(f"D{ds}: usage estimation {job.usage_estimation}")
        except Exception as err:  # noqa: BLE001
            print(f"D{ds}: no usage estimation: {err!r}")
        try:
            job.result(timeout=o.dry_run_timeout)
            print(f"D{ds}: dry run {job.status()}")
        except Exception as err:  # noqa: BLE001
            print(f"D{ds}: dry run {job.status()}: {err!r}")


def cmd_submit(o):
    d, plan = load_plan(o.name)
    runs = plan_runs(plan)
    o.dd_local_plan = plan.get("dd_local")
    if o.dd_local_plan:
        if (o.dd or o.twirl_gates) and not o.force:
            raise SystemExit(f"the circuits already carry local DD ({o.dd_local_plan}): submit without "
                             "--dd/--twirl_gates (no server-side preprocessing), or --force")
        print(f"circuits carry local DD ({o.dd_local_plan}); server-side DD={o.dd}, twirling={o.twirl_gates}")
    if o.check:
        fake = load_fake_backend(plan["fake"] or FAKE_OF[plan["backend"]])
        sampler = make_sampler(fake, o, o.check_shots)
        ds = (o.data_seeds or plan["data_seeds"])[0]
        pubs = [load_circuit(d, tag(ds, r)) for r in runs]
        t0 = time.perf_counter()
        res = sampler.run(pubs).result()
        for r, pr in zip(runs, res):
            nb = getattr(pr.data, "p0").num_bits
            print(f"check {tag(ds, r)}: {pr.data.p0.num_shots} shots x {nb} bits "
                  f"(expected {plan['patches'][0]['k'] * r['n_steps']})")
        print(f"local check OK in {time.perf_counter() - t0:.1f} s; options:\n"
              + json.dumps(options_dict(sampler.options), indent=1))
        return
    backend = get_backend(o.backend, None)
    if backend.name != plan["backend"] and FAKE_OF.get(backend.name) != plan["fake"]:
        raise SystemExit(f"plan was made for {plan['backend']}/{plan['fake']}, not {backend.name}")
    hit, ignored = layout_defects(backend, plan["patches"], o.bad_threshold, o.bad_readout)
    if ignored:
        print(f"ignored: qubits {ignored} are flagged only via bad couplers the plan does not use")
    if hit and not o.force:
        raise SystemExit(f"qubits {hit} of the plan are defective in today's calibration: re-plan "
                         f"with --backend {backend.name} (or --force)")
    jobs_path = os.path.join(d, "jobs.json")
    jobs = read_json(jobs_path) if os.path.exists(jobs_path) else {}
    seeds = [ds for ds in (o.data_seeds or plan["data_seeds"]) if str(ds) not in jobs or o.resubmit]
    est = plan["estimate"]["per_job_s"] * len(seeds)
    print(f"{backend.name}: submit {len(seeds)} job(s) (data seeds {seeds}) with {len(runs)} PUB(s) "
          f"each ({', '.join(str(r['n_steps']) + ' steps' for r in runs)}), S={plan['shots']}, "
          f"{len(plan['used_qubits'])} qubits {plan['used_qubits']}; estimated QPU {est:.0f} s; "
          f"DD={o.dd} ({o.dd_sequence}), gate twirling={o.twirl_gates}, "
          f"max_execution_time={o.max_execution_time}")
    if not seeds:
        return
    if o.dry_run:
        cmd_dry_run(o, d, plan, runs, seeds, backend)
        return
    if not o.yes and input("type 'yes' to submit to the real device: ").strip() != "yes":
        raise SystemExit("aborted")
    write_json(os.path.join(d, "calibration_submit.json"), calibration_snapshot(backend))
    sampler = make_sampler(backend, o, plan["shots"])
    opts = options_dict(sampler.options)
    plan["submit_options"] = opts
    write_json(os.path.join(d, "plan.json"), plan)
    for ds in seeds:
        pubs = [load_circuit(d, tag(ds, r)) for r in runs]
        job = sampler.run(pubs)
        entry = dict(job_id=job.job_id(), backend=backend.name, submitted=now(),
                     shots=plan["shots"], pubs=[tag(ds, r) for r in runs], options=opts,
                     primitive=o.primitive, dd_local=o.dd_local_plan)
        try:
            entry["usage_estimation"] = job.usage_estimation
        except Exception as err:  # noqa: BLE001
            entry["usage_estimation_error"] = repr(err)
        jobs[str(ds)] = entry
        write_json(jobs_path, jobs)
        print(f"D{ds}: job {entry['job_id']}")


def _run_start(metrics):
    """Start of the QPU execution from job.metrics() (timestamps.running, else created)."""
    ts = (metrics or {}).get("timestamps") or {}
    v = ts.get("running") or ts.get("created")
    if not v:
        return None
    return datetime.fromisoformat(str(v).replace("Z", "+00:00"))


def run_record(job, res):
    """job_D<ds>.json: status, QPU usage, execution spans (timing, used by `scale`) and the
    calibration at the start of the run."""
    backend = job.backend()
    start = _run_start(job.metrics())
    rec = dict(status=str(job.status()), backend=backend.name, usage_s=job.usage(),
               creation_date=str(job.creation_date), run_start=start.isoformat() if start else None,
               fetched=now(), execution_spans=spans_record(res))
    try:
        if start is None:
            raise ValueError("no run start time")
        rec["properties_at_run_start"] = backend.properties(datetime=start).to_dict()
    except Exception:  # noqa: BLE001 - no start time / no historic calibration
        try:
            rec["properties_at_run"] = job.properties().to_dict()
        except Exception as err:  # noqa: BLE001
            rec["properties_error"] = repr(err)
    return rec


def _chunk_timing_record(res, err0):
    """Newer runtime (executor-based SamplerV2): res.metadata['executor'].chunk_timing is a list
    of ChunkSpan(start, stop, parts=[ChunkPart(idx_item=pub, size=#randomizations)]); the shots
    of a part are size * metadata['shots'] (shots per randomization)."""
    try:
        chunks = res.metadata["executor"].chunk_timing
        spr = int(res.metadata.get("shots") or 1)
    except Exception as err:  # noqa: BLE001
        return {"error": f"{err0!r}; executor: {err!r}"}
    out = []
    for ch in chunks:
        per = {str(int(pt.idx_item)): int(pt.size) * spr for pt in ch.parts}
        out.append(dict(start=ch.start.isoformat(), stop=ch.stop.isoformat(),
                        duration=(ch.stop - ch.start).total_seconds(), size=sum(per.values()),
                        pub_idxs=sorted(int(k) for k in per), shots_per_pub=per, type="ChunkSpan",
                        randomizations_per_pub={str(int(pt.idx_item)): int(pt.size) for pt in ch.parts},
                        shots_per_randomization=spr))
    return out


def spans_record(res):
    """Execution spans of a PrimitiveResult as plain data: per span start/stop/duration, the PUBs
    it served and how many shots of each (from the span masks). This is the per-PUB timing
    `scale` fits the step time from."""
    try:
        spans = res.metadata["execution"]["execution_spans"]
    except Exception as err:  # noqa: BLE001
        return _chunk_timing_record(res, err)
    out = []
    for sp in spans:
        row = dict(start=sp.start.isoformat(), stop=sp.stop.isoformat(), duration=float(sp.duration),
                   size=int(sp.size), pub_idxs=[int(i) for i in sp.pub_idxs], type=type(sp).__name__)
        shots = {}
        for i in sp.pub_idxs:
            try:
                shots[str(i)] = int(np.asarray(sp.mask(i)).sum())
            except Exception as err:  # noqa: BLE001
                shots[str(i)] = None
                row["mask_error"] = repr(err)
        row["shots_per_pub"] = shots
        out.append(row)
    return out


def shots_check(res, plan):
    """Per PUB: shots, bits (== k * n_steps), randomizations; ok flag."""
    out = []
    for idx, r in enumerate(plan_runs(plan)):
        pr = res[idx]
        row = dict(pub=idx, tag_suffix=r["suffix"], num_randomizations=pr.metadata.get("num_randomizations"))
        for i, P in enumerate(plan["patches"]):
            ba = getattr(pr.data, f"p{i}")
            row[f"p{i}_shots"], row[f"p{i}_bits"] = int(ba.num_shots), int(ba.num_bits)
            row[f"p{i}_ok"] = ba.num_bits == P["k"] * r["n_steps"] and ba.num_shots >= plan["shots"]
        out.append(row)
    return out


def cmd_fetch(o):
    from qiskit_ibm_runtime import QiskitRuntimeService
    d, plan = load_plan(o.name)
    jobs_path = os.path.join(d, "jobs.json")
    jobs = read_json(jobs_path)
    service = QiskitRuntimeService()
    for ds, entry in jobs.items():
        if (os.path.exists(os.path.join(d, f"shots_{tag(ds, plan_runs(plan)[-1])}.npz"))
                and not o.refetch):
            print(f"D{ds}: already fetched")
            continue
        job = service.job(entry["job_id"])
        status = str(job.status())
        entry["status"] = status
        if status not in ("DONE", "JobStatus.DONE"):
            print(f"D{ds}: {entry['job_id']} is {status}")
            if status in ("ERROR", "CANCELLED"):
                entry["error_message"] = job.error_message()
            write_json(jobs_path, jobs)
            continue
        res = job.result()
        info = run_record(job, res)
        write_json(os.path.join(d, f"job_D{ds}.json"), info)
        for idx, r in enumerate(plan_runs(plan)):
            save_shots(os.path.join(d, f"shots_{tag(ds, r)}.npz"), res[idx].data, plan["patches"],
                       r["n_steps"], extra=dict(source="hardware", backend=info["backend"], pub_idx=idx,
                                                usage_s=info["usage_s"], fetched=info["fetched"]))
        entry["usage_s"] = info["usage_s"]
        write_json(jobs_path, jobs)
        print(f"D{ds}: fetched, {info['usage_s']} s QPU; shots check {shots_check(res, plan)}")


def qpu_usage():
    """(total fetched usage s, rows) over all results/hardware/*/jobs.json."""
    total, rows = 0.0, []
    for name in sorted(os.listdir(OUT_ROOT)) if os.path.isdir(OUT_ROOT) else []:
        jp = os.path.join(OUT_ROOT, name, "jobs.json")
        if not os.path.exists(jp):
            continue
        for ds, e in read_json(jp).items():
            u = e.get("usage_s")
            total += u or 0.0
            rows.append(f"  {name} D{ds} {e['job_id']} {e.get('status', '?')} "
                        f"{u if u is not None else '(not fetched)'} s, submitted {e['submitted']}")
    return total, rows


def cmd_budget(o):
    total, rows = qpu_usage()
    print("\n".join(rows) or "no jobs")
    print(f"total QPU usage of fetched jobs: {total:.1f} s of {o.qpu_budget:.0f} s")


def fit_step_time(spans, runs, shots):
    """Least squares of span durations: duration = sum_p shots_p * (c0 + n_steps_p * tau).
    Returns (c0, tau, residual rms, method)."""
    rows, y = [], []
    for sp in spans:
        per = sp.get("shots_per_pub") or {}
        if not per or any(v is None for v in per.values()):
            per = {str(sp["pub_idxs"][0]): sp["size"]} if len(sp["pub_idxs"]) == 1 else None
        if per is None:
            continue
        a = sum(v for v in per.values())
        b = sum(v * runs[int(p)]["n_steps"] for p, v in per.items())
        rows.append([a, b])
        y.append(sp["duration"])
    A, y = np.array(rows, float), np.array(y, float)
    if len(rows) >= 2 and np.linalg.matrix_rank(A) == 2:
        (c0, tau), *_ = np.linalg.lstsq(A, y, rcond=None)
        res = float(np.sqrt(np.mean((A @ [c0, tau] - y) ** 2)))
        return float(c0), float(tau), res, "spans least squares"
    return None


def cmd_scale(o):
    """Real per-step and per-shot cost from the pilot job, and the largest T of the main run
    that fits (1 - margin) * the QPU time left."""
    d, plan = load_plan(o.name)
    runs = plan_runs(plan)
    ds = plan["data_seeds"][0]
    job = read_json(os.path.join(d, f"job_D{ds}.json"))
    usage = float(job["usage_s"])
    spans = job.get("execution_spans")
    if not isinstance(spans, list) or not spans:
        raise SystemExit(f"no execution spans in job_D{ds}.json: {spans}")
    S = plan["shots"]
    starts = [datetime.fromisoformat(sp["start"]) for sp in spans]
    stops = [datetime.fromisoformat(sp["stop"]) for sp in spans]
    exec_s = (max(stops) - min(starts)).total_seconds()
    fit = fit_step_time(spans, runs, S)
    prof = plan["per_step"]
    if fit is None:
        # spans do not separate the PUBs: assume the transpiler's per-shot constant and solve
        # the per-step time from the total execution time
        c0 = plan["rep_delay"] + prof["init_duration_s"]
        tau = (exec_s / S - len(runs) * c0) / sum(r["n_steps"] for r in runs)
        res, method = None, "FALLBACK total exec time, c0 = rep_delay + init (transpiler)"
        print("WARNING: execution spans do not separate the PUBs; c0 taken from the plan")
    else:
        c0, tau, res, method = fit
    overhead = max(0.0, usage - exec_s)
    f = tau / prof["step_duration_s"]
    used, _ = qpu_usage()
    left = o.budget_left if o.budget_left is not None else o.qpu_budget - used
    avail = (1.0 - o.margin) * left - overhead
    n_steps_max = (avail / o.shots - c0) / tau
    washout_ratio = plan["washout"] / plan["T"] if not isinstance(plan["T"], list) else \
        runs[0]["washout"] / runs[0]["T"]
    T_time = int(n_steps_max / (1 + washout_ratio))
    T_2q = int(MAX_2Q_PER_JOB / max(prof["two_qubit_per_step"], 1) / (1 + washout_ratio))
    T_max = min(T_time, T_2q)
    T_rec = int(T_max // o.round_to * o.round_to)
    n_rec = T_rec + int(washout_ratio * T_rec)
    est = o.shots * (c0 + n_rec * tau) + overhead
    cap = int(left - o.cap_slack)
    L = [f"Scaling from pilot {o.name}:",
         f"- usage {usage:.2f} s, execution spans {exec_s:.2f} s ({len(spans)} spans), overhead {overhead:.2f} s",
         f"- fit ({method}): c0 = {c0 * 1e6:.1f} µs per shot, τ = {tau * 1e6:.3f} µs per step "
         f"(transpiler {prof['step_duration_s'] * 1e6:.3f} µs, f = {f:.2f})"
         + (f", residual {res:.3f} s" if res is not None else ""),
         f"- QPU used {used:.1f} s, left {left:.1f} s, planned with margin {o.margin:.0%}: "
         f"{(1 - o.margin) * left:.1f} s",
         f"- T_max: {T_time:,} (time), {T_2q:,} (2q limit) -> recommended T = {T_rec:,} "
         f"({n_rec:,} steps), estimated {est:.1f} s, max_execution_time {cap} s"]
    print("\n".join(L))
