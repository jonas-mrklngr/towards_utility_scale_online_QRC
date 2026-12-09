import argparse
import os
import pickle
import resource
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "src"))

from utils import PRODUCTION_DIR as OUT_ROOT
from utils import (add_device_args, add_disorder_args, check_device_args, device_kwargs,
                   disorder_kwargs, layout_label, parse_int_list, parse_layout_list)

CONTROL = {"task_id", "n_tasks"}


def outdir(name):
    return os.path.join(OUT_ROOT, name)


def build_parser():
    p = argparse.ArgumentParser(description="Production run of one parameter point: exact OLP simulation + finite-shot IPC.")
    p.add_argument("--name", required=True)
    for par in ("a_in", "J", "h", "b"):
        p.add_argument(f"--{par}", type=float, default=None)
    add_device_args(p)
    add_disorder_args(p)
    p.add_argument("--reset_ratio", type=float, default=None)
    p.add_argument("--k", type=int, default=None)
    p.add_argument("--n_enc", type=int, default=None,
                   help="number of encoding bricks that get the input (default: all)")
    p.add_argument("--encoding_ratio", type=float, default=None,
                   help="fraction of the encoding bricks, n_enc = max(1, round(ratio * #bricks))")
    p.add_argument("--placement", choices=["kcenter", "periphery", "random"], default="kcenter")
    p.add_argument("--observables", default="local2")
    p.add_argument("--T", type=int, default=10000)
    p.add_argument("--washout_ratio", type=float, default=0.2)
    p.add_argument("--data_seeds", type=parse_int_list, default=None)
    p.add_argument("--layout_seeds", type=parse_layout_list, default=None,
                   help="patch positions, e.g. central,1,2,3")
    p.add_argument("--backend_seeds", type=parse_int_list, default=None,
                   help="several backend seeds = gate-angle disorder realizations")
    p.add_argument("--shots", type=parse_int_list, default=[1000, 10000])
    p.add_argument("--shot_model", choices=["multinomial", "binomial"], default="multinomial")
    p.add_argument("--simulator_seed", type=int, default=None,
                   help="shot sampling seed = simulator_seed + data_seed")
    p.add_argument("--simulator_seeds", type=parse_int_list, default=None,
                   help="several shot-sampling seeds")
    p.add_argument("--max_delay", type=int, default=30)
    p.add_argument("--max_degree", type=int, default=5)
    p.add_argument("--device", choices=["CPU", "GPU"], default="CPU")
    p.add_argument("--task_id", type=int, default=None)
    p.add_argument("--n_tasks", type=int, default=None)
    return p


def parse_args(argv):
    p = build_parser()
    o = p.parse_args(argv)
    missing = [x for x in ("a_in", "J", "h", "b", "data_seeds") if getattr(o, x) is None]
    if missing:
        p.error(f"missing: {', '.join('--' + m for m in missing)}")
    if (o.reset_ratio is None) == (o.k is None):
        p.error("give exactly one of --reset_ratio / --k")
    if o.n_enc is not None and o.encoding_ratio is not None:
        p.error("give at most one of --n_enc / --encoding_ratio")
    o = check_device_args(p, o)
    if o.layout_seeds is not None and o.layout_seed is not None:
        p.error("give --layout_seed or --layout_seeds, not both")
    if o.layout_seeds is None:
        o.layout_seeds = [o.layout_seed]
    if o.topology == "grid" and o.layout_seeds != [None]:
        p.error("--layout_seeds has no effect on a grid")
    if len(set(o.layout_seeds)) != len(o.layout_seeds):
        p.error("--layout_seeds contains duplicates")
    if o.backend_seeds is not None and o.backend_seed != p.get_default("backend_seed"):
        p.error("give --backend_seed or --backend_seeds, not both")
    if o.backend_seeds is None:
        o.backend_seeds = [o.backend_seed]
    if len(set(o.backend_seeds)) != len(o.backend_seeds):
        p.error("--backend_seeds contains duplicates")
    o.backend_seed = o.backend_seeds[0]
    disorder = any(getattr(o, f"{x}_std") for x in "Jhb")
    generic_noise = o.backend is None and o.noise != "ideal"
    if len(o.backend_seeds) > 1 and not (disorder or generic_noise or o.placement == "random"):
        p.error("--backend_seeds has no effect here (no gate-angle disorder, device noise, "
                "deterministic I/O placement)")
    if o.simulator_seeds is not None and o.simulator_seed is not None:
        p.error("give --simulator_seed or --simulator_seeds, not both")
    if o.simulator_seeds is None:
        o.simulator_seeds = [1 if o.simulator_seed is None else o.simulator_seed]
    o.simulator_seed = o.simulator_seeds[0]
    # the shot-sampling seed is simulator_seed + data_seed: must be unique over the grid
    sampling = [s + d for s in o.simulator_seeds for d in o.data_seeds]
    if len(set(sampling)) != len(sampling):
        p.error("simulator_seed + data_seed collides for some pairs (same shot noise twice); "
                "space the simulator seeds wider than the data-seed range, e.g. 1,1001,2001")
    return o


def tasks_of(o):
    """All (layout_seed, backend_seed, data_seed) triples, one exact simulation each."""
    return [(L, B, ds) for L in o.layout_seeds for B in o.backend_seeds for ds in o.data_seeds]


def run_args(o):
    """The problem definition (everything but the control options)."""
    return {k: v for k, v in vars(o).items() if k not in CONTROL}


# ----------------------------------------------------------------------------- tasks

def run_task(o):
    from evaluate import evaluate

    n_tasks = o.n_tasks or 1
    os.makedirs(outdir(o.name), exist_ok=True)
    for L, B, ds in tasks_of(o)[o.task_id::n_tasks]:
        t0 = time.perf_counter()
        dev = device_kwargs(o)
        dev["layout_seed"] = L
        dev["backend_seed"] = B
        r = evaluate(
            o.a_in, o.J, o.h, o.b, **dev, **disorder_kwargs(o),
            reset_ratio=o.reset_ratio, k=o.k, placement=o.placement,
            n_enc=getattr(o, "n_enc", None), encoding_ratio=getattr(o, "encoding_ratio", None),
            observables=o.observables, T=o.T, washout_ratio=o.washout_ratio,
            data_seeds=(ds,), shot_budgets=o.shots,
            shot_models=(o.shot_model,), simulator_seed=o.simulator_seed,
            simulator_seeds=o.simulator_seeds,
            device=o.device, max_delay=o.max_delay, max_degree=o.max_degree,
            return_evs=True,
        )
        args = run_args(o)
        args["layout_seed"] = L
        args["backend_seed"] = B
        rec = dict(
            args=args, layout_seed=L, backend_seed=B, data_seed=ds, result=r,
            wall_time=time.perf_counter() - t0,
            max_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
            finished=datetime.now().isoformat(timespec="seconds"),
        )
        path = os.path.join(outdir(o.name), f"part_L{layout_label(L)}_B{B}_D{ds}.pkl")
        with open(path, "wb") as f:
            pickle.dump(rec, f)
        shot_str = " ".join(f"S{S}={v['ipc_normalized']:.3f}" for S, v in r["by_shots"].items())
        print(f"layout {layout_label(L)} backend seed {B} data seed {ds}: IPCn={r['ipc_normalized']:.3f} {shot_str} "
              f"({rec['wall_time']:.0f}s, {rec['max_rss_gb']:.2f} GB) -> {path}", flush=True)


def main(argv=None):
    o = parse_args(sys.argv[1:] if argv is None else argv)
    if o.task_id is None:
        o.task_id = 0
    run_task(o)


if __name__ == "__main__":
    main()
