import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "src"))

from hw_analysis import cmd_analyze
from hw_plan import cmd_plan, cmd_simulate
from hw_run import cmd_budget, cmd_fetch, cmd_scale, cmd_submit
from utils import parse_int_list, parse_layout_list


def add_common(p):
    p.add_argument("--name", required=True)


# ---------------------------------------------------------------------------- CLI

def main(argv=None):
    p = argparse.ArgumentParser(description="Online-protocol QRC on an IBM device: plan, simulate, submit, fetch, analyze.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pl = sub.add_parser("plan", help="choose patches, build ISA circuits, estimate")
    add_common(pl)
    g = pl.add_mutually_exclusive_group(required=True)
    g.add_argument("--backend", help="live backend for today's calibration, e.g. ibm_kingston")
    g.add_argument("--fake", help="offline fake backend, e.g. FakeKingston")
    pl.add_argument("--layout", choices=["patches", "single"], default="patches")
    pl.add_argument("--n_qubits", type=int, default=None, help="patch size; single: default = largest")
    pl.add_argument("--max_patches", type=int, default=None)
    pl.add_argument("--prefer", type=parse_layout_list, default=[None],
                    help="layout seeds tried first (patches), e.g. central,2,3,1,4")
    pl.add_argument("--max_seed", type=int, default=3000)
    pl.add_argument("--bad_threshold", type=float, default=0.05)
    pl.add_argument("--bad_readout", type=float, default=0.2)
    for par in ("a_in", "J", "h", "b"):
        pl.add_argument(f"--{par}", type=float, required=True)
    for par in ("J", "h", "b"):
        pl.add_argument(f"--{par}_std", type=float, default=0.0)
    pl.add_argument("--backend_seed", type=int, default=1234, help="disorder realization")
    pl.add_argument("--reset_ratio", type=float, default=None)
    pl.add_argument("--k", type=int, default=None)
    pl.add_argument("--placement", choices=["kcenter", "periphery"], default="kcenter")
    pl.add_argument("--n_enc", type=int, default=None,
                    help="encoding bricks used (spread out, circuit.select_encoding_bricks); default all")
    pl.add_argument("--encoding_ratio", type=float, default=None,
                    help="n_enc = max(1, round(ratio * #bricks)) per patch; not with --n_enc")
    pl.add_argument("--T", type=parse_int_list, required=True,
                    help="IPC length(s); total steps T + washout. Several (e.g. 25,150) = one PUB each, "
                         "all in one job (pilot)")
    pl.add_argument("--qubit_layout", choices=["free", "fixed"], default="free",
                    help="free: n-qubit circuit, the transpiler picks the physical qubits (one patch); "
                         "fixed: the BFS patch qubits")
    pl.add_argument("--opt_level", type=int, default=3)
    pl.add_argument("--washout_ratio", type=float, default=0.2)
    pl.add_argument("--data_seeds", type=parse_int_list, required=True)
    pl.add_argument("--shots", type=int, default=1000)
    pl.add_argument("--rep_delay", type=float, default=None, help="seconds (default: backend's)")
    pl.add_argument("--job_overhead", type=float, default=5.0, help="assumed fixed s per job")
    pl.add_argument("--qpu_budget", type=float, default=600.0)
    pl.add_argument("--reserve", type=float, default=50.0,
                    help="s kept free (pilot, margin) when computing T_max")
    pl.add_argument("--chunk", type=int, default=250,
                    help="steps transpiled at once (memory); 0 = whole circuit in one pass")
    pl.add_argument("--dd_local", choices=["XX", "XpXm", "XY4"], default=None,
                    help="apply dynamical decoupling locally to the stored ISA circuit.")
    pl.add_argument("--estimate_only", action="store_true", help="print limits/estimate, write nothing")
    pl.add_argument("--force", action="store_true")
    pl.add_argument("--overwrite", action="store_true")

    sm = sub.add_parser("simulate", help="run the stored circuits with Aer (offline test)")
    add_common(sm)
    sm.add_argument("--noise", choices=["ideal", "device"], default="ideal")
    sm.add_argument("--method", default="automatic")
    sm.add_argument("--shots", type=int, default=None)
    sm.add_argument("--seed", type=int, default=1)
    sm.add_argument("--data_seeds", type=parse_int_list, default=None)

    su = sub.add_parser("submit", help="submit to the device")
    add_common(su)
    su.add_argument("--backend", required=True)
    su.add_argument("--data_seeds", type=parse_int_list, default=None)
    su.add_argument("--rep_delay", type=float, default=None)
    su.add_argument("--max_execution_time", type=float, default=None,
                    help="per-job cap in QPU seconds")
    su.add_argument("--dd", action="store_true", help="dynamical decoupling (off by default)")
    su.add_argument("--dd_sequence", default="XpXm", choices=["XX", "XpXm", "XY4"])
    su.add_argument("--twirl_gates", action="store_true", help="Pauli twirling of the 2q gates")
    su.add_argument("--check", action="store_true",
                    help="offline: run the PUBs in local testing mode on the fake device.")
    su.add_argument("--check_shots", type=int, default=100)
    su.add_argument("--primitive", choices=["server", "executor"], default="executor",
                    help="server: qiskit_ibm_runtime.server_side.SamplerV2 (twirling/DD on IBM's side; "
                         "needed for large circuits). executor: client-side preprocessing (samplomatic)")
    su.add_argument("--dry_run", action="store_true",
                    help="server-side validation + usage estimate")
    su.add_argument("--dry_run_timeout", type=float, default=1800)
    su.add_argument("--bad_threshold", type=float, default=0.05)
    su.add_argument("--bad_readout", type=float, default=0.2)
    su.add_argument("--resubmit", action="store_true")
    su.add_argument("--force", action="store_true")
    su.add_argument("--yes", action="store_true", help="skip the confirmation prompt")

    fe = sub.add_parser("fetch", help="download finished jobs")
    add_common(fe)
    fe.add_argument("--refetch", action="store_true")

    an = sub.add_parser("analyze", help="features + IPC per patch")
    add_common(an)
    an.add_argument("--source", choices=["hw", "sim"], default="hw")
    an.add_argument("--shot_subsets", type=parse_int_list, default=None, help="e.g. 100,300,1000")
    an.add_argument("--feature_sets", type=lambda s: s.split(","), default=None,
                    help="local1,local2,dist<d>; default local2 (k<=12) else local1,dist2,local2")
    an.add_argument("--max_delay", type=int, default=30)
    an.add_argument("--max_degree", type=int, default=5)
    an.add_argument("--mitigate", action="store_true",
                    help="also report readout-mitigated features.")

    sc = sub.add_parser("scale", help="step time from the pilot's execution spans -> T_max of the main run")
    add_common(sc)
    sc.add_argument("--budget_left", type=float, default=None, help="s; default qpu_budget - fetched usage")
    sc.add_argument("--qpu_budget", type=float, default=600.0)
    sc.add_argument("--margin", type=float, default=0.10)
    sc.add_argument("--shots", type=int, default=10000)
    sc.add_argument("--round_to", type=int, default=100)
    sc.add_argument("--cap_slack", type=float, default=10.0, help="suggested max_execution_time = left - this")

    bu = sub.add_parser("budget", help="QPU seconds used by fetched jobs")
    bu.add_argument("--qpu_budget", type=float, default=600.0)

    o = p.parse_args(argv)
    {"plan": cmd_plan, "simulate": cmd_simulate, "submit": cmd_submit, "fetch": cmd_fetch,
     "analyze": cmd_analyze, "scale": cmd_scale, "budget": cmd_budget}[o.cmd](o)


if __name__ == "__main__":
    main()
