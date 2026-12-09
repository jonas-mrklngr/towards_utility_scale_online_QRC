import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "src"))

from plot_production import (DEG_COLORS, MAX_TAU, _infinity_axis, _label, _legend,
                             _run_colors, _style, draw_patch, load_parts, obs_line)
from utils import HARDWARE_DIR, INK, chip_coordinates, parse_int_list

HW_SHOT_COLORS = {100: "#84b9f3", 1_000: "#519ced", 3_000: "#257de0", 10_000: "#1757ac",
                  None: "#0e3d7e"}
EXTRA_COLORS = ["#6aabf1", "#338ced", "#1b64be"]
LABEL_SHOTS = (100, 1_000, 10_000)


def _hw_color(S, i):
    return HW_SHOT_COLORS.get(S, EXTRA_COLORS[i % len(EXTRA_COLORS)])


def _total(by_delay, n=MAX_TAU + 1):
    """Σ_d C_d(τ) for τ = 0..n-1 (zero-padded)."""
    t = np.sum([np.asarray(v, float) for v in by_delay.values()], axis=0)
    return np.pad(t, (0, max(0, n - len(t))))[:n]


def _shot_axis(ax, finite, x_inf=None, inf_label="∞\n(sim)"):
    """Log S axis: a tick at every S, labels only at the decades (dense grid); with x_inf the
    simulation S=∞ column after an axis break."""
    if x_inf is not None:
        _infinity_axis(ax, finite, x_inf, inf_label)
    else:
        ax.set_xscale("log")
        ax.set_xlim(finite[0] / 1.6, finite[-1] * 1.6)
        ax.minorticks_off()
    lab = lambda S: f"{S:,}" if float(np.log10(S)).is_integer() else ""
    ticks = finite + ([x_inf] if x_inf is not None else [])
    ax.set_xticks(ticks, [lab(S) for S in finite] + ([inf_label] if x_inf is not None else []))


# ---------------------------------------------------------------------------- loading

DEFAULT_SHOTS = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
SHOT_PATCH, MAX_DELAY, MAX_DEGREE = 0, 30, 5


def _metrics(X, u, washout, T, max_delay, max_degree, u_null):
    from evaluate import ipc_metrics

    m = ipc_metrics(X, u, washout, T, max_delay, max_degree, u_null)
    return {key: v for key, v in m.items() if key not in ("capacities", "capacity_lags")}


def _block_stats(rows, key, deg=None):
    v = np.array([r[key] if deg is None else r[key].get(deg, 0.0) for r in rows], float)
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)


def shot_curve(d, plan, run, features, source="hw", shots=DEFAULT_SHOTS, max_blocks=10):
    """IPC of disjoint blocks of S shots (block 0 = the first S shots, as in analyze) for every S
    -> ({S: [metrics per block]}, info, (u, u_null)). Computed from the stored shots, not saved."""
    from hw_analysis import feature_sets, features_from_bits
    from hw_storage import load_bits, tag

    ds = plan["data_seeds"][0]
    tg = tag(ds, run)
    T, washout = run["T"], run["washout"]
    max_delay = min(MAX_DELAY, max(1, washout))  # as hardware.py analyze
    inputs = np.load(os.path.join(d, "inputs.npz"))
    u, u_null = inputs[f"u_{tg}"], inputs[f"u_null_{tg}"]
    P = plan["patches"][SHOT_PATCH]
    prefix = "" if source == "hw" else "sim_"
    bits = load_bits(os.path.join(d, f"{prefix}shots_{tg}.npz"), SHOT_PATCH, P["k"])
    S_all = bits.shape[0]
    pairs = feature_sets(P, [features])[features]
    blocks = {}
    for S in sorted({min(S, S_all) for S in shots}):
        n_blocks = max(1, min(max_blocks, S_all // S))
        blocks[S] = [_metrics(features_from_bits(bits[b * S:(b + 1) * S], pairs), u, washout, T,
                              max_delay, MAX_DEGREE, u_null) for b in range(n_blocks)]
    info = dict(T=T, washout=washout, n_steps=run["n_steps"], data_seed=ds, k=P["k"], io=P["io"],
                pairs=pairs, n_features=P["k"] + len(pairs), max_delay=max_delay,
                max_degree=MAX_DEGREE)
    return blocks, info, (u, u_null)


def feature_columns(prod_rec, info):
    """Columns of the production's local2 features <Z_i> (i < k), <Z_i Z_j> (i < j, I/O index
    order, = src/observables.py) that form the hardware feature set (k singles + pairs); None if
    the set is the production's own."""
    k = info["k"]
    allpairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
    assert prod_rec["args"].get("observables", "local2") == "local2"
    assert list(prod_rec["result"]["io_qubits"]) == list(info["io"]), "I/O qubits differ"
    pairs = [tuple(p) for p in info["pairs"]]
    if pairs == allpairs:
        return None
    return list(range(k)) + [k + allpairs.index(p) for p in pairs]


def sim_reference(prod, info, u, u_null):
    """S=inf reference at the device's T: the exact features of production run `prod` (the
    columns of the hardware feature set), truncated to the device's steps, same inputs."""
    import inputs as data_mod

    recs = [r for r in load_parts(prod) if r["data_seed"] == info["data_seed"]]
    assert len(recs) == 1, f"expected one part of {prod} with data seed {info['data_seed']}"
    evs = np.asarray(recs[0]["result"]["evs"][0])
    cols = feature_columns(recs[0], info)
    if cols is not None:
        evs = evs[:, cols]
    evs = evs[:info["n_steps"]]
    assert evs.shape[1] == info["n_features"], "feature count differs from the hardware run"
    u_sim = data_mod.generate_random_sequence(info["n_steps"], dimension=1, seed=info["data_seed"])
    assert np.allclose(u_sim, u), "simulation input is not the hardware input"
    return _metrics(evs, u, info["washout"], info["T"], info["max_delay"], info["max_degree"], u_null)


def load_hw(name, features="local2", source="hw", T=None, shots=DEFAULT_SHOTS, max_blocks=10,
            sim_production=None):
    """Everything the figures need of one hardware run (patch 0, first data seed, PUB of length T,
    default: the last): the analyze results, the shot curve and the S=inf reference."""
    from hw_storage import load_plan, plan_runs, read_json

    d, plan = load_plan(name)
    runs = plan_runs(plan)
    run = runs[-1] if T is None else next(r for r in runs if r["T"] == T)
    res = read_json(os.path.join(d, f"analysis_{source}.json"))["results"]
    res = [r for r in res if r["patch"] == SHOT_PATCH and r["features"] == features
           and r["T"] == run["T"] and r.get("readout", "raw") == "raw"]
    if not res:
        print(f"{name}: no raw {features} records in analysis_{source}.json, skipped")
        return None
    blocks, info, (u, u_null) = shot_curve(d, plan, run, features, source, shots, max_blocks)
    sim = None
    if sim_production:
        sim = dict(name=sim_production, m=sim_reference(sim_production, info, u, u_null),
                   T=info["T"])
    print(f"{name} {features}: " + ", ".join(
        f"S={S}: {_block_stats(rows, 'ipc_total')[0]:.2f}" for S, rows in blocks.items())
        + (f"; S=inf ({sim_production}): {sim['m']['ipc_total']:.2f}" if sim else ""))
    return dict(name=name, d=d, plan=plan, features=features,
                sfx="" if features == "local2" else f"_{features}",
                n_features=res[0]["n_features"], by_S={int(r["shots"]): r for r in res},
                blocks=blocks, sim=sim)


# ---------------------------------------------------------------------------- per run


def plot_delay_shots(run, path, max_tau=MAX_TAU):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    x = np.arange(max_tau + 1)
    for i, S in enumerate(sorted(run["by_S"])):
        r = run["by_S"][S]
        ax.plot(x, _total(r["by_delay"], max_tau + 1), "-o", ms=4, lw=2,
                color=_hw_color(S, i), label=f"{_label(S)}  (IPC = {r['ipc_total']:.2f})",
                zorder=3)
    if run["sim"]:
        m = run["sim"]["m"]
        ax.plot(x, _total(m["by_delay"], max_tau + 1), "--o", ms=4, lw=2,
                color=_hw_color(None, 0),
                label=f"S = ∞, simulation T={run['sim']['T']}  (IPC = {m['ipc_total']:.2f})",
                zorder=3)
    ax.set_xlim(-0.5, max_tau + 0.5)
    ax.set_xticks(x)
    _style(ax)
    ax.set_xlabel("delay τ", color=INK)
    ax.set_ylabel("Total IPC", color=INK)
    ax.set_title("Total Information Processing Capacity (IPC) over input delay τ\n"
                 + obs_line(run["features"], run["n_features"]), color=INK, fontsize=10.5)
    _legend(ax, title="shots per step S", loc="upper right")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"wrote {path}")


def plot_ipc_vs_shots(run, path):
    import matplotlib.pyplot as plt

    finite = sorted(run["blocks"])
    degrees = sorted({int(d) for rows in run["blocks"].values() for r in rows
                      for d in r["per_degree"]})
    sim = run["sim"]["m"] if run["sim"] else None
    x_inf = 10 ** (np.log10(finite[-1]) + 1)

    def series(key, deg=None):
        st = [_block_stats(run["blocks"][S], key, deg) for S in finite]
        return np.array([a for a, _ in st]), np.array([b for _, b in st])

    def inf_value(key, deg=None):
        if sim is None:
            return None
        return sim[key] if deg is None else sim[key].get(deg, sim[key].get(str(deg), 0.0))

    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    ms_deg, ms_tot = 5, 7  # one marker size for all degrees, the total a little bigger
    lines = [("total", series("ipc_total"), inf_value("ipc_total"), INK, 2.6, ms_tot)]
    for j, d in enumerate(degrees):
        m, s = series("per_degree", d)
        if np.any(m > 0) or (sim is not None and inf_value("per_degree", d) > 0):
            lines.append((f"degree {d}", (m, s), inf_value("per_degree", d),
                          DEG_COLORS[j % len(DEG_COLORS)], 1.8, ms_deg))
    for lab, (m, s), inf, col, lw, ms in lines:
        ax.plot(finite, m, "-o", color=col, lw=lw, ms=ms, label=lab, zorder=3)
        if np.any(s > 0):
            ax.fill_between(finite, m - s, m + s, color=col, alpha=0.18, lw=0, zorder=2)
        if inf is not None:
            ax.plot([x_inf], [inf], "o", color=col, ms=ms, zorder=3)
    # direct labels on the total only (decades and S=∞)
    m_tot, inf_tot = lines[0][1][0], lines[0][2]
    pts = [(S, m_tot[finite.index(S)]) for S in LABEL_SHOTS if S in finite]
    pts += [(x_inf, inf_tot)] if inf_tot is not None else []
    for xv, yv in pts:
        ax.annotate(f"{yv:.2f}", (xv, yv), textcoords="offset points", xytext=(0, 7),
                    ha="center", va="bottom", fontsize=8, color=INK)
    _shot_axis(ax, finite, x_inf if sim is not None else None)
    top = max([m_tot.max()] + ([inf_tot] if inf_tot is not None else []))
    ax.set_ylim(0, top * 1.15)
    _style(ax)
    ax.set_xlabel("shots per step S", color=INK)
    ax.set_ylabel("IPC", color=INK)
    ax.set_title("Information Processing Capacity per degree over number of shots\n"
                 + obs_line(run["features"], run["n_features"]), color=INK, fontsize=10.5)
    _legend(ax, loc="upper left")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"wrote {path}")


def plot_device_topology(run, path):
    """The patch on the real device, errors from the calibration at run time."""
    from qiskit.transpiler import CouplingMap

    from hw_storage import calibration_properties

    plan, P = run["plan"], run["plan"]["patches"][0]
    props, _ = calibration_properties(run["d"], plan["data_seeds"][0])
    two = "cz" if any(g["gate"] == "cz" for g in props["gates"]) else "ecr"
    gate = {(g["gate"], tuple(sorted(g["qubits"]))):
            next((x["value"] for x in g["parameters"] if x["name"] == "gate_error"), None)
            for g in props["gates"]}
    qprop = lambda q, name: next((x["value"] for x in props["qubits"][q] if x["name"] == name),
                                 None)
    phys = P["phys"]
    q1 = {p: gate[("sx", (p,))] for p in phys}
    ro = {p: qprop(p, "readout_error") for p in phys}
    q2 = {tuple(sorted((phys[a], phys[b]))): gate.get((two, tuple(sorted((phys[a], phys[b])))))
          for a, b in P["edges"]}
    chip = sorted({q for (g, q) in gate if g == two})
    G, pos = chip_coordinates(CouplingMap([list(e) for e in chip]))
    date = str(props.get("last_update_date", "?"))[:10]
    draw_patch(phys, set(P["io_phys"]), q1, ro, q2, two, G, pos, path,
               f"{len(phys)}-qubit topology patch on {plan['backend']} (calibration {date})")


# ---------------------------------------------------------------------------- comparison


def compare_delay(runs, path, S_cmp, col, max_tau=MAX_TAU):
    """C(τ) of every run on the device at S_cmp (left) and of its simulation at S=∞ (right)."""
    import matplotlib.pyplot as plt

    with_sim = any(run["sim"] for run in runs.values())
    fig, axes = plt.subplots(1, 2 if with_sim else 1, figsize=(11, 4.2) if with_sim else (6, 4.2),
                             sharey=True, constrained_layout=True, squeeze=False)
    axes = axes[0]
    x = np.arange(max_tau + 1)
    for name, run in runs.items():
        if S_cmp in run["by_S"]:
            axes[0].plot(x, _total(run["by_S"][S_cmp]["by_delay"], max_tau + 1), "-o", ms=4,
                         lw=2, color=col[name], label=name, zorder=3)
        if with_sim and run["sim"]:
            axes[1].plot(x, _total(run["sim"]["m"]["by_delay"], max_tau + 1), "--o", ms=4,
                         lw=2, color=col[name],
                         label=f"{name}: {run['sim']['name']}, T={run['sim']['T']}", zorder=3)
    for ax, title in zip(axes, (f"device, {_label(S_cmp)}", "simulation, S = ∞  "
                                                             "(infinite-shot limit)")):
        ax.set_xlim(-0.5, max_tau + 0.5)
        ax.set_xticks(x)
        _style(ax)
        ax.set_xlabel("delay τ", color=INK)
        ax.set_title(title, color=INK, fontsize=10.5)
    axes[0].set_ylabel("Total IPC", color=INK)
    _legend(axes[0], title="hardware run", loc="upper right")
    if with_sim and axes[1].get_lines():
        _legend(axes[1], title="hardware run: simulated reservoir", loc="upper right")
    kind = next(iter(runs.values()))["features"]
    fig.suptitle("Total Information Processing Capacity (IPC) over input delay τ\n"
                 + obs_line(kind),  color=INK, fontsize=11)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"wrote {path}")


def compare_shots(runs, path, col):
    """Total IPC over S of every run (band = ±1 std over shot blocks), simulation S=∞ after
    the axis break."""
    import matplotlib.pyplot as plt

    finite = sorted({S for run in runs.values() for S in run["blocks"]})
    x_inf = 10 ** (np.log10(finite[-1]) + 1)
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    top = 0.0
    for name, run in runs.items():
        Ss = sorted(run["blocks"])
        st = [_block_stats(run["blocks"][S], "ipc_total") for S in Ss]
        m, sd = np.array([a for a, _ in st]), np.array([b for _, b in st])
        ax.plot(Ss, m, "-o", ms=5, lw=2, color=col[name], label=name, zorder=3)
        ax.fill_between(Ss, m - sd, m + sd, color=col[name], alpha=0.18, lw=0, zorder=2)
        top = max(top, (m + sd).max())
        if run["sim"]:
            ax.plot([x_inf], [run["sim"]["m"]["ipc_total"]], "o", ms=5, color=col[name],
                    zorder=3)
            top = max(top, run["sim"]["m"]["ipc_total"])
    _shot_axis(ax, finite, x_inf if any(run["sim"] for run in runs.values()) else None)
    ax.set_ylim(0, top * 1.08)
    _style(ax)
    ax.set_xlabel("shots per step S", color=INK)
    ax.set_ylabel("Total IPC", color=INK)
    kind = next(iter(runs.values()))["features"]
    ax.set_title("Total Information Processing Capacity over number of shots\n"
                 + obs_line(kind), color=INK, fontsize=10.5)
    _legend(ax, title="hardware run", loc="upper left", fontsize=7.5)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"wrote {path}")


def main(argv=None):
    p = argparse.ArgumentParser(description="Figures of IBM device runs (results/hardware/).")
    p.add_argument("names", nargs="+", help="hardware runs (folders in results/hardware/)")
    p.add_argument("--features", default="local2,local1,dist1,dist2",
                   help="observable sets ")
    p.add_argument("--compare", default=None,
                   help="also write the comparison of all runs to results/hardware/<folder>/")
    p.add_argument("--compare_shots", type=int, default=10000,
                   help="S of the left panel of the delay comparison")
    p.add_argument("--source", choices=["hw", "sim"], default="hw",
                   help="device shots or the Aer shots of experiments/hardware.py simulate")
    p.add_argument("--T", type=int, default=None, help="which PUB of a multi-T plan")
    p.add_argument("--shots", type=parse_int_list, default=DEFAULT_SHOTS,
                   help="shot numbers S of ipc_vs_shots.png (IPC of up to --max_blocks blocks each)")
    p.add_argument("--max_blocks", type=int, default=10)
    p.add_argument("--sim_production", default=None,
                   type=lambda s: dict(x.split("=", 1) for x in s.split(",") if x.strip()),
                   help="S=inf simulation reference per hardware run e.g. fez12_L2_main_dd=fez12_opt495")
    o = p.parse_args(argv)
    sims = o.sim_production or {}
    unknown = set(sims) - set(o.names)
    if unknown:
        p.error(f"--sim_production names runs that are not plotted: {sorted(unknown)}")
    import matplotlib

    matplotlib.use("Agg")
    col = _run_colors(o.names)
    done = set()
    for kind in o.features.split(","):
        runs = {}
        for name in o.names:
            run = load_hw(name, kind, o.source, o.T, o.shots, o.max_blocks, sims.get(name))
            if run is None:
                continue
            runs[name] = run
            d, sfx = run["d"], run["sfx"]
            plot_delay_shots(run, os.path.join(d, f"ipc_total_delay_shots{sfx}.png"))
            plot_ipc_vs_shots(run, os.path.join(d, f"ipc_vs_shots{sfx}.png"))
            if name not in done:
                plot_device_topology(run, os.path.join(d, "device_topology.png"))
                done.add(name)
        if o.compare and runs:
            d = os.path.join(HARDWARE_DIR, o.compare)
            os.makedirs(d, exist_ok=True)
            sfx = "" if kind == "local2" else f"_{kind}"
            vs = "_vs_inf" if any(run["sim"] for run in runs.values()) else ""
            compare_delay(runs, os.path.join(d, f"ipc_total_delay_S{o.compare_shots}{vs}{sfx}.png"),
                          o.compare_shots, col)
            compare_shots(runs, os.path.join(d, f"ipc_total_vs_shots{sfx}.png"), col)


if __name__ == "__main__":
    main()
