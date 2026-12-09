import argparse
import glob
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "src"))

from utils import GRID, INK, INK2, PRODUCTION_DIR, SERIES_COLORS, chip_coordinates

DEG_COLORS = ["#6250d6"] + SERIES_COLORS

SHOT_COLORS = {1_000: "#84b9f3", 10_000: "#338ced", 100_000: "#1b64be", None: "#0e3d7e"}
EXTRA_COLORS = ["#6aabf1", "#257de0", "#1757ac"]
RUN_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2",
              "#ec4647"]
LOG_FLOOR = 1e-4
MAX_TAU = 10


# ---------------------------------------------------------------------------- loading


def outdir(name):
    return os.path.join(PRODUCTION_DIR, name)


def load_parts(name):
    """All task records of a production run, sorted by (layout, backend seed, data seed)."""
    files = sorted(glob.glob(os.path.join(outdir(name), "part_*.pkl")))
    if not files:
        raise SystemExit(f"no part files in {outdir(name)}")
    recs = []
    for f in files:
        with open(f, "rb") as fh:
            rec = pickle.load(fh)
        rec.setdefault("layout_seed", rec["args"].get("layout_seed"))
        rec.setdefault("backend_seed", rec["args"].get("backend_seed"))
        recs.append(rec)
    return sorted(recs, key=lambda r: (r["layout_seed"] is not None, r["layout_seed"] or 0,
                                       r["backend_seed"] or 0, r["data_seed"]))


def by_sim_seed(rec):
    """{simulator_seed: {S: metrics}} of one record (old records: their single seed)."""
    by = rec["result"].get("by_sim_seed")
    if by:
        return by
    return {rec["args"].get("simulator_seed") or 1: rec["result"]["by_shots"]}


def shot_settings(recs):
    """[(label, S)] for S=inf (S=None) and each S (descending)."""
    shots = sorted(recs[0]["result"]["by_shots"], reverse=True)
    return [("S = ∞", None)] + [(f"S = {S:,}", S) for S in shots]


def samples(recs, S):
    """Flat list of dict(m=metrics) over records × simulator seeds. S=None (infinite shots)
    does not depend on the simulator seed: one sample per record."""
    if S is None:
        return [dict(m=r["result"]) for r in recs]
    return [dict(m=by[S]) for r in recs for by in by_sim_seed(r).values()]


def device_errors(backend, phys, cmap):
    """1q (sx) and readout error per physical qubit, 2q error per patch coupler."""
    t = backend.target
    q1 = {p: t["sx"][(p,)].error for p in phys}
    ro = {p: t["measure"][(p,)].error for p in phys}
    two = next(op for op in ("cz", "ecr", "cx") if op in t.operation_names)
    q2 = {}
    for a, b in sorted({tuple(sorted(e)) for e in cmap.get_edges()}):
        pa, pb = phys[a], phys[b]
        props = t[two].get((pa, pb)) or t[two].get((pb, pa))
        q2[(pa, pb)] = props.error if props is not None else None
    return q1, ro, q2, two


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------- plots

def _shot_color(S, i):
    return SHOT_COLORS.get(S, EXTRA_COLORS[i % len(EXTRA_COLORS)])


def _label(S):
    return "S = ∞" if S is None else f"S = {S:,}"


def obs_line(kind, n_features=None):
    """'observables: local2, 10 features'."""
    return f"observables: {kind}" + (f", {n_features} features" if n_features else "")


def _obs(recs):
    return obs_line(recs[0]["args"].get("observables", "local2"), recs[0]["result"]["n_features"])


def _legend(ax, fontsize=8.5, **kw):
    leg = ax.legend(frameon=True, framealpha=0.85, fontsize=fontsize, title_fontsize=fontsize,
                    **kw)
    leg.get_frame().set_edgecolor(INK2)
    leg.get_frame().set_linewidth(0.6)
    return leg


def total_by_delay(smp):
    """(n_samples, n_tau) array of Σ_d C_d(τ), zero-padded to the longest curve."""
    curves = [np.sum([np.asarray(v, float) for v in x["m"]["by_delay"].values()], axis=0)
              for x in smp]
    n = max(len(c) for c in curves)
    return np.array([np.pad(c, (0, n - len(c))) for c in curves])


def plot_delay_shots(recs, path, max_tau=MAX_TAU):
    import matplotlib.pyplot as plt

    settings = shot_settings(recs)
    settings = sorted(settings, key=lambda s: np.inf if s[1] is None else s[1])
    totals = {S: total_by_delay(samples(recs, S)) for _, S in settings}
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    for i, (_, S) in enumerate(settings):
        t = totals[S]
        n = min(t.shape[1], max_tau + 1)
        x = np.arange(n)
        m = t.mean(0)[:n]
        col = _shot_color(S, i)
        ax.plot(x, m, ls="--" if S is None else "-", marker="o",
                ms=4, lw=2, color=col, label=f"{_label(S)}  (IPC = {t.sum(1).mean():.2f})",
                zorder=3)
        if t.shape[0] > 1:
            sd = t.std(0, ddof=1)[:n]
            lo = np.maximum(m - sd, LOG_FLOOR)
            ok = m > 0
            ax.fill_between(x, np.where(ok, lo, np.nan), np.where(ok, m + sd, np.nan),
                            color=col, alpha=0.2, lw=0, zorder=2)
    ax.set_xlim(-0.5, max_tau + 0.5)
    ax.set_xticks(np.arange(0, max_tau + 1, 1 if max_tau <= 16 else max(1, max_tau // 10)))
    _style(ax)
    ax.grid(axis="y", which="minor", color=GRID, lw=0.4)
    ax.set_xlabel("delay τ", color=INK)
    ax.set_ylabel("Total IPC", color=INK)
    ax.set_title("Total Information Processing Capacity (IPC) over input delay τ\n" + _obs(recs),
                 color=INK, fontsize=10.5)
    _legend(ax, title="shots per step S", loc="upper right")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"wrote {path}")


def plot_ipc_vs_shots(recs, path):
    import matplotlib.pyplot as plt

    finite = sorted(S for _, S in shot_settings(recs) if S is not None)
    degrees = list(range(1, recs[0]["args"]["max_degree"] + 1))
    x_inf = 10 ** (np.log10(finite[-1]) + 1)
    xs = finite + [x_inf]

    def series(key, deg=None):
        """(means, stds) over finite S + S=∞."""
        ms, ss = [], []
        for S in finite + [None]:
            v = np.array([x["m"][key] if deg is None else x["m"][key].get(deg, 0.0)
                          for x in samples(recs, S)], float)
            ms.append(v.mean())
            ss.append(v.std(ddof=1) if len(v) > 1 else 0.0)
        return np.array(ms), np.array(ss)

    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    ms_deg, ms_tot = 5, 7  # one marker size for all degrees, the total a little bigger
    lines = [("total", series("ipc_total"), INK, 2.6, ms_tot)]
    for j, d in enumerate(degrees):
        m, s = series("per_degree", d)
        if np.any(m > 0):
            lines.append((f"degree {d}", (m, s), DEG_COLORS[j % len(DEG_COLORS)], 1.8, ms_deg))
    for lab, (m, s), col, lw, ms in lines:
        nf = len(finite)
        ax.plot(finite, m[:nf], "-o", color=col, lw=lw, ms=ms, label=lab, zorder=3)
        if len(finite) > 0 and np.any(s[:nf] > 0):
            ax.fill_between(finite, m[:nf] - s[:nf], m[:nf] + s[:nf], color=col, alpha=0.18,
                            lw=0, zorder=2)
        # S=∞ points all on the ∞ tick, same marker size as the finite S
        ax.plot([x_inf], [m[-1]], "o", color=col, ms=ms, zorder=3)
    # direct labels on the total only
    m_tot = lines[0][1][0]
    for xv, yv in zip(xs, m_tot):
        ax.annotate(f"{yv:.2f}", (xv, yv), textcoords="offset points", xytext=(0, 7),
                    ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xscale("log")
    ax.set_xlim(finite[0] / 2.5, x_inf * 2.5)
    ax.set_xticks(xs, [f"{S:,}" for S in finite] + ["∞"])
    ax.minorticks_off()
    ax.set_ylim(0, max(m_tot) * 1.15)
    _style(ax)
    # axis break between the largest finite S and S=∞
    xb = np.sqrt(finite[-1] * x_inf)
    ax.axvline(xb, color=GRID, lw=1, ls=":", zorder=1)
    kw = dict(transform=ax.get_xaxis_transform(), clip_on=False, color=INK2, fontsize=11,
              ha="center", va="center")
    ax.text(xb, 0, "//", **kw)
    ax.set_xlabel("shots per step S", color=INK)
    ax.set_ylabel("IPC", color=INK)
    ax.set_title("Information Processing Capacity per degree over number of shots\n" + _obs(recs),
                 color=INK, fontsize=10.5)
    _legend(ax, loc="upper left")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"wrote {path}")


def _truncated(name, lo=0.2, hi=1.0):
    """Sequential colormap without its near-white end (light marks stay visible)."""
    from matplotlib import colormaps
    from matplotlib.colors import ListedColormap

    return ListedColormap(colormaps[name](np.linspace(lo, hi, 256)), name=f"{name}_trunc")


def plot_device_topology(recs, path, margin=1.6):
    """The patch of a production run on the fake device, errors from the fake backend."""
    from topology import build_topology

    a, r = recs[0]["args"], recs[0]["result"]
    cmap, phys, backend = build_topology(a["topology"], a["n_qubits"], a["grid_structure"],
                                         a["backend"], a["layout_seed"])
    if backend is None:
        raise SystemExit("device topology needs a --backend run (device error data)")
    q1, ro, q2, two = device_errors(backend, phys, cmap)
    io = {phys[q] for q in r["io_qubits"]}
    G, pos = chip_coordinates(backend.coupling_map)
    draw_patch(phys, io, q1, ro, q2, two, G, pos, path,
               f"{len(phys)}-qubit topology patch from {a['backend']} backend", margin)


def draw_patch(phys, io, q1, ro, q2, two, G, pos, path, title, margin=1.6):
    """The patch on the chip: qubits as discs coloured by the 1q (sx) error
    q1 (colour bar right), couplers q2 {(pa, pb): error} as bars coloured by the 2q error
    (colour bar left), the rest of the chip graph G around the patch in light grey. Readout
    error ro in % next to each patch qubit; the I/O qubits io (measured + reset every step,
    where the readout error acts) are ringed and their RO label is bold."""
    import matplotlib.pyplot as plt
    from matplotlib import cm as mcm
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D

    P = np.array([pos[p] for p in phys])
    (x0, y0), (x1, y1) = P.min(0) - margin, P.max(0) + margin
    inside = lambda q: x0 <= pos[q][0] <= x1 and y0 <= pos[q][1] <= y1
    patch = set(phys)

    cm1, cm2 = _truncated("Blues"), _truncated("Oranges")
    n1 = Normalize(min(q1.values()), max(q1.values()))
    e2 = [v for v in q2.values() if v is not None]
    n2 = Normalize(min(e2), max(e2))

    fig, ax = plt.subplots(figsize=(0.62 * (x1 - x0) + 2.6, 0.62 * (y1 - y0) + 1.3),
                           constrained_layout=True)
    for u, v in G.edges:
        if (inside(u) or inside(v)) and not (u in patch and v in patch):
            ax.plot(*zip(pos[u], pos[v]), color=GRID, lw=5, solid_capstyle="round", zorder=1)
    for q in G.nodes:
        if inside(q) and q not in patch:
            ax.scatter(*pos[q], s=260, color="#efefef", edgecolors="#d6d5cf", lw=1, zorder=2)
            ax.text(*pos[q], str(q), ha="center", va="center", fontsize=6.5, color="#a9a8a0",
                    zorder=3)
    for (pa, pb), err in q2.items():
        ax.plot(*zip(pos[pa], pos[pb]), color=cm2(n2(err)) if err is not None else INK2,
                lw=6, solid_capstyle="butt", zorder=3)
    for p in phys:
        x, y = pos[p]
        c = cm1(n1(q1[p]))
        ax.scatter([x], [y], s=620, color=c, zorder=4,
                   edgecolors=INK if p in io else "white", linewidths=2.6 if p in io else 1.2)
        lum = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
        ax.text(x, y, str(p), ha="center", va="center", fontsize=8, weight="bold",
                color="white" if lum < 0.55 else INK, zorder=5)
        ax.text(x + 0.2, y - 0.2, f"{ro[p] * 100:.1f}%", ha="left", va="top", fontsize=7,
                color=INK if p in io else INK2, weight="bold" if p in io else "normal",
                zorder=5, bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.85))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.axis("off")

    cb2 = fig.colorbar(mcm.ScalarMappable(norm=n2, cmap=cm2), ax=ax, location="left",
                       shrink=0.75, pad=0.01, fraction=0.04)
    cb2.set_label(f"2-qubit ({two.upper()}) error  [×10⁻³]", color=INK)
    cb1 = fig.colorbar(mcm.ScalarMappable(norm=n1, cmap=cm1), ax=ax, location="right",
                       shrink=0.75, pad=0.01, fraction=0.04)
    cb1.set_label("1-qubit (SX) error  [×10⁻⁴]", color=INK)
    from matplotlib.ticker import FuncFormatter
    for cb, sc in ((cb1, 1e4), (cb2, 1e3)):
        cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _, sc=sc: f"{v * sc:.2g}"))
        cb.ax.tick_params(labelsize=7.5, colors=INK2, labelcolor=INK)
        cb.outline.set_edgecolor(INK2)

    handles = [Line2D([], [], ls="", marker="o", ms=11, mfc="white", mec=INK, mew=2.4,
                      label="reset qubits"),
               Line2D([], [], ls="", marker="o", ms=11, mfc="white", mec="#d6d5cf", mew=1,
                      label="memory qubits"),
               Line2D([], [], ls="", marker=r"x$\%$", ms=14, color=INK2,
                      label="readout error")]
    handles[1].set_markeredgecolor("white")
    handles[1].set_markerfacecolor(cm1(0.5))
    leg = ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3,
                    frameon=True, framealpha=0.85, fontsize=8)
    leg.get_frame().set_edgecolor(INK2)
    leg.get_frame().set_linewidth(0.6)
    ax.set_title(title, color=INK, fontsize=11)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"wrote {path}")


# ---------------------------------------------------------------------------- comparison


def _run_label(name):
    return name.removeprefix("fez12_")


def _run_colors(names):
    if len(names) > len(RUN_COLORS):
        raise SystemExit(f"--compare supports at most {len(RUN_COLORS)} runs (one colour each)")
    return dict(zip(names, RUN_COLORS))


def _infinity_axis(ax, finite, x_inf, inf_label="∞"):
    """Log S axis with the S=∞ column after an axis break (as in plot_ipc_vs_shots)."""
    ax.set_xscale("log")
    ax.set_xlim(finite[0] / 2.5, x_inf * 2.5)
    ax.set_xticks(finite + [x_inf], [f"{S:,}" for S in finite] + [inf_label])
    ax.minorticks_off()
    xb = np.sqrt(finite[-1] * x_inf)
    ax.axvline(xb, color=GRID, lw=1, ls=":", zorder=1)
    ax.text(xb, 0, "//", transform=ax.get_xaxis_transform(), clip_on=False, color=INK2,
            fontsize=11, ha="center", va="center")


def compare_delay(runs, path, S_cmp, max_tau=MAX_TAU):
    """Total IPC C(τ) of every run: S = S_cmp (left panel) and S=∞ (right), shared y-axis."""
    import matplotlib.pyplot as plt

    col = _run_colors(list(runs))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, constrained_layout=True)
    x = np.arange(max_tau + 1)
    for ax, S in zip(axes, (S_cmp, None)):
        for name, recs in runs.items():
            if S is not None and S not in recs[0]["result"]["by_shots"]:
                continue
            t = total_by_delay(samples(recs, S))
            t = np.pad(t, ((0, 0), (0, max(0, max_tau + 1 - t.shape[1]))))[:, :max_tau + 1]
            m = t.mean(0)
            ax.plot(x, m, ls="--" if S is None else "-", marker="o", ms=4, lw=2,
                    color=col[name], label=_run_label(name), zorder=3)
            if t.shape[0] > 1:
                sd = t.std(0, ddof=1)
                ax.fill_between(x, m - sd, m + sd, color=col[name], alpha=0.2, lw=0, zorder=2)
        ax.set_xlim(-0.5, max_tau + 0.5)
        ax.set_xticks(x)
        _style(ax)
        ax.set_xlabel("delay τ", color=INK)
        ax.set_title(f"{_label(S)}" + ("  (infinite-shot limit)" if S is None else ""),
                     color=INK, fontsize=10.5)
    axes[0].set_ylabel("Total IPC", color=INK)
    _legend(axes[0], title="production run", loc="upper right")
    kinds = {recs[0]["args"].get("observables", "local2") for recs in runs.values()}
    fig.suptitle("Total Information Processing Capacity (IPC) over input delay τ\n"
                 + ", ".join(obs_line(k) for k in sorted(kinds)), color=INK, fontsize=11)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"wrote {path}")


def compare_shots(runs, path):
    """Total IPC over S of every run (mean ± std over simulator seeds), S=∞ after a break."""
    import matplotlib.pyplot as plt

    col = _run_colors(list(runs))
    finite = sorted({S for recs in runs.values() for S in recs[0]["result"]["by_shots"]})
    x_inf = 10 ** (np.log10(finite[-1]) + 1)
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    top = 0.0
    for name, recs in runs.items():
        Ss = sorted(recs[0]["result"]["by_shots"])
        v = [np.array([x["m"]["ipc_total"] for x in samples(recs, S)], float) for S in Ss]
        m = np.array([a.mean() for a in v])
        sd = np.array([a.std(ddof=1) if len(a) > 1 else 0.0 for a in v])
        inf = samples(recs, None)[0]["m"]["ipc_total"]
        ax.plot(Ss, m, "-o", ms=5, lw=2, color=col[name], label=_run_label(name), zorder=3)
        ax.fill_between(Ss, m - sd, m + sd, color=col[name], alpha=0.18, lw=0, zorder=2)
        ax.plot([x_inf], [inf], "o", ms=5, color=col[name], zorder=3)
        top = max(top, inf, (m + sd).max())
    _infinity_axis(ax, finite, x_inf)
    ax.set_ylim(0, top * 1.08)
    _style(ax)
    ax.set_xlabel("shots per step S", color=INK)
    ax.set_ylabel("Total IPC", color=INK)
    kinds = {recs[0]["args"].get("observables", "local2") for recs in runs.values()}
    ax.set_title("Total Information Processing Capacity over number of shots\n"
                 + ", ".join(obs_line(k) for k in sorted(kinds)), color=INK, fontsize=10.5)
    _legend(ax, title="production run", loc="upper left", fontsize=7.5)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"wrote {path}")


def main(argv=None):
    p = argparse.ArgumentParser(description="Figures of production runs (results/production/).")
    p.add_argument("names", nargs="+", help="production runs (folders in results/production/)")
    p.add_argument("--compare", default=None,
                   help="also write the comparison of all runs to results/production/<folder>/")
    p.add_argument("--compare_shots", type=int, default=10000,
                   help="S of the left panel of the delay comparison")
    o = p.parse_args(argv)
    import matplotlib

    matplotlib.use("Agg")
    for name in o.names:
        recs = load_parts(name)
        d = outdir(name)
        plot_delay_shots(recs, os.path.join(d, "ipc_total_delay_shots.png"))
        plot_ipc_vs_shots(recs, os.path.join(d, "ipc_vs_shots.png"))
        if recs[0]["args"].get("backend"):
            plot_device_topology(recs, os.path.join(d, "device_topology.png"))
    if o.compare:
        runs = {name: load_parts(name) for name in o.names}
        d = os.path.join(PRODUCTION_DIR, o.compare)
        os.makedirs(d, exist_ok=True)
        compare_delay(runs, os.path.join(d, f"ipc_total_delay_S{o.compare_shots}_vs_inf.png"),
                      o.compare_shots)
        compare_shots(runs, os.path.join(d, "ipc_total_vs_shots.png"))


if __name__ == "__main__":
    main()
