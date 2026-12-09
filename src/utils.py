"""Support code shared by the scripts in experiments/ and analysis/."""

import os


# ----------------------------------------------------------------------- paths

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(REPO_DIR, "results")
PRODUCTION_DIR = os.path.join(RESULTS_DIR, "production")
HARDWARE_DIR = os.path.join(RESULTS_DIR, "hardware")


# ------------------------------------------------------------------------- cli

def add_device_args(parser, default_topology=None):
    """--backend | --topology (exactly one), plus size, layout seed and noise options."""
    from topology import TOPOLOGIES, parse_grid

    g = parser.add_argument_group("device")
    g.add_argument("--backend", default=None,
                   help="fake IBM backend, e.g. FakeFez: random patch + device noise")
    g.add_argument("--topology", choices=TOPOLOGIES, default=default_topology,
                   help="abstract structure with GenericBackendV2 noise (if no --backend)")
    g.add_argument("--n_qubits", type=int, default=None, help="patch size (backend/heavyhex)")
    g.add_argument("--grid_structure", type=parse_grid, default=None, help="grid, e.g. 3,2")
    g.add_argument("--layout_seed", type=int, default=None,
                   help="random patch position (backend/heavyhex); default: central patch")
    g.add_argument("--noise", choices=["device", "ideal"], default="device")
    g.add_argument("--backend_seed", type=int, default=1234,
                   help="seed of the GenericBackendV2 noise, the random I/O-qubit choice and "
                        "the gate-angle disorder (--J_std/--h_std/--b_std)")


def check_device_args(parser, args):
    """Validate add_device_args options; a default topology yields to --backend."""
    if args.backend is not None and args.topology is not None:
        if args.topology == parser.get_default("topology"):
            args.topology = None  # only the default was set
        else:
            parser.error("give either --backend or --topology, not both")
    if args.backend is None and args.topology is None:
        parser.error("give --backend (e.g. FakeFez) or --topology grid|heavyhex")
    if (args.backend is not None or args.topology == "heavyhex") and args.n_qubits is None:
        parser.error("--n_qubits is required with --backend / --topology heavyhex")
    if args.topology == "grid":
        if args.grid_structure is None:
            parser.error("--grid_structure is required for --topology grid")
        if args.layout_seed is not None:
            parser.error("--layout_seed has no effect on a grid")
    return args


def device_kwargs(args):
    """Keyword arguments for evaluate.evaluate from add_device_args options."""
    return dict(topology=args.topology, backend=args.backend, n_qubits=args.n_qubits,
                grid_structure=args.grid_structure, layout_seed=args.layout_seed,
                noise=args.noise, backend_seed=args.backend_seed)


def add_disorder_args(parser):
    """--J_std / --h_std / --b_std: per-brick, per-step gate-angle disorder (0 = off)."""
    g = parser.add_argument_group("gate-angle disorder")
    for par in ("J", "h", "b"):
        g.add_argument(f"--{par}_std", type=float, default=0.0,
                       help=f"std of the per-brick, per-step {par} (mean = --{par}); "
                            "seeded by --backend_seed per physical coupler")


def disorder_kwargs(args):
    return dict(J_std=getattr(args, "J_std", 0.0), h_std=getattr(args, "h_std", 0.0),
                b_std=getattr(args, "b_std", 0.0))


def parse_int_list(s):
    return [int(x) for x in s.split(",") if x.strip()]


def parse_layout_list(s):
    """'central,1,2' -> [None, 1, 2] (None = most central patch)."""
    return [None if x.strip().lower() in ("central", "none") else int(x)
            for x in s.split(",") if x.strip()]


def layout_label(L):
    return "central" if L is None else str(L)


# -------------------------------------------------------------------- plotting

SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def chip_coordinates(cmap):
    """Heavy-hex drawing coordinates. IBM Heron/Eagle numbering: rows of r qubits followed
    by bridge qubits that sit below their upper neighbour; fallback: kamada-kawai."""
    import networkx as nx

    G = nx.Graph(sorted({tuple(sorted(e)) for e in cmap.get_edges()}))
    nodes = sorted(G.nodes)
    pos, y, x, q = {}, 0, 0, 0
    try:
        while q <= nodes[-1]:
            row = [q]
            while row[-1] + 1 in G[row[-1]]:  # a row is a run of consecutive neighbours
                row.append(row[-1] + 1)
            if len(row) > 1:
                for i, r in enumerate(row):
                    pos[r] = (i, -y)
                y += 1
            else:  # bridge qubits: below their already placed neighbour
                above = [nb for nb in G[q] if nb in pos]
                if not above:
                    raise ValueError
                pos[q] = (pos[min(above)][0], -y)
                if q + 1 not in G or not any(nb in pos and nb < q for nb in G[q + 1]):
                    y += 1
            q = row[-1] + 1
        if set(pos) != set(nodes):
            raise ValueError
        return G, pos
    except (ValueError, KeyError):
        return G, nx.kamada_kawai_layout(G)
