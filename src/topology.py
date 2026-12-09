"""Device topologies."""

import networkx as nx
import numpy as np
from qiskit.transpiler import CouplingMap


TOPOLOGIES = ("grid", "heavyhex")


def _undirected_graph(coupling_map):
    return nx.Graph(sorted({tuple(sorted(e)) for e in coupling_map.get_edges()}))


def load_fake_backend(name):
    """Fake IBM backend with realistic calibration data, e.g. 'FakeFez' (156q Heron).

    Requires `qiskit-ibm-runtime`.
    """
    try:
        from qiskit_ibm_runtime import fake_provider
    except ImportError as err:
        raise ImportError(
            "fake IBM backends need `pip install qiskit-ibm-runtime`"
        ) from err
    try:
        return getattr(fake_provider, name)()
    except AttributeError as err:
        raise ValueError(f"unknown fake backend {name!r} (e.g. FakeFez, FakeTorino)") from err


def bfs_subgraph_nodes(coupling_map, n, root=None, exclude=(), seed=None):
    """n physical qubits forming a connected, compact patch (BFS from root).

    root: explicit start qubit; else a random qubit if seed is given, else the centre.
    """
    G = _undirected_graph(coupling_map)
    G.remove_nodes_from(exclude)
    G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    if n > G.number_of_nodes():
        raise ValueError(f"n={n} > {G.number_of_nodes()} usable qubits")
    if root is None and seed is not None:
        root = int(np.random.default_rng(seed).choice(sorted(G.nodes)))
    elif root is None:
        ecc = nx.eccentricity(G)
        root = min(G.nodes, key=lambda q: (ecc[q], q))
    order, seen, frontier = [root], {root}, [root]
    while len(order) < n:
        nxt = []
        for q in frontier:
            for nb in sorted(G.neighbors(q)):
                if nb not in seen:
                    seen.add(nb)
                    nxt.append(nb)
        if not nxt:
            break
        order.extend(nxt)
        frontier = nxt
    return sorted(order[:n])


def device_subgraph(n, full_cmap, seed=None, root=None, exclude=()):
    """Connected n-qubit sub-graph of a coupling map (device or abstract lattice).

    Returns (coupling_map, physical_qubits):
      coupling_map    : CouplingMap on 0..n-1 (relabelled, bidirectional)
      physical_qubits : physical qubit for each logical qubit -> use as initial_layout
    """
    phys = bfs_subgraph_nodes(full_cmap, n, root=root, exclude=exclude, seed=seed)
    relabel = {p: i for i, p in enumerate(phys)}
    G = _undirected_graph(full_cmap).subgraph(phys)
    edges = [(relabel[a], relabel[b]) for a, b in G.edges]
    edges += [(b, a) for a, b in edges]
    cmap = CouplingMap(edges)
    assert cmap.size() == n and cmap.is_connected()
    return cmap, phys


def build_topology(topology=None, n_qubits=None, grid_structure=None, backend=None,
                   layout_seed=None, distance=7):
    """Single entry point used by evaluate.py and the experiment scripts.

    backend given (name or fake backend object; topology must be None):
        n_qubits patch of the device -> (cmap, physical qubits, backend object)
    else topology = "grid"     -> (CouplingMap.from_grid(*grid_structure), None, None)
         topology = "heavyhex" -> (patch of from_heavy_hex(distance), its qubits, None)
    """
    if backend is not None:
        if topology is not None:
            raise ValueError("give either a backend or a topology, not both")
        if n_qubits is None:
            raise ValueError("n_qubits is required with a backend")
        if isinstance(backend, str):
            backend = load_fake_backend(backend)
        cmap, phys = device_subgraph(n_qubits, backend.coupling_map, seed=layout_seed)
        return cmap, phys, backend
    if topology == "grid":
        if layout_seed is not None:
            raise ValueError("layout_seed has no effect on a grid (no patch selection)")
        if grid_structure is None:
            raise ValueError("grid_structure is required for topology 'grid'")
        rows, cols = grid_structure
        return CouplingMap.from_grid(rows, cols), None, None
    if topology == "heavyhex":
        if n_qubits is None:
            raise ValueError("n_qubits is required for topology 'heavyhex'")
        full = CouplingMap.from_heavy_hex(distance, bidirectional=True)
        cmap, phys = device_subgraph(n_qubits, full, seed=layout_seed)
        return cmap, phys, None
    if topology is None:
        raise ValueError("give a backend (e.g. 'FakeFez') or a topology ('grid'/'heavyhex')")
    raise ValueError(f"unknown topology {topology!r}")


def parse_grid(s):
    """'3,2' -> (3, 2) (--grid_structure)."""
    return tuple(int(x) for x in s.split(","))
