"""Reservoir circuit."""

import networkx as nx
import numpy as np
from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
from qiskit.transpiler import CouplingMap


def brickwall_layers(coupling_map):
    """
    Split the undirected edges of a coupling map into non-overlapping layers.
    Brickwall layer 0 is a maximum matching (also used for the Bell pairs); the remaining
    edges are greedily edge-coloured into further layers. The encoding layer (the bricks
    that get the input) is a separate maximal matching.
    Returns (n_qubits, [layer0, layer1, ...], [encoding_layer]) with each layer a list of
    (a, b), a < b.
    """
    cm = (
        coupling_map
        if isinstance(coupling_map, CouplingMap)
        else CouplingMap(list(coupling_map))
    )
    n = cm.size()
    edges = {tuple(sorted(e)) for e in cm.get_edges()}  # drop edge direction
    G = nx.Graph(sorted(edges))

    layer0 = sorted(
        tuple(sorted(e)) for e in nx.max_weight_matching(G, maxcardinality=True)
    )
    encoding_layer = sorted(tuple(sorted(e)) for e in nx.maximal_matching(G))
    encoding_layers = [encoding_layer]
    rest = nx.Graph(sorted(edges - set(layer0)))
    layers = [layer0]
    if rest.number_of_edges():
        col = nx.coloring.greedy_color(nx.line_graph(rest), strategy="largest_first")
        for c in sorted(set(col.values())):
            layers.append(sorted(tuple(sorted(e)) for e, k in col.items() if k == c))
    return n, layers, encoding_layers


def select_encoding_bricks(coupling_map, m):
    """
    Keep m of the encoding bricks (the maximal matching of brickwall_layers), spread over
    the patch by greedy farthest-first. Brick distance = min graph distance between their
    qubits. Start: the first brick (sorted order) containing the most central qubit
    (smallest eccentricity, ties -> lower index); if the maximal matching leaves that qubit
    out, the first brick nearest to it. Ties later -> lower brick in sorted order.
    Deterministic and independent of the reset qubit choice. Returns a sorted list of edges.
    """
    cm = (
        coupling_map
        if isinstance(coupling_map, CouplingMap)
        else CouplingMap(list(coupling_map))
    )
    bricks = brickwall_layers(cm)[2][0]
    if not 1 <= m <= len(bricks):
        raise ValueError(f"n_enc={m} outside 1..{len(bricks)}")
    if m == len(bricks):
        return list(bricks)
    G = nx.Graph(sorted({tuple(sorted(e)) for e in cm.get_edges()}))
    dist = dict(nx.all_pairs_shortest_path_length(G))
    ecc = nx.eccentricity(G)
    center = min(G.nodes, key=lambda q: (ecc[q], q))
    chosen = [min(bricks, key=lambda e: min(dist[center][x] for x in e))]  # 0 = contains it

    def d(e, f):
        return min(dist[x][y] for x in e for y in f)

    while len(chosen) < m:
        d_min = {e: min(d(e, c) for c in chosen) for e in bricks if e not in chosen}
        far = max(d_min.values())
        chosen.append(min(e for e, v in d_min.items() if v == far))
    return sorted(chosen)


def encoding_layers_for(coupling_map, n_enc=None):
    """Encoding layers of build_circuit: all bricks (n_enc None) or a spread subset."""
    if n_enc is None:
        return brickwall_layers(coupling_map)[2]
    return [select_encoding_bricks(coupling_map, int(n_enc))]


def select_kcenter_qubits(coupling_map, k, qubit_error=None, exclude=()):
    """
    Choose k reset qubits spread as evenly as possible over the coupling graph
    (greedy k-center / farthest-first), so that the readout covers the whole reservoir.

    qubit_error : optional {qubit: error (e.g. readout error)}; at equal distance the qubit
                  with the smaller error wins
    exclude     : qubits that are never chosen (e.g. defective ones)
    Returns the sorted list of qubit indices.
    """
    cm = (
        coupling_map
        if isinstance(coupling_map, CouplingMap)
        else CouplingMap(list(coupling_map))
    )
    G = nx.Graph(sorted({tuple(sorted(e)) for e in cm.get_edges()}))
    G.remove_nodes_from(exclude)
    G = G.subgraph(
        max(nx.connected_components(G), key=len)
    )  # largest connected component
    assert k <= G.number_of_nodes(), "k larger than the number of usable qubits"

    err = qubit_error or {}
    dist = dict(nx.all_pairs_shortest_path_length(G))
    key = lambda q: (err.get(q, 0.0), q)  # Tie-Break

    # start: the most central qubit (smallest eccentricity)
    ecc = nx.eccentricity(G)
    chosen = [min(G.nodes, key=lambda q: (ecc[q], *key(q)))]
    while len(chosen) < k:
        d_min = {q: min(dist[q][c] for c in chosen) for q in G.nodes if q not in chosen}
        far = max(d_min.values())
        chosen.append(min((q for q, d in d_min.items() if d == far), key=key))
    return sorted(chosen)


def select_peripheral_qubits(coupling_map, k, exclude=()):
    """
    Choose the k least-coupled qubits (lowest degree) as reset qubits, so the reset only
    hits the periphery and memory can persist in the highly coupled core.

    Whole degree classes are taken in ascending order while they fit; the class that
    overflows is filled farthest-first (spread out, ties -> lower index). If nothing is
    chosen yet, the start is the candidate with the lowest closeness centrality.
    Returns a sorted list of qubit indices.
    """
    cm = (
        coupling_map
        if isinstance(coupling_map, CouplingMap)
        else CouplingMap(list(coupling_map))
    )
    G = nx.Graph(sorted({tuple(sorted(e)) for e in cm.get_edges()}))
    G.remove_nodes_from(exclude)
    G = G.subgraph(max(nx.connected_components(G), key=len))
    assert k <= G.number_of_nodes(), "k larger than the number of usable qubits"

    deg = dict(G.degree())
    dist = dict(nx.all_pairs_shortest_path_length(G))
    chosen = []
    for d in sorted(set(deg.values())):
        cls = sorted(q for q in G.nodes if deg[q] == d)
        if len(chosen) + len(cls) <= k:
            chosen += cls
            continue
        if not chosen:
            clo = nx.closeness_centrality(G)
            chosen.append(min(cls, key=lambda q: (clo[q], q)))
        while len(chosen) < k:
            d_min = {q: min(dist[q][c] for c in chosen) for q in cls if q not in chosen}
            far = max(d_min.values())
            chosen.append(min(q for q, dq in d_min.items() if dq == far))
        break
    return sorted(chosen)


def readout_step(qc, t, reset_qubits, mode, creg=None):
    """Call at the end of every time step, after encoding + evolution.

    mode="olp"  : mid-circuit measurement of the reset qubits into register c{t}; with `creg`
                  (one register of k*T bits, used by experiments/hardware.py) into its bits t*k ... t*k+k-1.
    mode="exact": no measurement, exact snapshot of the reset-qubit marginal (2^k values; does
                  not disturb the state).
    In all cases the reset qubits are reset afterwards. A non-selective measurement followed
    by a reset is the same channel as the reset alone, so the shot-averaged OLP features
    equal the exact density-matrix values (= infinite-shot OLP).
    """
    if mode == "olp" and creg is not None:
        k = len(reset_qubits)
        qc.measure(reset_qubits, [creg[t * k + i] for i in range(k)])
    elif mode == "olp":
        creg = ClassicalRegister(len(reset_qubits), f"c{t}")
        qc.add_register(creg)
        qc.measure(reset_qubits, creg)
    elif mode == "exact":
        qc.save_probabilities(qubits=list(reset_qubits), label=f"p_{t}")
    else:
        raise ValueError(f"unknown readout mode {mode!r}")
    qc.reset(reset_qubits)


def brick_angles(n_steps, coupling_map, J, h, b, stds, seed, phys=None, n_enc=None):
    """Gate-angle disorder: (J, h, b) of every brick, redrawn at every time step.

    Each brick instance is (role, edge): role 0 = encoding brick, 1 = brickwall brick.
    Its draws come from its own generator default_rng([seed, role, pa, pb]) with pa < pb the
    *physical* qubits of the edge (phys[q], logical if phys is None), so a coupler gets the
    same series in every patch that contains it (a device property, seed = backend_seed).
    Returns {(role, (a, c)): array (n_steps, 3)} of (J, h, b) per step, keyed by the logical
    edge; values are mean + std * N(0, 1). The encoding brick's b column is unused.
    n_enc: only the encoding bricks kept by build_circuit(n_enc=...) (None = all).
    """
    _, layers, _ = brickwall_layers(coupling_map)
    encoding_layers = encoding_layers_for(coupling_map, n_enc)
    phys = list(range(coupling_map.size())) if phys is None else list(phys)
    mean = np.array([J, h, b], dtype=float)
    std = np.asarray(stds, dtype=float)
    out = {}
    for role, edge_layers in ((0, encoding_layers), (1, layers)):
        for layer in edge_layers:
            for a, c in layer:
                pa, pb = sorted((int(phys[a]), int(phys[c])))
                rng = np.random.default_rng([int(seed), role, pa, pb])
                out[(role, (a, c))] = mean + std * rng.standard_normal((n_steps, 3))
    return out


def build_circuit(
    coupling_map,
    u,
    reset_qubits,
    a_in=0.2,
    J=0.5,
    h=0.3,
    b=0.4,
    mode="exact",
    bell_init=True,
    angles=None,
    creg_name=None,
    barriers=True,
    n_enc=None,
):
    """
    The reservoir circuit. Optional Bell pairs on brickwall layer 0, then per input u_t:
        1. ENCODE   : encoding bricks (maximal matching) with RX angle g = a_in*u_t on both
                      qubits
        2. ENTANGLE : all brickwall layers with RX angle b
        3. READOUT  : readout_step(mode) on the reset qubits, then reset
    Brick on (a, c) = RZ(h) on c, RZZ(J), RX on a and c, RZZ(J), RZ(h) on c.
    mode: "exact" (reset marginals, simulate.run_exact) or "olp" (mid-circuit measurement,
    the device circuits of experiments/hardware.py); see readout_step.
    angles: optional per-brick, per-step (J, h, b) from brick_angles(); None -> the scalars
    J, h, b for every brick (gate-angle disorder off).
    creg_name: mode="olp" only; all readouts go into ONE register of that name with k*T bits
    (step t -> bits t*k..t*k+k-1, reset qubits in sorted order) instead of T registers c{t}.
    barriers: False drops every barrier (experiments/hardware.py: lets the transpiler optimize across the
    layers; measure/reset still order the steps). True (default) = the simulated circuit.
    n_enc: keep only n_enc encoding bricks, spread out (select_encoding_bricks); None = all
    bricks of the maximal matching (default, unchanged circuit).
    """
    n, layers, encoding_layer = brickwall_layers(coupling_map)
    if n_enc is not None:
        encoding_layer = encoding_layers_for(coupling_map, n_enc)
    reset = list(reset_qubits)
    assert len(set(reset)) == len(reset) and all(0 <= q < n for q in reset)
    qc = QuantumCircuit(QuantumRegister(n, "q"))
    creg = None
    if creg_name is not None:
        if mode != "olp":
            raise ValueError("creg_name needs mode='olp'")
        creg = ClassicalRegister(len(reset) * len(u), creg_name)
        qc.add_register(creg)

    def barrier():
        if barriers:
            qc.barrier()

    def brick(a, c, th_a, th_c, J_=J, h_=h):
        qc.rz(h_, c)
        qc.rzz(J_, a, c)
        qc.rx(th_a, a)
        qc.rx(th_c, c)
        qc.rzz(J_, a, c)
        qc.rz(h_, c)

    if bell_init:
        for a, c in layers[0]:
            qc.h(a)
            qc.cx(a, c)
        barrier()

    for t, u_t in enumerate(u):
        u_t = u_t[0]
        g = a_in * u_t
        for enc_layer in encoding_layer:
            for a, c in enc_layer:
                if angles is None:
                    brick(a, c, g, g)
                else:  # encoding brick: RX is the input, only J and h are disordered
                    J_t, h_t, _ = angles[(0, (a, c))][t]
                    brick(a, c, g, g, float(J_t), float(h_t))
        barrier()

        # 2) entangling brickwall layers
        for layer in layers:
            for a, c in layer:
                if angles is None:
                    brick(a, c, b, b)
                else:
                    J_t, h_t, b_t = (float(x) for x in angles[(1, (a, c))][t])
                    brick(a, c, b_t, b_t, J_t, h_t)
            barrier()

        readout_step(qc, t, reset_qubits, mode, creg=creg)
    return qc
