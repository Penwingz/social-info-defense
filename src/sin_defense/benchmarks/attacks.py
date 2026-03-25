"""Synthetic attack injection into GraphSnapshot objects for benchmark evaluation."""

from __future__ import annotations

import copy
import logging
from dataclasses import replace

import networkx as nx
import numpy as np

from sin_defense.data.schema import GraphSnapshot, WindowedGraphState
from .schema import AttackSpec

logger = logging.getLogger(__name__)


def _copy_snap(snap: GraphSnapshot, new_graph: nx.DiGraph, label: bool) -> GraphSnapshot:
    """Return a shallow copy of ``snap`` with a new graph and attack_label."""
    return GraphSnapshot(
        window_index=snap.window_index,
        window_start=snap.window_start,
        window_end=snap.window_end,
        graph=new_graph,
        dataset_name=snap.dataset_name,
        attack_label=label,
        meta=dict(snap.meta),
    )


def _top_degree_node(G: nx.DiGraph, rng: np.random.Generator) -> int:
    """Return the node with the highest out-degree (break ties randomly)."""
    if G.number_of_nodes() == 0:
        raise ValueError("Graph has no nodes.")
    degrees = dict(G.out_degree())
    max_deg = max(degrees.values())
    candidates = [n for n, d in degrees.items() if d == max_deg]
    return int(rng.choice(candidates))


def inject_roam(snap: GraphSnapshot, budget: int, seed: int) -> GraphSnapshot:
    """Remove up to ``budget`` out-edges from the top-degree node (lowers betweenness)."""
    rng = np.random.default_rng(seed)
    G = snap.graph.copy()
    if G.number_of_edges() == 0:
        return _copy_snap(snap, G, label=True)

    target = _top_degree_node(G, rng)
    edges = list(G.out_edges(target))
    rng.shuffle(edges)
    removed = 0
    for u, v in edges:
        if removed >= budget:
            break
        G.remove_edge(u, v)
        removed += 1

    logger.debug("inject_roam: window=%d removed %d edges", snap.window_index, removed)
    return _copy_snap(snap, G, label=True)


def inject_guardian(snap: GraphSnapshot, budget: int, seed: int) -> GraphSnapshot:
    """Add ``budget`` random edges to dilute structural uniqueness."""
    rng = np.random.default_rng(seed)
    G = snap.graph.copy()
    nodes = list(G.nodes())
    if len(nodes) < 2:
        return _copy_snap(snap, G, label=True)

    added = 0
    attempts = 0
    max_attempts = budget * 10
    while added < budget and attempts < max_attempts:
        u, v = rng.choice(nodes, size=2, replace=False)
        u, v = int(u), int(v)
        if not G.has_edge(u, v):
            G.add_edge(u, v)
            added += 1
        attempts += 1

    logger.debug("inject_guardian: window=%d added %d edges", snap.window_index, added)
    return _copy_snap(snap, G, label=True)


def inject_seladon(snap: GraphSnapshot, budget: int, seed: int) -> GraphSnapshot:
    """Add edges between neighbours of the top-degree node (raises clustering, lowers degree_std)."""
    rng = np.random.default_rng(seed)
    G = snap.graph.copy()
    if G.number_of_nodes() < 2:
        return _copy_snap(snap, G, label=True)

    target = _top_degree_node(G, rng)
    neighbours = np.array(list(set(list(G.successors(target)) + list(G.predecessors(target)))))

    added = 0
    if len(neighbours) >= 2:
        # Sample random pairs instead of enumerating all O(N²) combinations.
        # The top node in large real graphs can have 10k+ neighbours, making
        # full pair enumeration produce ~50M tuples and hang indefinitely.
        attempts = 0
        max_attempts = budget * 20
        while added < budget and attempts < max_attempts:
            idx = rng.choice(len(neighbours), size=2, replace=False)
            u, v = int(neighbours[idx[0]]), int(neighbours[idx[1]])
            if not G.has_edge(u, v):
                G.add_edge(u, v)
                added += 1
            attempts += 1

    logger.debug("inject_seladon: window=%d added %d edges", snap.window_index, added)
    return _copy_snap(snap, G, label=True)


def inject_shrink(snap: GraphSnapshot, budget: int, seed: int) -> GraphSnapshot:
    """Like ROAM but with a doubled budget (more aggressive edge removal)."""
    return inject_roam(snap, budget=max(budget, budget * 2), seed=seed)


def inject_coordinated_roam(
    snaps: list[GraphSnapshot],
    budget_per_window: int,
    seed: int,
) -> list[GraphSnapshot]:
    """Apply small ROAM to each snapshot in ``snaps`` (coordinated multi-window attack)."""
    result = []
    for i, snap in enumerate(snaps):
        result.append(inject_roam(snap, budget=budget_per_window, seed=seed + i))
    return result


def inject_tame(
    snap_a: GraphSnapshot,
    snap_b: GraphSnapshot,
    budget: int,
    seed: int,
) -> tuple[GraphSnapshot, GraphSnapshot]:
    """Move ``budget`` edges from snap_a to snap_b (temporal timing shift)."""
    rng = np.random.default_rng(seed)
    G_a = snap_a.graph.copy()
    G_b = snap_b.graph.copy()

    edges_a = list(G_a.edges())
    rng.shuffle(edges_a)
    moved = 0
    for u, v in edges_a[:budget]:
        G_a.remove_edge(u, v)
        if not G_b.has_edge(u, v):
            G_b.add_edge(u, v)
        moved += 1

    logger.debug("inject_tame: moved %d edges from window %d to %d",
                 moved, snap_a.window_index, snap_b.window_index)
    return (
        _copy_snap(snap_a, G_a, label=True),
        _copy_snap(snap_b, G_b, label=True),
    )


_INJECTOR_MAP = {
    "ROAM": inject_roam,
    "GUARDIAN": inject_guardian,
    "SELADON": inject_seladon,
    "SHRINK": inject_shrink,
}

_TECHNIQUE_NAMES = list(_INJECTOR_MAP.keys()) + ["COORDINATED", "TAME"]


class AttackGenerator:
    """Injects synthetic attack campaigns into a WindowedGraphState."""

    def __init__(self, budget_fraction: float = 0.15, seed: int = 42) -> None:
        if not (0.0 < budget_fraction < 1.0):
            raise ValueError("budget_fraction must be in (0, 1).")
        self.budget_fraction = budget_fraction
        self.seed = seed

    def inject_single(
        self,
        state: WindowedGraphState,
        technique: str,
        n_windows: int,
        coordinated: bool = False,
    ) -> tuple[WindowedGraphState, AttackSpec]:
        """Inject one technique into ``n_windows`` windows and return the attacked state + spec."""
        technique = technique.upper()
        if technique not in _TECHNIQUE_NAMES:
            raise ValueError(f"Unknown technique {technique!r}. Choose from {_TECHNIQUE_NAMES}.")

        rng = np.random.default_rng(self.seed)
        snaps = list(state.snapshots)
        n = len(snaps)
        n_windows = min(n_windows, n)

        if coordinated or technique in ("COORDINATED", "TAME"):
            max_start = max(0, n - n_windows)
            start = int(rng.integers(0, max_start + 1))
            chosen_indices = list(range(start, start + n_windows))
        else:
            chosen_indices = sorted(
                rng.choice(n, size=n_windows, replace=False).tolist()
            )

        budget_per_window = max(
            1, int(self.budget_fraction * snaps[chosen_indices[0]].graph.number_of_edges())
        )

        snaps_copy = list(snaps)

        if technique == "COORDINATED":
            attacked = inject_coordinated_roam(
                [snaps_copy[i] for i in chosen_indices],
                budget_per_window=budget_per_window,
                seed=self.seed,
            )
            for pos, i in enumerate(chosen_indices):
                snaps_copy[i] = attacked[pos]

        elif technique == "TAME" and len(chosen_indices) >= 2:
            for k in range(0, len(chosen_indices) - 1, 2):
                ia, ib = chosen_indices[k], chosen_indices[k + 1]
                na, nb = inject_tame(snaps_copy[ia], snaps_copy[ib],
                                     budget=budget_per_window, seed=self.seed + k)
                snaps_copy[ia] = na
                snaps_copy[ib] = nb

        else:
            injector = _INJECTOR_MAP.get(technique, inject_roam)
            for pos, i in enumerate(chosen_indices):
                snaps_copy[i] = injector(snaps_copy[i], budget=budget_per_window,
                                         seed=self.seed + pos)

        attacked_set = set(chosen_indices)
        final_snaps = []
        for i, s in enumerate(snaps_copy):
            if i not in attacked_set and s.attack_label is None:
                s = _copy_snap(s, s.graph, label=False)
            final_snaps.append(s)

        new_state = WindowedGraphState(
            snapshots=final_snaps,
            dataset_name=state.dataset_name,
            window_freq=state.window_freq,
        )
        spec = AttackSpec(
            technique=technique,
            target_windows=tuple(snaps[i].window_index for i in chosen_indices),
            budget_per_window=budget_per_window,
            seed=self.seed,
            coordinated=coordinated or technique == "COORDINATED",
        )
        logger.info(
            "Injected %s into %d windows (budget=%d).", technique, n_windows, budget_per_window
        )
        return new_state, spec
