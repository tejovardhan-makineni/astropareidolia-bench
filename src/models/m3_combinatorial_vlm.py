#!/usr/bin/env python3
"""
M3 — Combinatorial Graph Search + Contrastive VLM (src/models/m3_combinatorial_vlm.py).
Implements BOTH Monte Carlo Tree Search (MCTS) and Genetic Subgraph Search over planar
Delaunay / k-NN edges, penalizing edge crossings, acute angles (<20°), and faint-star jumps,
rendered as standardized white-on-black line drawings and scored against SigLIP-SO400M and CLIP-ViT-L/14.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Set, Tuple

import networkx as nx
import numpy as np

from src.models.common import (
    Edge,
    build_candidate_graph,
    build_crossing_lookup,
    canonical_edges,
    count_acute_angles,
    count_edge_crossings,
    edge_iou,
    render_stick_figure,
)
from src.models.vlm_scorers import ContrastiveConceptScorer


def geometric_penalty(
    coords: np.ndarray,
    vmag: np.ndarray,
    edges: Sequence[Edge],
    v_ref: float,
    w_cross: float = 0.28,
    w_acute: float = 0.08,
    w_faint: float = 0.035,
) -> float:
    """Explicit penalty on non-planarity, acute angles < 20°, and faint-star magnitude jumps."""
    n_cross = count_edge_crossings(coords, edges)
    n_acute = count_acute_angles(coords, edges, min_deg=20.0)
    faint_jump = 0.0
    for u, v in edges:
        max_m = max(float(vmag[u]), float(vmag[v]))
        diff_m = abs(float(vmag[u]) - float(vmag[v]))
        faint_jump += max(0.0, max_m - (v_ref + 1.8)) + 0.35 * max(0.0, diff_m - 1.5)
    faint_jump /= max(1, len(edges))
    return w_cross * n_cross + w_acute * n_acute + w_faint * faint_jump


def mcts_generate_candidates(
    coords: np.ndarray,
    vmag: np.ndarray,
    cand_edges: List[Edge],
    attrs: Dict[Edge, Dict[str, float]],
    rng: np.random.Generator,
    num_rollouts: int = 36,
    min_edges: int = 4,
    max_edges: int = 12,
) -> List[List[Edge]]:
    """
    Monte Carlo Tree Search (UCB1) over connected planar Delaunay/k-NN edge additions
    starting from salient bright-star seed edges.
    """
    if len(cand_edges) < min_edges:
        return []
    v_ref = float(np.percentile(vmag, 20))
    adj_edges: Dict[int, List[Edge]] = {}
    for e in cand_edges:
        adj_edges.setdefault(e[0], []).append(e)
        adj_edges.setdefault(e[1], []).append(e)

    # Edge heuristic prior for fast tree rollout guidance
    edge_prior: Dict[Edge, float] = {}
    for e in cand_edges:
        a = attrs[e]
        p = math.exp(-1.8 * a["dist"] - 0.35 * max(0.0, a["mean_vmag"] - v_ref))
        if a["is_gabriel"] > 0.5:
            p *= 1.35
        edge_prior[e] = p

    seed_edges = sorted(cand_edges, key=lambda e: edge_prior[e], reverse=True)[:10]
    cross_map = build_crossing_lookup(coords, cand_edges)
    visit_counts: Dict[Tuple[Edge, ...], int] = {}
    value_sums: Dict[Tuple[Edge, ...], float] = {}
    discovered: Dict[Tuple[Edge, ...], List[Edge]] = {}

    for r_i in range(num_rollouts):
        seed_e = seed_edges[r_i % len(seed_edges)]
        cur_set: Set[Edge] = {seed_e}
        cur_nodes: Set[int] = {seed_e[0], seed_e[1]}
        target_len = int(rng.integers(min_edges, max_edges + 1))
        path_states: List[Tuple[Edge, ...]] = []

        for _ in range(target_len - 1):
            state_key = tuple(sorted(cur_set))
            path_states.append(state_key)
            parent_visits = visit_counts.get(state_key, 1)

            # Frontier candidate edges incident to cur_nodes
            frontier: List[Edge] = []
            seen_f: Set[Edge] = set()
            for u in cur_nodes:
                for ne in adj_edges.get(u, []):
                    if ne not in cur_set and ne not in seen_f:
                        seen_f.add(ne)
                        frontier.append(ne)
            if not frontier:
                break

            # Score frontier moves with UCB1 + O(|E|) precomputed crossing lookup
            best_move = None
            best_ucb = -1e9
            for mv in frontier[:14]:
                next_state = tuple(sorted(cur_set | {mv}))
                n_vis = visit_counts.get(next_state, 0)
                q_val = (value_sums.get(next_state, 0.0) / n_vis) if n_vis > 0 else (0.5 * edge_prior[mv])
                ucb = q_val + 0.45 * edge_prior[mv] * math.sqrt(math.log(parent_visits + 1.0) / (1.0 + n_vis))
                if cross_map[mv] & cur_set:
                    ucb -= 0.50
                ucb += float(rng.normal(0.0, 0.03))
                if ucb > best_ucb:
                    best_ucb = ucb
                    best_move = mv

            if best_move is None:
                break
            cur_set.add(best_move)
            cur_nodes.add(best_move[0])
            cur_nodes.add(best_move[1])

        if len(cur_set) >= min_edges:
            final_edges = sorted(cur_set)
            final_key = tuple(final_edges)
            discovered[final_key] = final_edges
            # Structural rollout proxy value before batched VLM evaluation
            prior_mean = float(np.mean([edge_prior[e] for e in final_edges]))
            pen = geometric_penalty(coords, vmag, final_edges, v_ref)
            r_val = prior_mean - pen
            for st in path_states + [final_key]:
                visit_counts[st] = visit_counts.get(st, 0) + 1
                value_sums[st] = value_sums.get(st, 0.0) + r_val

    return list(discovered.values())


def evolve_genetic_population(
    patch_id: str,
    coords: np.ndarray,
    vmag: np.ndarray,
    cand_edges: List[Edge],
    init_pop: List[List[Edge]],
    init_fitness: np.ndarray,
    scorer: ContrastiveConceptScorer,
    rng: np.random.Generator,
    generations: int = 2,
    pop_size: int = 24,
) -> List[Tuple[float, str, List[Edge], float]]:
    """
    Genetic Subgraph Search refining MCTS seed subgraphs via connected subgraph crossover
    and local Delaunay edge-swap / growth / pruning mutations scored by Contrastive VLM.
    Returns list of (penalized_score, best_concept_label, edges, raw_vlm_cosine).
    """
    v_ref = float(np.percentile(vmag, 20))
    adj_edges: Dict[int, List[Edge]] = {}
    for e in cand_edges:
        adj_edges.setdefault(e[0], []).append(e)
        adj_edges.setdefault(e[1], []).append(e)

    order = np.argsort(init_fitness)[::-1][:pop_size]
    pop = [init_pop[i] for i in order]

    evaluated_archive: Dict[Tuple[Edge, ...], Tuple[float, str, List[Edge], float]] = {}

    def batch_score_subgraphs(subgraphs: List[List[Edge]]) -> List[Tuple[float, str, List[Edge], float]]:
        novel_subs = []
        novel_keys = []
        for sg in subgraphs:
            k = tuple(sorted(sg))
            if k not in evaluated_archive and 4 <= len(k) <= 12:
                novel_subs.append(list(k))
                novel_keys.append(k)
        if novel_subs:
            vlm_res = scorer.score_patch_subgraphs_cached(
                patch_id, coords, novel_subs, render_stick_figure, batch_size=64
            )
            for k, sg, (lbl, raw_cos) in zip(novel_keys, novel_subs, vlm_res):
                pen = geometric_penalty(coords, vmag, sg, v_ref)
                tot = raw_cos - pen
                evaluated_archive[k] = (tot, lbl, sg, raw_cos)
        return [evaluated_archive[tuple(sorted(sg))] for sg in subgraphs if tuple(sorted(sg)) in evaluated_archive]

    batch_score_subgraphs(pop)

    for _ in range(generations):
        scored_pop = sorted(
            [evaluated_archive[tuple(sorted(sg))] for sg in pop if tuple(sorted(sg)) in evaluated_archive],
            key=lambda x: x[0],
            reverse=True,
        )
        if len(scored_pop) < 4:
            break
        elites = [x[2] for x in scored_pop[:8]]
        offspring: List[List[Edge]] = []

        while len(offspring) < pop_size - len(elites):
            p1 = elites[int(rng.integers(0, len(elites)))]
            p2 = elites[int(rng.integers(0, len(elites)))]
            # Subgraph union + connected spanning prune if overlapping, else mutate p1
            union_e = set(p1) | set(p2)
            G_u = nx.Graph(list(union_e))
            largest_cc = max(nx.connected_components(G_u), key=len)
            child_set = set( (min(u, v), max(u, v)) for u, v in G_u.subgraph(largest_cc).edges() )
            if len(child_set) > 11:
                # Prune down while preserving connectivity via random spanning tree + 1-2 extra edges
                eb = list(child_set)
                rng.shuffle(eb)
                T = nx.Graph()
                extras = []
                for u, v in eb:
                    if not (T.has_node(u) and T.has_node(v) and nx.has_path(T, u, v)):
                        T.add_edge(u, v)
                    else:
                        extras.append((u, v))
                    if T.number_of_edges() >= 9:
                        break
                child_set = { (min(u, v), max(u, v)) for u, v in T.edges() }
                for ex in extras[:1]:
                    child_set.add(ex)

            # Mutation: add an incident Delaunay/k-NN edge or prune a leaf edge
            nodes_now = {u for e in child_set for u in e}
            if rng.random() < 0.65 and len(child_set) < 12:
                frontier = [
                    ne
                    for u in nodes_now
                    for ne in adj_edges.get(u, [])
                    if ne not in child_set
                ]
                if frontier:
                    mv = frontier[int(rng.integers(0, len(frontier)))]
                    child_set.add(mv)
            elif len(child_set) > 4:
                Gc = nx.Graph(list(child_set))
                leaves = [n_i for n_i, deg in Gc.degree() if deg == 1]
                if leaves:
                    lf = leaves[int(rng.integers(0, len(leaves)))]
                    nbr = next(iter(Gc.neighbors(lf)))
                    rem = (lf, nbr) if lf < nbr else (nbr, lf)
                    child_set.discard(rem)

            if len(child_set) >= 4:
                offspring.append(sorted(child_set))

        batch_score_subgraphs(offspring)
        pop = elites + offspring

    return sorted(evaluated_archive.values(), key=lambda x: x[0], reverse=True)


def predict_m3_combinatorial_vlm(
    patch: Dict,
    scorer: ContrastiveConceptScorer,
    top_k: int = 5,
    max_iou: float = 0.35,
    num_mcts_rollouts: int = 36,
    ga_generations: int = 2,
    seed: int = 42,
) -> List[Dict]:
    """
    Execute MCTS + Genetic Subgraph Search scored by Contrastive VLM (`SigLIP-SO400M` or `CLIP-ViT-L/14`).
    Strictly vertex-locked to real catalog stars in `patch`.
    """
    rng = np.random.default_rng(seed + hash(patch["patch_id"]) % 10007)
    stars = patch["stars"]
    n = len(stars)
    coords = np.array([[s["x_norm"], s["y_norm"]] for s in stars], dtype=float)
    vmag = np.array([s["vmag"] for s in stars], dtype=float)

    cand_edges, attrs = build_candidate_graph(coords, vmag, k_nn=8, max_dist_norm=0.78)
    if len(cand_edges) < 4:
        return []

    mcts_pool = mcts_generate_candidates(
        coords, vmag, cand_edges, attrs, rng=rng, num_rollouts=num_mcts_rollouts
    )
    if not mcts_pool:
        return []

    # Score MCTS pool with VLM in a single fast GPU/MPS memoized batch
    v_ref = float(np.percentile(vmag, 20))
    vlm_init = scorer.score_patch_subgraphs_cached(
        patch["patch_id"], coords, mcts_pool, render_stick_figure, batch_size=64
    )
    init_fit = np.array(
        [
            float(raw_cos) - geometric_penalty(coords, vmag, sg, v_ref)
            for sg, (_, raw_cos) in zip(mcts_pool, vlm_init)
        ],
        dtype=float,
    )

    ranked = evolve_genetic_population(
        patch_id=patch["patch_id"],
        coords=coords,
        vmag=vmag,
        cand_edges=cand_edges,
        init_pop=mcts_pool,
        init_fitness=init_fit,
        scorer=scorer,
        rng=rng,
        generations=ga_generations,
        pop_size=24,
    )

    # Assign distinct calibrated semantic concepts across top diverse candidates (symmetric with M2 & M5)
    valid_cands = []
    for score, _, edges, _ in ranked:
        clean_e = canonical_edges(edges, n)
        if 4 <= len(clean_e) <= 12:
            valid_cands.append((score, clean_e))

    if not valid_cands:
        return []

    raw_mat, cal_mat = scorer.score_patch_subgraphs_matrix_cached(
        patch["patch_id"], coords, [c[1] for c in valid_cands], render_stick_figure, batch_size=64
    )
    selected: List[Dict] = []
    used_cats: Set[str] = set()
    for idx_c, (score, clean_e) in enumerate(valid_cands):
        if not all(edge_iou(clean_e, prev["edges"]) <= max_iou for prev in selected):
            continue
        order_cls = np.argsort(cal_mat[idx_c])[::-1]
        chosen_cls = int(order_cls[0])
        for ci in order_cls:
            if scorer.concepts[int(ci)] not in used_cats:
                chosen_cls = int(ci)
                break
        cname = scorer.concepts[chosen_cls]
        used_cats.add(cname)
        selected.append(
            {
                "label": cname,
                "edges": [[int(u), int(v)] for u, v in clean_e],
                "score": round(float(score), 5),
                "vlm_cosine": round(float(raw_mat[idx_c, chosen_cls]), 5),
            }
        )
        if len(selected) >= top_k:
            break

    return selected
