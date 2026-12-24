#!/usr/bin/env python3
"""
M1 — Perceptual Gestalt Heuristic Baseline (src/models/m1_gestalt.py).
Implements proximity + brightness-weighted Minimum Spanning Tree / Gabriel Graph pruning
without semantic guidance (extending Kemp et al., Psychological Science 2022 perceptual grouping
to top-K multi-hypothesis patch extraction).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import networkx as nx
import numpy as np

from src.models.common import (
    Edge,
    build_candidate_graph,
    canonical_edges,
    edge_iou,
    render_stick_figure,
)


def predict_m1_gestalt(
    patch: Dict,
    top_k: int = 5,
    max_iou: float = 0.35,
    alpha_mag: float = 0.55,
    beta_contrast: float = 0.18,
) -> List[Dict]:
    """
    Generate top-K perceptual Gestalt star groupings on a patch using Gabriel-graph +
    brightness-weighted MST forest thresholding across perceptual salience scales.
    Strictly vertex-locked and purely non-semantic.
    """
    stars = patch["stars"]
    n = len(stars)
    coords = np.array([[s["x_norm"], s["y_norm"]] for s in stars], dtype=float)
    vmag = np.array([s["vmag"] for s in stars], dtype=float)

    cand_edges, attrs = build_candidate_graph(coords, vmag, k_nn=8, max_dist_norm=0.80)
    if not cand_edges:
        return []

    # Build perceptual weight w_ij combining angular proximity, Gabriel emptiness, and brightness
    v_ref = float(np.percentile(vmag, 25))
    weighted_gabriel: List[Tuple[float, Edge]] = []
    for e in cand_edges:
        a = attrs[e]
        gabriel_pen = 1.0 if a["is_gabriel"] > 0.5 else (1.45 + 0.25 * a["gabriel_intruders"])
        w = (
            a["dist"]
            * gabriel_pen
            * np.exp(alpha_mag * (a["mean_vmag"] - v_ref) + beta_contrast * a["diff_vmag"])
        )
        weighted_gabriel.append((float(w), e))
    weighted_gabriel.sort(key=lambda x: x[0])

    # Build full perceptual MST + local Gabriel short cycles across bright-star subsets
    candidates: List[Tuple[float, List[Edge], str]] = []
    bright_caps = [
        min(n, 14),
        min(n, 22),
        min(n, 32),
        min(n, 45),
        n,
    ]
    cut_quantiles = [0.35, 0.48, 0.60, 0.72]

    for b_cap in bright_caps:
        allowed_nodes = set(np.argsort(vmag)[:b_cap].tolist())
        G = nx.Graph()
        sub_weights = []
        for w, (u, v) in weighted_gabriel:
            if u in allowed_nodes and v in allowed_nodes:
                G.add_edge(u, v, weight=w, is_gabriel=attrs[(u, v)]["is_gabriel"])
                sub_weights.append(w)
        if G.number_of_edges() < 3:
            continue

        mst = nx.minimum_spanning_tree(G, weight="weight")
        mst_w = sorted(d["weight"] for _, _, d in mst.edges(data=True))
        if not mst_w:
            continue

        for q in cut_quantiles:
            thresh = float(np.quantile(mst_w, q))
            F = nx.Graph()
            for u, v, d in mst.edges(data=True):
                if d["weight"] <= thresh:
                    F.add_edge(u, v, weight=d["weight"])
            # Permit at most 1 ultra-salient Gabriel closure edge per component (like Dipper bowl / Triangle)
            for comp_nodes in list(nx.connected_components(F)):
                if not (4 <= len(comp_nodes) <= 15):
                    continue
                sub_e = [(min(u, v), max(u, v)) for u, v in F.subgraph(comp_nodes).edges()]
                # Optional cycle-closing Gabriel edge if very low weight
                best_close = None
                best_close_w = thresh * 0.85
                for u in comp_nodes:
                    for v in comp_nodes:
                        if u < v and not F.has_edge(u, v) and G.has_edge(u, v):
                            ed = G[u][v]
                            if ed["is_gabriel"] > 0.5 and ed["weight"] < best_close_w:
                                best_close_w = ed["weight"]
                                best_close = (u, v)
                if best_close is not None:
                    sub_e.append(best_close)
                sub_e = canonical_edges(sub_e, n)
                if len(sub_e) < 4 or len(sub_e) > 12:
                    continue

                used_v = sorted({u for e in sub_e for u in e})
                mean_mag = float(np.mean(vmag[used_v]))
                mean_w = float(np.mean([G[u][v]["weight"] for u, v in sub_e]))
                salience_score = float(np.exp(-1.5 * mean_w) * np.exp(-0.35 * (mean_mag - v_ref)))

                # Purely structural/geometric Gestalt descriptor (no semantic VLM guidance!)
                has_cycle = len(sub_e) >= len(used_v)
                max_deg = max(dict(nx.Graph(sub_e).degree()).values())
                if has_cycle and len(used_v) <= 5:
                    g_label = "triangle" if len(used_v) == 3 else "diamond"
                elif has_cycle:
                    g_label = "looped polygon"
                elif max_deg >= 3:
                    g_label = "branched figure"
                else:
                    g_label = "curved chain"
                candidates.append((salience_score, sub_e, g_label))

    candidates.sort(key=lambda x: x[0], reverse=True)
    selected: List[Dict] = []
    for score, edges, g_label in candidates:
        if all(edge_iou(edges, prev["edges"]) <= max_iou for prev in selected):
            selected.append(
                {
                    "label": g_label,
                    "edges": [[int(u), int(v)] for u, v in edges],
                    "score": round(score, 5),
                }
            )
            if len(selected) >= top_k:
                break

    return selected


def label_m1_gestalt_with_vlm(
    patch: Dict,
    m1_preds: List[Dict],
    scorer,
) -> List[Dict]:
    """
    M1s (M1 + SigLIP Post-Hoc Semantic Labeler): takes M1's exact fast perceptual Gestalt subgraphs
    and assigns distinct calibrated SigLIP-SO400M concept labels across the 150-category vocabulary.
    """
    if not m1_preds:
        return []
    coords = np.array([[s["x_norm"], s["y_norm"]] for s in patch["stars"]], dtype=float)
    subgraphs = [[(int(u), int(v)) for u, v in pr["edges"]] for pr in m1_preds]
    raw_mat, cal_mat = scorer.score_patch_subgraphs_matrix_cached(
        patch["patch_id"], coords, subgraphs, render_stick_figure, batch_size=32
    )
    used_cats = set()
    labeled: List[Dict] = []
    for idx, pr in enumerate(m1_preds):
        order = np.argsort(cal_mat[idx])[::-1]
        chosen_i = int(order[0])
        for ci in order:
            cname = scorer.concepts[int(ci)]
            if cname not in used_cats:
                chosen_i = int(ci)
                break
        cname = scorer.concepts[chosen_i]
        used_cats.add(cname)
        labeled.append(
            {
                "label": cname,
                "edges": pr["edges"],
                "score": pr["score"],
                "vlm_cosine": round(float(raw_mat[idx, chosen_i]), 5),
            }
        )
    return labeled
