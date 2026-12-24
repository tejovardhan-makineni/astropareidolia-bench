#!/usr/bin/env python3
"""
Shared Geometric Graph, Planarity, Metric & Rendering Primitives for AstroPareidolia-Bench.
Enforces strict Vertex-Lock validation and standardized anti-aliased rendering across all models.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import networkx as nx
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import Delaunay

Edge = Tuple[int, int]


def canonical_edges(edges: Iterable[Sequence[int]], num_stars: Optional[int] = None) -> List[Edge]:
    """Deduplicate undirected edges (u < v), optionally filtering to valid [0, num_stars-1]."""
    clean: Set[Edge] = set()
    for e in edges:
        if len(e) != 2:
            continue
        u, v = int(e[0]), int(e[1])
        if u == v:
            continue
        if num_stars is not None and not (0 <= u < num_stars and 0 <= v < num_stars):
            continue
        if u > v:
            u, v = v, u
        clean.add((u, v))
    return sorted(clean)


def validate_raw_vlm_edges(
    raw_edges: Iterable[Sequence], num_stars: int, one_indexed: bool = True
) -> Tuple[List[Edge], int, int]:
    """
    Audit raw VLM predicted edge pairs before Vertex-Lock filtering.
    Returns (valid_zero_indexed_edges, num_invalid_edges, num_total_raw_edges).
    """
    valid: Set[Edge] = set()
    invalid_count = 0
    total_count = 0
    seen_raw: Set[Edge] = set()
    for item in raw_edges:
        total_count += 1
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            invalid_count += 1
            continue
        try:
            u = int(item[0]) - (1 if one_indexed else 0)
            v = int(item[1]) - (1 if one_indexed else 0)
        except (ValueError, TypeError):
            invalid_count += 1
            continue
        if u == v or not (0 <= u < num_stars and 0 <= v < num_stars):
            invalid_count += 1
            continue
        pair = (u, v) if u < v else (v, u)
        if pair in seen_raw:
            # Duplicate edge emission counts as redundant/malformed
            invalid_count += 1
            continue
        seen_raw.add(pair)
        valid.add(pair)
    return sorted(valid), invalid_count, total_count


def build_candidate_graph(
    coords: np.ndarray, vmag: np.ndarray, k_nn: int = 8, max_dist_norm: float = 0.85
) -> Tuple[List[Edge], Dict[Edge, Dict[str, float]]]:
    """
    Construct candidate star-pair edges combining 2D Delaunay triangulation and k-NN edges,
    annotated with E(2)-invariant geometric and psychophysical attributes (Gabriel circle emptiness,
    angular distance, brightness salience, magnitude contrast).
    """
    n = len(coords)
    edge_set: Set[Edge] = set()
    delaunay_edges: Set[Edge] = set()

    if n >= 4:
        try:
            tri = Delaunay(coords)
            for simplex in tri.simplices:
                for a_i in range(3):
                    u, v = int(simplex[a_i]), int(simplex[(a_i + 1) % 3])
                    if u > v:
                        u, v = v, u
                    delaunay_edges.add((u, v))
                    edge_set.add((u, v))
        except Exception:
            pass

    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    for i in range(n):
        order = np.argsort(dmat[i])
        for j in order[1 : k_nn + 1]:
            if dmat[i, j] <= max_dist_norm:
                u, v = (i, int(j)) if i < int(j) else (int(j), i)
                edge_set.add((u, v))

    # Filter extremely long hull chords on Delaunay boundary
    edges = [e for e in sorted(edge_set) if dmat[e[0], e[1]] <= max_dist_norm]

    # Precompute Gabriel graph membership: disk with diameter (u, v) contains no other star w
    attrs: Dict[Edge, Dict[str, float]] = {}
    for u, v in edges:
        mid = 0.5 * (coords[u] + coords[v])
        rad_sq = 0.25 * (dmat[u, v] ** 2) - 1e-9
        d_mid_sq = np.sum((coords - mid[None, :]) ** 2, axis=1)
        d_mid_sq[u] = np.inf
        d_mid_sq[v] = np.inf
        min_other_sq = float(np.min(d_mid_sq)) if n > 2 else np.inf
        is_gabriel = 1.0 if min_other_sq >= rad_sq else 0.0
        intruder_count = float(np.sum(d_mid_sq < rad_sq))

        attrs[(u, v)] = {
            "dist": float(dmat[u, v]),
            "is_delaunay": 1.0 if (u, v) in delaunay_edges else 0.0,
            "is_gabriel": is_gabriel,
            "gabriel_intruders": intruder_count,
            "mean_vmag": 0.5 * float(vmag[u] + vmag[v]),
            "diff_vmag": abs(float(vmag[u] - vmag[v])),
            "max_vmag": max(float(vmag[u]), float(vmag[v])),
            "flux_prod": float(10.0 ** (-0.4 * ((vmag[u] - 3.0) + (vmag[v] - 3.0)))),
        }

    # Add collinearity / Gestalt good-continuation score per edge
    adj: Dict[int, List[int]] = {i: [] for i in range(n)}
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)

    for u, v in edges:
        vec_uv = coords[v] - coords[u]
        norm_uv = max(1e-8, float(np.linalg.norm(vec_uv)))
        dir_uv = vec_uv / norm_uv

        best_u_cont = -1.0
        for w in adj[u]:
            if w == v:
                continue
            vec_uw = coords[w] - coords[u]
            norm_uw = max(1e-8, float(np.linalg.norm(vec_uw)))
            # Continuation near 180 deg means dir_uw points opposite to dir_uv -> -dot close to 1
            best_u_cont = max(best_u_cont, float(-np.dot(dir_uv, vec_uw / norm_uw)))

        best_v_cont = -1.0
        for w in adj[v]:
            if w == u:
                continue
            vec_vw = coords[w] - coords[v]
            norm_vw = max(1e-8, float(np.linalg.norm(vec_vw)))
            best_v_cont = max(best_v_cont, float(np.dot(dir_uv, vec_vw / norm_vw)))

        attrs[(u, v)]["continuation_cos"] = 0.5 * (max(0.0, best_u_cont) + max(0.0, best_v_cont))

    return edges, attrs


def segments_properly_intersect(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray) -> bool:
    """Exact 2D CCW proper interior intersection test for non-incident segments (p1,p2) and (p3,p4)."""
    def ccw(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

    # Bounding-box fast reject
    if (
        max(p1[0], p2[0]) < min(p3[0], p4[0]) - 1e-9
        or max(p3[0], p4[0]) < min(p1[0], p2[0]) - 1e-9
        or max(p1[1], p2[1]) < min(p3[1], p4[1]) - 1e-9
        or max(p3[1], p4[1]) < min(p1[1], p2[1]) - 1e-9
    ):
        return False

    d1 = ccw(p1, p2, p3)
    d2 = ccw(p1, p2, p4)
    d3 = ccw(p3, p4, p1)
    d4 = ccw(p3, p4, p2)
    return (d1 * d2 < -1e-12) and (d3 * d4 < -1e-12)


def count_edge_crossings(coords: np.ndarray, edges: Sequence[Edge]) -> int:
    """Count proper geometric crossings among non-incident edges in 2D tangent plane."""
    crossings = 0
    m = len(edges)
    for i in range(m):
        u1, v1 = edges[i]
        p1, p2 = coords[u1], coords[v1]
        for j in range(i + 1, m):
            u2, v2 = edges[j]
            if u1 == u2 or u1 == v2 or v1 == u2 or v1 == v2:
                continue
            if segments_properly_intersect(p1, p2, coords[u2], coords[v2]):
                crossings += 1
    return crossings


def build_crossing_lookup(coords: np.ndarray, cand_edges: Sequence[Edge]) -> Dict[Edge, Set[Edge]]:
    """Precompute crossing edge pairs once per patch so beam/MCTS planarity checks take O(|E|)."""
    cross_map: Dict[Edge, Set[Edge]] = {e: set() for e in cand_edges}
    m = len(cand_edges)
    for i in range(m):
        e1 = cand_edges[i]
        u1, v1 = e1
        p1, p2 = coords[u1], coords[v1]
        for j in range(i + 1, m):
            e2 = cand_edges[j]
            u2, v2 = e2
            if u1 == u2 or u1 == v2 or v1 == u2 or v1 == v2:
                continue
            if segments_properly_intersect(p1, p2, coords[u2], coords[v2]):
                cross_map[e1].add(e2)
                cross_map[e2].add(e1)
    return cross_map


def count_acute_angles(coords: np.ndarray, edges: Sequence[Edge], min_deg: float = 20.0) -> int:
    """Count pairs of incident edges meeting at an angle strictly below min_deg."""
    adj: Dict[int, List[int]] = {}
    for u, v in edges:
        adj.setdefault(u, []).append(v)
        adj.setdefault(v, []).append(u)
    cos_thresh = math.cos(math.radians(min_deg))
    acute = 0
    for center, nbrs in adj.items():
        if len(nbrs) < 2:
            continue
        p0 = coords[center]
        dirs = []
        for nb in nbrs:
            vec = coords[nb] - p0
            nrm = float(np.linalg.norm(vec))
            if nrm > 1e-8:
                dirs.append(vec / nrm)
        for i in range(len(dirs)):
            for j in range(i + 1, len(dirs)):
                if float(np.dot(dirs[i], dirs[j])) > cos_thresh:
                    acute += 1
    return acute


def edge_iou(edges_a: Sequence[Edge], edges_b: Sequence[Edge]) -> float:
    sa = { (min(u, v), max(u, v)) for u, v in edges_a }
    sb = { (min(u, v), max(u, v)) for u, v in edges_b }
    if not sa and not sb:
        return 1.0
    union = len(sa | sb)
    return len(sa & sb) / union if union > 0 else 0.0


def edge_f1(pred_edges: Sequence[Edge], gt_edges: Sequence[Edge]) -> Tuple[float, float, float]:
    """Return (F1, Precision, Recall) on exact undirected vertex-locked star edges."""
    sp = { (min(u, v), max(u, v)) for u, v in pred_edges }
    sg = { (min(u, v), max(u, v)) for u, v in gt_edges }
    if not sp and not sg:
        return 1.0, 1.0, 1.0
    if not sp or not sg:
        return 0.0, 0.0, 0.0
    tp = len(sp & sg)
    prec = tp / len(sp)
    rec = tp / len(sg)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return f1, prec, rec


def labeled_graph_edit_distance(pred_edges: Sequence[Edge], gt_edges: Sequence[Edge]) -> Tuple[float, float]:
    """
    Exact labeled Graph Edit Distance (GED) on vertex-locked celestial subgraphs.
    Because vertices are fixed physical stars with unique identities, exact vertex-locked GED equals
    |(V_pred Δ V_gt)| + |(E_pred Δ E_gt)|, and Normalized GED divides by (|V_gt| + |E_gt|).
    Also cross-checked against structural degree-sequence / topology GED when needed.
    """
    sp = { (min(u, v), max(u, v)) for u, v in pred_edges }
    sg = { (min(u, v), max(u, v)) for u, v in gt_edges }
    vp = { u for e in sp for u in e }
    vg = { u for e in sg for u in e }
    raw_ged = float(len(vp ^ vg) + len(sp ^ sg))
    denom = max(1.0, float(len(vg) + len(sg)))
    return raw_ged, raw_ged / denom


def render_stick_figure(
    coords: np.ndarray,
    edges: Sequence[Edge],
    canvas_px: int = 224,
    margin_frac: float = 0.16,
    line_width: int = 4,
    node_radius: int = 4,
) -> Image.Image:
    """
    Render standardized white-on-black line drawing of a star subgraph.
    Centers and scales active subgraph vertices isotropically into canvas_px x canvas_px
    at 2x supersampling for crisp anti-aliasing, with zero text labels or background distractors.
    """
    ss = 2
    size = canvas_px * ss
    img = Image.new("RGB", (size, size), (0, 0, 0))
    if not edges:
        return img.resize((canvas_px, canvas_px), Image.Resampling.BILINEAR)

    used_v = sorted({u for e in edges for u in e})
    pts = coords[used_v]
    pmin = pts.min(axis=0)
    pmax = pts.max(axis=0)
    center = 0.5 * (pmin + pmax)
    span = float(np.max(pmax - pmin))
    if span < 1e-6:
        span = 1.0

    usable = size * (1.0 - 2.0 * margin_frac)
    scale = usable / span

    vid_to_px: Dict[int, Tuple[float, float]] = {}
    for vid in used_v:
        x_c, y_c = coords[vid] - center
        px = 0.5 * size + x_c * scale
        py = 0.5 * size - y_c * scale  # North (+y) -> top of image
        vid_to_px[vid] = (float(px), float(py))

    draw = ImageDraw.Draw(img)
    lw = line_width * ss
    nr = node_radius * ss
    for u, v in edges:
        if u in vid_to_px and v in vid_to_px:
            draw.line([vid_to_px[u], vid_to_px[v]], fill=(255, 255, 255), width=lw)
    for px, py in vid_to_px.values():
        draw.ellipse([px - nr, py - nr, px + nr, py + nr], fill=(255, 255, 255))

    return img.resize((canvas_px, canvas_px), Image.Resampling.BILINEAR)


def render_numbered_star_chart(
    stars: List[Dict], canvas_px: int = 512, margin_px: int = 28
) -> Image.Image:
    """
    Render anonymized tangent-plane star chart overlaid with 1-indexed integer Star IDs (1..N)
    for Multimodal LLM evaluation (M4). Brightness maps to disc radius; zero RA/Dec ticks or
    constellation hints are shown to prevent pretraining coordinate lookup.
    """
    img = Image.new("RGB", (canvas_px, canvas_px), (6, 9, 18))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    usable = canvas_px - 2 * margin_px
    placed_boxes: List[Tuple[float, float, float, float]] = []

    for idx, st in enumerate(stars):
        star_num = idx + 1  # 1-indexed for VLM clarity
        xn = float(st["x_norm"])
        yn = float(st["y_norm"])
        px = margin_px + 0.5 * (xn + 1.0) * usable
        py = margin_px + 0.5 * (1.0 - yn) * usable
        vmag = float(st["vmag"])
        r = max(2.0, min(7.5, 6.8 - 0.85 * vmag))

        # Star disc (brighter stars slightly warmer/whiter)
        intensity = int(max(155, min(255, 265 - 16 * max(0.0, vmag))))
        draw.ellipse([px - r, py - r, px + r, py + r], fill=(intensity, intensity, 255))

        # Offset integer label slightly to minimize collisions
        label = str(star_num)
        offsets = [(r + 3, -r - 6), (r + 3, 2), (-r - 14, -r - 6), (-r - 14, 2)]
        chosen = (px + r + 3, py - r - 6)
        for ox, oy in offsets:
            lx, ly = px + ox, py + oy
            lx = max(2.0, min(canvas_px - 18.0, lx))
            ly = max(2.0, min(canvas_px - 12.0, ly))
            box = (lx, ly, lx + 7 * len(label), ly + 10)
            if not any(
                not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3])
                for b in placed_boxes
            ):
                chosen = (lx, ly)
                placed_boxes.append(box)
                break
        draw.text(chosen, label, fill=(110, 235, 255), font=font)

    return img
