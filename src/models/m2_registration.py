#!/usr/bin/env python3
"""
M2 — Classical Geometric Point-Set Registration (src/models/m2_registration.py).
Aligns simplified Google Quick, Draw! stick-graph templates (150 categories, 450 prototypes)
onto patch stars via RANSAC anchor similarity + Coherent Point Drift (CPD) / Magnitude-Weighted
Hungarian registration + Orthogonal Procrustes refinement, strictly enforcing Vertex-Lock.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.models.common import (
    Edge,
    canonical_edges,
    count_acute_angles,
    count_edge_crossings,
    edge_iou,
)


def fit_similarity_2d(
    src: np.ndarray, dst: np.ndarray, allow_reflection: bool = False
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Exact 2D Procrustes similarity alignment:
      - When allow_reflection=False (default): enforces proper rotation R in SO(2) (det(R) = +1),
        penalizing chirality / mirror inversions on the celestial sphere.
      - When allow_reflection=True: permits O(2) orthogonal reflection.
    Minimizes sum_i || s * (src_i @ R) + t - dst_i ||^2.
    """
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    cs = src - mu_s
    cd = dst - mu_d
    var_s = float(np.sum(cs ** 2))
    if var_s < 1e-10:
        return 1.0, np.eye(2), mu_d - mu_s
    cov = cs.T @ cd
    U, S, Vt = np.linalg.svd(cov)
    R = U @ Vt
    if not allow_reflection and np.linalg.det(R) < 0.0:
        Vt_adj = Vt.copy()
        Vt_adj[-1, :] *= -1.0
        S_adj = S.copy()
        S_adj[-1] *= -1.0
        R = U @ Vt_adj
        scale = float(np.sum(S_adj) / var_s)
    else:
        scale = float(np.sum(S) / var_s)
    scale = max(0.05, min(2.5, scale))
    t = mu_d - scale * (mu_s @ R)
    return scale, R, t


def cpd_procrustes_register_template(
    tmpl_verts: np.ndarray,
    tmpl_edges: List[Tuple[int, int]],
    star_coords: np.ndarray,
    star_vmag: np.ndarray,
    anchor_pairs_stars: np.ndarray,
    sigma2_init: float = 0.045,
) -> Tuple[float, List[Edge]]:
    """
    RANSAC 2-point similarity hypotheses over bright anchor stars followed by
    Coherent Point Drift (CPD) Gaussian responsibility updates + injective Hungarian projection
    and Orthogonal Procrustes refinement.
    """
    m = len(tmpl_verts)
    n = len(star_coords)
    if m > n:
        return -1e9, []

    # Identify most distant keypoint chord in template as stable registration baseline
    d_tmpl = np.linalg.norm(tmpl_verts[:, None, :] - tmpl_verts[None, :, :], axis=-1)
    a0, a1 = np.unravel_index(int(np.argmax(d_tmpl)), d_tmpl.shape)
    t_vec = tmpl_verts[a1] - tmpl_verts[a0]
    t_len = float(np.linalg.norm(t_vec))
    if t_len < 1e-6:
        return -1e9, []

    v_ref = float(np.min(star_vmag))
    # Brightness salience bonus/penalty per star
    star_mag_pen = 0.035 * (star_vmag - v_ref)

    best_score = -1e9
    best_edges: List[Edge] = []

    # Evaluate across both chirality orientations (original and X-mirrored template)
    for mirror in (1.0, -1.0):
        tv = tmpl_verts.copy()
        tv[:, 0] *= mirror
        tv_vec = tv[a1] - tv[a0]
        ang_t = np.arctan2(tv_vec[1], tv_vec[0])

        for s0, s1 in anchor_pairs_stars:
            sv_vec = star_coords[s1] - star_coords[s0]
            s_len = float(np.linalg.norm(sv_vec))
            if s_len < 0.16 or s_len > 1.45:
                continue
            scale = s_len / t_len
            theta = np.arctan2(sv_vec[1], sv_vec[0]) - ang_t
            c, s = np.cos(theta), np.sin(theta)
            R = np.array([[c, s], [-s, c]], dtype=float)
            trans = star_coords[s0] - scale * (tv[a0] @ R)

            # 2-step CPD EM-like soft alignment + Procrustes update
            cur_s, cur_R, cur_t = scale, R, trans
            sigma2 = sigma2_init
            for _ in range(2):
                transformed = cur_s * (tv @ cur_R) + cur_t  # (M, 2)
                sq_dist = np.sum(
                    (transformed[:, None, :] - star_coords[None, :, :]) ** 2, axis=-1
                )  # (M, N)
                # CPD Gaussian responsibilities weighted by stellar flux prior
                log_p = -sq_dist / (2.0 * sigma2) - 0.25 * (star_vmag[None, :] - v_ref)
                log_p -= np.max(log_p, axis=1, keepdims=True)
                P = np.exp(log_p)
                P /= np.sum(P, axis=1, keepdims=True) + 1e-9
                virtual_dst = P @ star_coords  # (M, 2)
                cur_s, cur_R, cur_t = fit_similarity_2d(tv, virtual_dst)
                sigma2 = max(0.012, 0.5 * sigma2)

            # Final injective Vertex-Lock assignment via Hungarian algorithm
            transformed = cur_s * (tv @ cur_R) + cur_t
            sq_dist = np.sum((transformed[:, None, :] - star_coords[None, :, :]) ** 2, axis=-1)
            cost_mat = sq_dist + star_mag_pen[None, :]
            row_ind, col_ind = linear_sum_assignment(cost_mat)
            if len(col_ind) != m:
                continue

            # Refit exact Procrustes on the matched stars
            matched_stars = star_coords[col_ind]
            cur_s, cur_R, cur_t = fit_similarity_2d(tv, matched_stars)
            aligned = cur_s * (tv @ cur_R) + cur_t
            rms_err = float(np.sqrt(np.mean(np.sum((aligned - matched_stars) ** 2, axis=1))))
            # Normalize RMS deformation relative to shape scale
            shape_span = max(0.18, float(np.max(np.ptp(matched_stars, axis=0))))
            rel_rms = rms_err / shape_span

            mapped_edges = canonical_edges(
                [(int(col_ind[u]), int(col_ind[v])) for u, v in tmpl_edges], n
            )
            if len(mapped_edges) < 4:
                continue

            n_cross = count_edge_crossings(star_coords, mapped_edges)
            n_acute = count_acute_angles(star_coords, mapped_edges, min_deg=20.0)
            mean_mag = float(np.mean(star_vmag[col_ind]))

            score = (
                -2.4 * rel_rms
                - 0.22 * (mean_mag - v_ref)
                - 0.65 * n_cross
                - 0.25 * n_acute
            )
            if score > best_score:
                best_score = score
                best_edges = mapped_edges

    return best_score, best_edges


def predict_m2_registration(
    patch: Dict,
    templates: Sequence[Dict],
    top_k: int = 5,
    max_iou: float = 0.35,
    max_bright_Pool: int = 24,
    num_ransac_chords: int = 12,
    seed: int = 42,
) -> List[Dict]:
    """
    Register the 150-category Quick, Draw! template bank onto the sky patch's catalog stars
    and return top-K non-overlapping (Edge-IoU <= 0.35) vertex-locked hypotheses.
    """
    rng = np.random.default_rng(seed + hash(patch["patch_id"]) % 10007)
    stars = patch["stars"]
    n = len(stars)
    coords = np.array([[s["x_norm"], s["y_norm"]] for s in stars], dtype=float)
    vmag = np.array([s["vmag"] for s in stars], dtype=float)

    # Build RANSAC anchor chords from the brightest stars in the patch with healthy angular separation
    bright_idx = np.argsort(vmag)[: min(n, max_bright_Pool)]
    chord_pool = []
    for i_pos in range(len(bright_idx)):
        for j_pos in range(i_pos + 1, len(bright_idx)):
            u, v = int(bright_idx[i_pos]), int(bright_idx[j_pos])
            dist = float(np.linalg.norm(coords[u] - coords[v]))
            if 0.22 <= dist <= 1.25:
                salience = -(vmag[u] + vmag[v]) - 0.5 * abs(dist - 0.65)
                chord_pool.append((salience, u, v))
    chord_pool.sort(key=lambda x: x[0], reverse=True)
    if not chord_pool:
        return []

    top_chords = chord_pool[: min(len(chord_pool), num_ransac_chords * 2)]
    if len(top_chords) > num_ransac_chords:
        pick = rng.choice(len(top_chords), size=num_ransac_chords, replace=False)
        anchors = np.array([[top_chords[i][1], top_chords[i][2]] for i in pick], dtype=int)
    else:
        anchors = np.array([[c[1], c[2]] for c in top_chords], dtype=int)

    # Evaluate 1 primary prototype per category first (150 categories), then refine top 20 categories across all 3 prototypes
    primary_tmpls = [t for t in templates if t["prototype_id"].endswith("_p0")]
    by_cat: Dict[str, List[Dict]] = {}
    for t in templates:
        by_cat.setdefault(t["category"], []).append(t)

    cat_best: List[Tuple[float, str, List[Edge]]] = []
    for t in primary_tmpls:
        if t["num_vertices"] > n:
            continue
        tv = np.asarray(t["vertices"], dtype=float)
        te = [(int(e[0]), int(e[1])) for e in t["edges"]]
        sc, edges = cpd_procrustes_register_template(tv, te, coords, vmag, anchors)
        if edges:
            cat_best.append((sc, t["category"], edges))

    cat_best.sort(key=lambda x: x[0], reverse=True)
    refined: List[Tuple[float, str, List[Edge]]] = list(cat_best[:30])
    for _, cat_name, _ in cat_best[:18]:
        for extra_t in by_cat.get(cat_name, [])[1:]:
            if extra_t["num_vertices"] > n:
                continue
            tv = np.asarray(extra_t["vertices"], dtype=float)
            te = [(int(e[0]), int(e[1])) for e in extra_t["edges"]]
            sc, edges = cpd_procrustes_register_template(tv, te, coords, vmag, anchors)
            if edges:
                refined.append((sc, cat_name, edges))

    refined.sort(key=lambda x: x[0], reverse=True)
    selected: List[Dict] = []
    used_cats = set()
    for sc, cat_name, edges in refined:
        if cat_name in used_cats:
            continue
        if all(edge_iou(edges, prev["edges"]) <= max_iou for prev in selected):
            selected.append(
                {
                    "label": cat_name,
                    "edges": [[int(u), int(v)] for u, v in edges],
                    "score": round(float(sc), 5),
                }
            )
            used_cats.add(cat_name)
            if len(selected) >= top_k:
                break

    return selected
