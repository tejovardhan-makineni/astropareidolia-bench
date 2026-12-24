#!/usr/bin/env python3
"""
M5 — Proposed Method: AstroWeaver Neuro-Symbolic Pipeline (src/models/m5_astroweaver.py).
Stage 1: E(2)-Equivariant Graph Neural Network (`AstroEGNN`) link predictor trained on
         leave-one-culture-family-out (LOCFO) and spatial-hemisphere-disjoint human asterisms
         to learn universal human perceptual grouping priors (angular distance, brightness
         salience, magnitude contrast, Gabriel disk emptiness, and Gestalt collinearity).
Stage 2: Diversity-penalized neuro-symbolic beam search (`Edge-IoU <= 0.35`) guided by coupled
         `GNN_Prior * SigLIP_Semantic_Score` to discover top-K (K=5) structurally distinct,
         strictly vertex-locked shapes per sky patch.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Set, Tuple

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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
from src.models.vlm_scorers import ContrastiveConceptScorer, get_best_device

_PATCH_TENSOR_CACHE: Dict[Tuple, Tuple[np.ndarray, np.ndarray, List[Edge], np.ndarray, Dict[Edge, Dict[str, float]]]] = {}


def extract_patch_egnn_tensors(
    patch: Dict, use_collinearity_gabriel: bool = True
) -> Tuple[np.ndarray, np.ndarray, List[Edge], np.ndarray, Dict[Edge, Dict[str, float]]]:
    """
    Build strictly E(2)-invariant node features H_0 (N, 6), 2D coordinates X_0 (N, 2),
    candidate edge list E_cand, and E(2)-invariant pairwise edge features A_ij (M, 9).
    Zero absolute coordinates, star IDs, or RA/Dec values enter H_0 or A_ij!
    """
    stars = patch["stars"]
    cache_sig = (
        patch.get("patch_id", ""),
        use_collinearity_gabriel,
        round(float(stars[0]["x_norm"]), 6) if stars else 0.0,
        round(float(stars[0]["y_norm"]), 6) if stars else 0.0,
        len(stars),
    )
    if cache_sig[0] and cache_sig in _PATCH_TENSOR_CACHE:
        return _PATCH_TENSOR_CACHE[cache_sig]

    n = len(stars)
    coords = np.array([[s["x_norm"], s["y_norm"]] for s in stars], dtype=np.float32)
    vmag = np.array([s["vmag"] for s in stars], dtype=np.float32)

    cand_edges, attrs = build_candidate_graph(coords.astype(float), vmag.astype(float), k_nn=10, max_dist_norm=0.82)

    v_min = float(np.min(vmag))
    flux = 10.0 ** (-0.4 * (vmag - v_min))
    flux_norm = flux / max(1e-6, float(np.sum(flux)))
    ranks = np.argsort(np.argsort(vmag)).astype(np.float32) / max(1.0, float(n - 1))

    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    dens_r1 = np.sum((dmat > 0) & (dmat <= 0.25), axis=1).astype(np.float32) / max(1.0, float(n))
    dens_r2 = np.sum((dmat > 0) & (dmat <= 0.50), axis=1).astype(np.float32) / max(1.0, float(n))

    knn_bright_adv = np.zeros(n, dtype=np.float32)
    for i in range(n):
        nbrs = np.argsort(dmat[i])[1 : min(n, 5)]
        if len(nbrs) > 0:
            knn_bright_adv[i] = float(np.mean(vmag[nbrs]) - vmag[i])

    node_feats = np.column_stack(
        [
            -0.4 * (vmag - v_min),
            ranks,
            flux_norm * 10.0,
            dens_r1,
            dens_r2,
            knn_bright_adv,
        ]
    ).astype(np.float32)

    edge_feats_list = []
    for e in cand_edges:
        a = attrs[e]
        is_gab = a["is_gabriel"] if use_collinearity_gabriel else 0.0
        gab_intr = math.log1p(a["gabriel_intruders"]) if use_collinearity_gabriel else 0.0
        cont_cos = a["continuation_cos"] if use_collinearity_gabriel else 0.0
        edge_feats_list.append(
            [
                a["dist"],
                a["dist"] ** 2,
                a["is_delaunay"],
                is_gab,
                gab_intr,
                0.5 * (vmag[e[0]] + vmag[e[1]] - 2.0 * v_min),
                a["diff_vmag"],
                a["max_vmag"] - v_min,
                cont_cos,
            ]
        )
    edge_feats = (
        np.asarray(edge_feats_list, dtype=np.float32)
        if edge_feats_list
        else np.zeros((0, 9), dtype=np.float32)
    )
    res = (node_feats, coords, cand_edges, edge_feats, attrs)
    if cache_sig[0]:
        _PATCH_TENSOR_CACHE[cache_sig] = res
    return res


class EGNNLayer(nn.Module):
    """Single E(2)-equivariant message-passing layer (Satorras et al., ICML 2021)."""

    def __init__(self, hidden_dim: int, edge_dim: int) -> None:
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim + 1 + edge_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.edge_gate = nn.Sequential(nn.Linear(hidden_dim, 1), nn.Sigmoid())
        self.coord_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1, bias=False),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        h: torch.Tensor,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if edge_index.numel() == 0:
            return h, x, torch.zeros((0, h.shape[-1]), device=h.device)
        src, dst = edge_index[0], edge_index[1]
        rel_x = x[src] - x[dst]
        sq_dist = torch.sum(rel_x ** 2, dim=-1, keepdim=True)

        m_ij = self.edge_mlp(torch.cat([h[src], h[dst], sq_dist, edge_attr], dim=-1))
        w_ij = self.edge_gate(m_ij)
        weighted_m = w_ij * m_ij

        # Equivariant virtual coordinate update: x_i <- x_i + mean_j (x_i - x_j) * tanh(phi_x(m_ij))
        coord_coef = 0.15 * torch.tanh(self.coord_mlp(m_ij))
        delta_x = rel_x * coord_coef
        agg_x = torch.zeros_like(x)
        deg = torch.zeros((x.shape[0], 1), device=x.device)
        agg_x.index_add_(0, src, delta_x)
        deg.index_add_(0, src, torch.ones((src.shape[0], 1), device=x.device))
        x_next = x + agg_x / deg.clamp(min=1.0)

        agg_m = torch.zeros_like(h)
        agg_m.index_add_(0, src, weighted_m)
        h_next = self.norm(h + self.node_mlp(torch.cat([h, agg_m], dim=-1)))
        return h_next, x_next, m_ij


class AstroEGNNLinkPredictor(nn.Module):
    """3-layer E(2)-equivariant link predictor outputting human perceptual star-pair probabilities."""

    def __init__(self, node_in_dim: int = 6, edge_in_dim: int = 9, hidden_dim: int = 48, num_layers: int = 3) -> None:
        super().__init__()
        self.node_enc = nn.Sequential(
            nn.Linear(node_in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.layers = nn.ModuleList([EGNNLayer(hidden_dim, edge_in_dim) for _ in range(num_layers)])
        self.link_head = nn.Sequential(
            nn.Linear(3 * hidden_dim + 1 + edge_in_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        node_feats: torch.Tensor,
        coords: torch.Tensor,
        undir_edges,
        undir_edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        """Return symmetric link logits for each undirected candidate edge in `undir_edges`."""
        if isinstance(undir_edges, torch.Tensor):
            m = int(undir_edges.shape[1])
            if m == 0:
                return torch.zeros((0,), device=node_feats.device)
            u_idx = undir_edges[0]
            v_idx = undir_edges[1]
        else:
            m = len(undir_edges)
            if m == 0:
                return torch.zeros((0,), device=node_feats.device)
            arr_e = np.asarray(undir_edges, dtype=np.int64)
            u_idx = torch.from_numpy(arr_e[:, 0]).to(node_feats.device)
            v_idx = torch.from_numpy(arr_e[:, 1]).to(node_feats.device)

        dir_src = torch.cat([u_idx, v_idx], dim=0)
        dir_dst = torch.cat([v_idx, u_idx], dim=0)
        dir_edge_index = torch.stack([dir_src, dir_dst], dim=0)
        dir_edge_attr = torch.cat([undir_edge_attr, undir_edge_attr], dim=0)

        h = self.node_enc(node_feats)
        x = coords
        m_dir = None
        for layer in self.layers:
            h, x, m_dir = layer(h, x, dir_edge_index, dir_edge_attr)

        # Symmetrize undirected edge representations (permutation invariant in u <-> v!)
        h_sum = h[u_idx] + h[v_idx]
        h_abs = torch.abs(h[u_idx] - h[v_idx])
        m_sym = 0.5 * (m_dir[:m] + m_dir[m:])
        sq_d_final = torch.sum((x[u_idx] - x[v_idx]) ** 2, dim=-1, keepdim=True)
        link_in = torch.cat([h_sum, h_abs, m_sym, sq_d_final, undir_edge_attr], dim=-1)
        return self.link_head(link_in).squeeze(-1)


def _patch_gt_hip_edges(patch: Dict, gt: Dict) -> Set[Tuple[int, int]]:
    loc_to_hip = {s["local_id"]: int(s["hip_id"]) for s in patch["stars"]}
    out: Set[Tuple[int, int]] = set()
    for u, v in gt["local_edges"]:
        hu = loc_to_hip.get(int(u), -1)
        hv = loc_to_hip.get(int(v), -1)
        if hu > 0 and hv > 0 and hu != hv:
            out.add((min(hu, hv), max(hu, hv)))
    return out


def prepare_patch_training_record(
    patch: Dict,
    heldout_family: Optional[str] = None,
    heldout_culture: Optional[str] = None,
    use_collinearity_gabriel: bool = True,
    heldout_cognate_hip_sets: Optional[List[Set[Tuple[int, int]]]] = None,
) -> Optional[Dict]:
    """Build soft human perceptual link targets across allowed, non-cognate training cultures on a patch."""
    allowed_gts = []
    for gt in patch["ground_truths"]:
        if heldout_family is not None and gt["culture_family"] == heldout_family:
            continue
        if heldout_culture is not None and gt["culture_id"] == heldout_culture:
            continue
        if heldout_cognate_hip_sets:
            gt_hips = _patch_gt_hip_edges(patch, gt)
            if gt_hips:
                is_cognate = any(
                    (len(gt_hips & hs) / max(1, len(gt_hips | hs))) >= 0.50
                    for hs in heldout_cognate_hip_sets
                )
                if is_cognate:
                    continue
        allowed_gts.append(gt)
    if not allowed_gts:
        return None

    node_f, coords, cand_edges, edge_f, attrs = extract_patch_egnn_tensors(
        patch, use_collinearity_gabriel=use_collinearity_gabriel
    )
    if not cand_edges:
        return None

    # Count how many distinct cultural families draw each star edge
    edge_family_votes: Dict[Edge, Set[str]] = {}
    for gt in allowed_gts:
        fam = gt["culture_family"]
        for u, v in gt["local_edges"]:
            e = (int(u), int(v)) if u < v else (int(v), int(u))
            edge_family_votes.setdefault(e, set()).add(fam)

    y = np.zeros(len(cand_edges), dtype=np.float32)
    sample_w = np.ones(len(cand_edges), dtype=np.float32)
    for idx, e in enumerate(cand_edges):
        votes = len(edge_family_votes.get(e, ()))
        if votes > 0:
            y[idx] = 1.0
            # Multi-cultural consensus edges receive stronger perceptual confidence weight
            sample_w[idx] = 1.0 + 0.55 * math.log1p(votes)
    if float(np.sum(y)) < 1.0:
        return None

    return {
        "patch_id": patch["patch_id"],
        "center_dec_deg": patch["center_dec_deg"],
        "node_feats": torch.from_numpy(node_f),
        "coords": torch.from_numpy(coords),
        "cand_edges": cand_edges,
        "edge_feats": torch.from_numpy(edge_f),
        "targets": torch.from_numpy(y),
        "weights": torch.from_numpy(sample_w),
    }


def train_egnn_for_split(
    patches: List[Dict],
    heldout_family: Optional[str] = None,
    spatial_hemisphere_filter: Optional[str] = None,
    excluded_sky_clusters: Optional[Set[int]] = None,
    use_collinearity_gabriel: bool = True,
    epochs: int = 18,
    lr: float = 6e-3,
    seed: int = 42,
) -> AstroEGNNLinkPredictor:
    """
    Train AstroEGNN strictly excluding `heldout_family` (plus any cognate graphs with physical
    Hipparcos Edge-IoU >= 0.50 against `heldout_family`), optionally excluding target sky clusters
    or enforcing a +/-18.5 deg equatorial declination buffer (`north_buffered`, `south_buffered`,
    `polar_buffered`) so zero physical stars are shared between Spatial+LOCFO train and test sets.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    heldout_cognate_hip_sets: List[Set[Tuple[int, int]]] = []
    if heldout_family is not None:
        seen_sigs = set()
        for p in patches:
            for gt in p["ground_truths"]:
                if gt["culture_family"] == heldout_family:
                    hs = _patch_gt_hip_edges(p, gt)
                    sig = tuple(sorted(hs))
                    if hs and sig not in seen_sigs:
                        seen_sigs.add(sig)
                        heldout_cognate_hip_sets.append(hs)

    records = []
    for p in patches:
        if excluded_sky_clusters and p.get("sky_cluster_id", -1) in excluded_sky_clusters:
            continue
        if spatial_hemisphere_filter == "north_only" and p["center_dec_deg"] < 18.5:
            continue
        if spatial_hemisphere_filter == "south_only" and p["center_dec_deg"] > -18.5:
            continue
        if spatial_hemisphere_filter == "polar_only" and abs(p["center_dec_deg"]) < 36.5:
            continue
        rec = prepare_patch_training_record(
            p,
            heldout_family=heldout_family,
            use_collinearity_gabriel=use_collinearity_gabriel,
            heldout_cognate_hip_sets=heldout_cognate_hip_sets,
        )
        if rec is not None:
            records.append(rec)

    model = AstroEGNNLinkPredictor(node_in_dim=6, edge_in_dim=9, hidden_dim=48, num_layers=3)
    if not records:
        return model.eval()

    nf_l, co_l, ef_l, y_l, w_l, e_l = [], [], [], [], [], []
    offset = 0
    for r in records:
        nf_l.append(r["node_feats"])
        co_l.append(r["coords"])
        ef_l.append(r["edge_feats"])
        y_l.append(r["targets"])
        w_l.append(r["weights"])
        arr_e = np.asarray(r["cand_edges"], dtype=np.int64) + offset
        e_l.append(arr_e)
        offset += int(r["node_feats"].shape[0])

    nf_b = torch.cat(nf_l, dim=0)
    co_b = torch.cat(co_l, dim=0)
    e_b = torch.from_numpy(np.vstack(e_l).T)
    ef_b = torch.cat(ef_l, dim=0)
    y_b = torch.cat(y_l, dim=0)
    w_b = torch.cat(w_l, dim=0)

    pos_total = float(y_b.sum())
    neg_total = float((1.0 - y_b).sum())
    pos_weight = torch.tensor([min(12.0, max(1.5, neg_total / max(1.0, pos_total)))], dtype=torch.float32)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    model.train()

    for _ in range(epochs):
        opt.zero_grad()
        logits = model(nf_b, co_b, e_b, ef_b)
        bce = F.binary_cross_entropy_with_logits(
            logits, y_b, pos_weight=pos_weight, reduction="none"
        )
        loss = torch.mean(bce * w_b)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

    return model.eval()


_EGNN_PROB_CACHE: Dict[Tuple, Tuple[List[Edge], np.ndarray, Dict[Edge, Dict[str, float]]]] = {}


@torch.inference_mode()
def predict_egnn_link_probs(
    model: AstroEGNNLinkPredictor,
    patch: Dict,
    use_collinearity_gabriel: bool = True,
) -> Tuple[List[Edge], np.ndarray, Dict[Edge, Dict[str, float]]]:
    pid = patch.get("patch_id", "")
    stars = patch.get("stars", [])
    coord_sig = (
        round(float(stars[0]["x_norm"]), 6),
        round(float(stars[0]["y_norm"]), 6),
        round(float(stars[-1]["x_norm"]), 6),
        round(float(stars[-1]["y_norm"]), 6),
    ) if stars else ()
    ck = (id(model), pid, use_collinearity_gabriel, coord_sig)
    if pid and ck in _EGNN_PROB_CACHE:
        return _EGNN_PROB_CACHE[ck]
    node_f, coords, cand_edges, edge_f, attrs = extract_patch_egnn_tensors(
        patch, use_collinearity_gabriel=use_collinearity_gabriel
    )
    if not cand_edges:
        return [], np.zeros((0,), dtype=np.float32), {}
    logits = model(
        torch.from_numpy(node_f),
        torch.from_numpy(coords),
        cand_edges,
        torch.from_numpy(edge_f),
    )
    probs = torch.sigmoid(logits).cpu().numpy()
    out = (cand_edges, probs, attrs)
    if pid:
        _EGNN_PROB_CACHE[ck] = out
    return out


def predict_astroweaver(
    patch: Dict,
    egnn_model: Optional[AstroEGNNLinkPredictor],
    vlm_scorer: Optional[ContrastiveConceptScorer],
    top_k: int = 5,
    alpha_gnn: float = 0.52,
    max_iou: float = 0.35,
    use_gnn: bool = True,
    use_vlm: bool = True,
    use_collinearity_gabriel: bool = True,
    use_planarity_acute_pen: bool = True,
    use_diversity_iou: bool = True,
    beam_width: int = 20,
    enable_phase2b_refinement: bool = True,
) -> List[Dict]:
    """
    Stage 2 of AstroWeaver: Diversity-penalized Neuro-Symbolic Beam Search guided by coupled
    E(2)-EGNN human perceptual link prior and SigLIP-SO400M contrastive semantic alignment.
    Supports full causal module ablations via boolean flags.
    """
    stars = patch["stars"]
    n = len(stars)
    coords = np.array([[s["x_norm"], s["y_norm"]] for s in stars], dtype=float)
    vmag = np.array([s["vmag"] for s in stars], dtype=float)

    if use_gnn and egnn_model is not None:
        cand_edges, gnn_probs, attrs = predict_egnn_link_probs(
            egnn_model, patch, use_collinearity_gabriel=use_collinearity_gabriel
        )
    else:
        cand_edges, attrs = build_candidate_graph(coords, vmag, k_nn=10, max_dist_norm=0.82)
        # Uniform uninformative link prior when ablating E(2)-EGNN
        gnn_probs = np.full(len(cand_edges), 0.50, dtype=np.float32)

    if len(cand_edges) < 3:
        return []

    edge_prob_map: Dict[Edge, float] = {
        e: float(np.clip(p, 1e-4, 0.999)) for e, p in zip(cand_edges, gnn_probs)
    }
    adj_edges: Dict[int, List[Edge]] = {}
    for e in cand_edges:
        adj_edges.setdefault(e[0], []).append(e)
        adj_edges.setdefault(e[1], []).append(e)
    for u in adj_edges:
        adj_edges[u].sort(key=lambda e: edge_prob_map[e], reverse=True)

    cross_map = build_crossing_lookup(coords, cand_edges)

    def fast_crossings(edges_seq: Sequence[Edge]) -> int:
        c = 0
        m_e = len(edges_seq)
        for i_e in range(m_e):
            cm = cross_map[edges_seq[i_e]]
            if cm:
                for j_e in range(i_e + 1, m_e):
                    if edges_seq[j_e] in cm:
                        c += 1
        return c

    def struct_prior_score(edges_seq: Sequence[Edge]) -> float:
        mean_log_p = float(np.mean([math.log(edge_prob_map[e]) for e in edges_seq]))
        if not use_planarity_acute_pen:
            return mean_log_p
        n_cross = fast_crossings(edges_seq)
        n_acute = count_acute_angles(coords, edges_seq, min_deg=20.0)
        return mean_log_p - 0.85 * n_cross - 0.18 * n_acute

    # Phase 2A: Multi-seed connected beam growth across target sizes 3..10 edges
    sorted_seeds = sorted(cand_edges, key=lambda e: edge_prob_map[e], reverse=True)[:18]
    beam: List[Tuple[float, Tuple[Edge, ...]]] = []
    seen_states: Set[Tuple[Edge, ...]] = set()
    candidate_pool: List[Tuple[float, List[Edge]]] = []

    for se in sorted_seeds:
        st = (se,)
        seen_states.add(st)
        beam.append((math.log(edge_prob_map[se]), st))

    # Also inject connected high-probability components at thresholds (4 <= |E| <= 12)
    for p_thr in (0.78, 0.70, 0.62, 0.54):
        Gt = nx.Graph([e for e in cand_edges if edge_prob_map[e] >= p_thr])
        for comp in nx.connected_components(Gt):
            if 5 <= len(comp) <= 13:
                ce = sorted((min(u, v), max(u, v)) for u, v in Gt.subgraph(comp).edges())
                if 4 <= len(ce) <= 12:
                    key = tuple(ce)
                    if key not in seen_states:
                        seen_states.add(key)
                        candidate_pool.append((struct_prior_score(ce), ce))

    for step in range(1, 12):
        next_beam: List[Tuple[float, Tuple[Edge, ...]]] = []
        for _, edge_tup in beam:
            if len(edge_tup) >= 12:
                continue
            cur_set = set(edge_tup)
            cur_nodes = {u for e in edge_tup for u in e}
            # Inspect top-6 highest-prior incident extensions
            ext_candidates: List[Edge] = []
            seen_ext: Set[Edge] = set()
            for u in cur_nodes:
                for ne in adj_edges.get(u, [])[:5]:
                    if ne not in cur_set and ne not in seen_ext:
                        seen_ext.add(ne)
                        ext_candidates.append(ne)
            ext_candidates.sort(key=lambda e: edge_prob_map[e], reverse=True)

            for ne in ext_candidates[:5]:
                new_tup = tuple(sorted(cur_set | {ne}))
                if new_tup in seen_states or len(new_tup) > 12:
                    continue
                seen_states.add(new_tup)
                if use_planarity_acute_pen and (cross_map[ne] & cur_set):
                    continue
                sc = struct_prior_score(new_tup)
                next_beam.append((sc, new_tup))
                if 4 <= len(new_tup) <= 12:
                    candidate_pool.append((sc, list(new_tup)))

        if not next_beam:
            break
        # Diversity-aware beam pruning so the beam doesn't collapse onto 26 variants of 1 brightest star cluster!
        next_beam.sort(key=lambda x: x[0], reverse=True)
        pruned_beam: List[Tuple[float, Tuple[Edge, ...]]] = []
        for sc, tup in next_beam:
            overlap_count = sum(1 for _, kept in pruned_beam if edge_iou(tup, kept) > 0.60)
            if overlap_count < 3:
                pruned_beam.append((sc, tup))
                if len(pruned_beam) >= beam_width:
                    break
        beam = pruned_beam

    if not candidate_pool:
        return []

    # Select diverse top-28 structural candidates for SigLIP semantic scoring + optional 1-step VLM refinement
    candidate_pool.sort(key=lambda x: x[0], reverse=True)
    stage1_diverse: List[List[Edge]] = []
    for _, sg in candidate_pool:
        if sum(1 for prev in stage1_diverse if edge_iou(sg, prev) > 0.70) < 2:
            stage1_diverse.append(sg)
            if len(stage1_diverse) >= 28:
                break

    eff_alpha = alpha_gnn if (use_gnn and use_vlm) else (1.0 if use_gnn else 0.0)

    def score_pool_joint(
        subgraphs: List[List[Edge]],
    ) -> List[Tuple[float, str, List[Edge], float, float, Optional[np.ndarray], Optional[np.ndarray]]]:
        if not subgraphs:
            return []
        gnn_geom_means = np.array(
            [float(np.exp(np.mean([math.log(edge_prob_map[e]) for e in sg]))) for sg in subgraphs],
            dtype=float,
        )
        geom_pens = np.array(
            [
                (
                    0.55 * fast_crossings(sg)
                    + 0.12 * count_acute_angles(coords, sg, min_deg=20.0)
                )
                if use_planarity_acute_pen
                else 0.0
                for sg in subgraphs
            ],
            dtype=float,
        )

        if use_vlm and vlm_scorer is not None:
            raw_mat, cal_mat = vlm_scorer.score_patch_subgraphs_matrix_cached(
                patch["patch_id"], coords, subgraphs, render_stick_figure, batch_size=64
            )
            best_c = np.argmax(cal_mat, axis=1)
            labels = [vlm_scorer.concepts[int(ci)] for ci in best_c]
            raw_cos = np.array([float(raw_mat[i, int(ci)]) for i, ci in enumerate(best_c)], dtype=float)
            cal_best = np.array([float(cal_mat[i, int(ci)]) for i, ci in enumerate(best_c)], dtype=float)
            vlm_pos = np.clip(0.5 * (cal_best + 1.0), 1e-4, 1.0) ** 2.2
        else:
            raw_mat, cal_mat = None, None
            raw_cos = np.zeros(len(subgraphs), dtype=float)
            vlm_pos = np.ones(len(subgraphs), dtype=float)
            labels = ["star figure"] * len(subgraphs)

        joint = (gnn_geom_means ** eff_alpha) * (vlm_pos ** (1.0 - eff_alpha)) * np.exp(-geom_pens)
        out = []
        for idx, sg in enumerate(subgraphs):
            out.append(
                (
                    float(joint[idx]),
                    labels[idx],
                    sg,
                    float(gnn_geom_means[idx]),
                    float(raw_cos[idx]),
                    raw_mat[idx] if raw_mat is not None else None,
                    cal_mat[idx] if cal_mat is not None else None,
                )
            )
        return out

    scored_stage1 = score_pool_joint(stage1_diverse)
    scored_stage1.sort(key=lambda x: x[0], reverse=True)

    # Phase 2B: 1-step VLM-guided neuro-symbolic refinement around top-6 diverse semantic hypotheses
    if enable_phase2b_refinement and use_vlm and vlm_scorer is not None:
        refinement_subs: List[List[Edge]] = []
        seen_ref = {tuple(sg) for sg in stage1_diverse}
        seeds_for_ref = []
        for item in scored_stage1:
            if all(edge_iou(item[2], s) <= 0.50 for s in seeds_for_ref):
                seeds_for_ref.append(item[2])
                if len(seeds_for_ref) >= 6:
                    break
        for sg in seeds_for_ref:
            cur_set = set(sg)
            cur_nodes = {u for e in sg for u in e}
            # Try top-3 planar 1-edge additions & 1-leaf prunings
            added_cnt = 0
            for u in cur_nodes:
                for ne in adj_edges.get(u, [])[:3]:
                    if ne not in cur_set:
                        cand_t = tuple(sorted(cur_set | {ne}))
                        if cand_t not in seen_ref and 4 <= len(cand_t) <= 12:
                            if not use_planarity_acute_pen or not (cross_map[ne] & cur_set):
                                seen_ref.add(cand_t)
                                refinement_subs.append(list(cand_t))
                                added_cnt += 1
                                if added_cnt >= 3:
                                    break
                if added_cnt >= 3:
                    break
            if len(cur_set) >= 5:
                G_sub = nx.Graph(sg)
                for lf, deg in G_sub.degree():
                    if deg == 1:
                        nb = next(iter(G_sub.neighbors(lf)))
                        rem = (lf, nb) if lf < nb else (nb, lf)
                        cand_t = tuple(sorted(cur_set - {rem}))
                        if cand_t not in seen_ref and 4 <= len(cand_t) <= 12:
                            seen_ref.add(cand_t)
                            refinement_subs.append(list(cand_t))
                            break
        if refinement_subs:
            scored_stage1.extend(score_pool_joint(refinement_subs))
            scored_stage1.sort(key=lambda x: x[0], reverse=True)

    iou_cap = max_iou if use_diversity_iou else 0.98
    selected: List[Dict] = []
    used_cats: Set[str] = set()
    for joint_sc, label, edges, gnn_p, vlm_c, raw_vec, cal_vec in scored_stage1:
        clean_e = canonical_edges(edges, n)
        if not (4 <= len(clean_e) <= 12):
            continue
        if all(edge_iou(clean_e, prev["edges"]) <= iou_cap for prev in selected):
            chosen_label = label
            chosen_cos = vlm_c
            if use_diversity_iou and use_vlm and vlm_scorer is not None and cal_vec is not None and raw_vec is not None:
                order_c = np.argsort(cal_vec)[::-1]
                for ci in order_c:
                    cname = vlm_scorer.concepts[int(ci)]
                    if cname not in used_cats:
                        chosen_label = cname
                        chosen_cos = float(raw_vec[int(ci)])
                        break
                used_cats.add(chosen_label)
            selected.append(
                {
                    "label": chosen_label,
                    "edges": [[int(u), int(v)] for u, v in clean_e],
                    "score": round(joint_sc, 5),
                    "gnn_prior": round(gnn_p, 5),
                    "vlm_cosine": round(chosen_cos, 5),
                }
            )
            if len(selected) >= top_k:
                break

    return selected
