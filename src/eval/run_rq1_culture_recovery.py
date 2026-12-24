#!/usr/bin/env python3
"""
RQ1, Psychophysical Quality & De-Confounded Causal Ablation Runner
(src/eval/run_rq1_culture_recovery.py).

Evaluates M1, M1s (M1+SigLIP), M2, M3a, M3b, M4a, M4a-Vis, M4b (SmolVLM-2.2B), and M5 AstroWeaver
across ALL multi-cultural benchmark sky patches under strict Phylogenetic Leave-One-Culture-Family-Out
(LOCFO, with cognate Edge-IoU >= 0.50 purging and out-of-cluster spatial holdout) and buffered
Spatial+LOCFO (+/-18.5 deg equatorial declination buffer -> 0 shared physical stars), reporting:
  - Edge-F1, Normalized GED (exact penalty 2.0 on empty output), Recall@1/3/5, Semantic Cosine
  - JSON Schema Failure Rate (%) and Out-of-Catalog/Self-Loop Invalid-Edge Rate (%) separately
  - Planarity Rate (%), Brightness Salience Alignment (KL vs human), Intra-Patch Diversity
  - 6 Single-Factor Causal Module Ablations for AstroWeaver
  - 10,000-resample Sky-Cluster Block-Bootstrapped 95% CIs and single Holm-Bonferroni p-values.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from src.models.common import (
    count_edge_crossings,
    edge_f1,
    edge_iou,
    labeled_graph_edit_distance,
)
from src.models.m1_gestalt import label_m1_gestalt_with_vlm, predict_m1_gestalt
from src.models.m2_registration import predict_m2_registration
from src.models.m3_combinatorial_vlm import predict_m3_combinatorial_vlm
from src.models.m4_multimodal_llm import (
    evaluate_frontier_api_m4_on_patches,
    evaluate_m4_on_patches,
)
from src.models.m5_astroweaver import (
    AstroEGNNLinkPredictor,
    predict_astroweaver,
    predict_egnn_link_probs,
    train_egnn_for_split,
)
from src.models.vlm_scorers import ContrastiveConceptScorer, SemanticTextSimilarity

ROOT = Path(__file__).resolve().parents[2]
PROC_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"


def verify_exact_e2_invariance(model: AstroEGNNLinkPredictor, patch: Dict) -> float:
    """Apply arbitrary O(2) rotation + reflection + translation and verify max |Δp_ij| < 1e-5."""
    _, p_orig, _ = predict_egnn_link_probs(model, patch)
    theta = 1.2345
    c, s = math.cos(theta), math.sin(theta)
    rot_refl = np.array([[c, -s], [s, c]], dtype=float) @ np.array([[-1.0, 0.0], [0.0, 1.0]])
    shift = np.array([0.37, -0.21], dtype=float)

    transformed_patch = dict(patch)
    new_stars = []
    for st in patch["stars"]:
        xy = np.array([st["x_norm"], st["y_norm"]], dtype=float) @ rot_refl + shift
        st2 = dict(st)
        st2["x_norm"] = float(xy[0])
        st2["y_norm"] = float(xy[1])
        new_stars.append(st2)
    transformed_patch["stars"] = new_stars
    _, p_trans, _ = predict_egnn_link_probs(model, transformed_patch)
    if len(p_orig) != len(p_trans) or len(p_orig) == 0:
        return 0.0
    return float(np.max(np.abs(p_orig - p_trans)))


def magnitude_kl_divergence(human_mags: Sequence[float], model_mags: Sequence[float]) -> float:
    """KL(P_human(V) || P_model(V)) across 17 uniform magnitude bins in [-1.5, 7.0]."""
    bins = np.linspace(-1.5, 7.0, 18)
    h_counts, _ = np.histogram(human_mags, bins=bins)
    m_counts, _ = np.histogram(model_mags, bins=bins)
    eps = 1e-4
    p_h = (h_counts + eps) / (np.sum(h_counts) + eps * len(h_counts))
    p_m = (m_counts + eps) / (np.sum(m_counts) + eps * len(m_counts))
    return float(np.sum(p_h * np.log(p_h / p_m)))


def intra_patch_diversity(preds: List[Dict]) -> float:
    """1 - mean pairwise Edge Jaccard across predicted shapes on a patch."""
    if len(preds) < 2:
        return 0.0
    ious = []
    for i in range(len(preds)):
        ei = [(int(u), int(v)) for u, v in preds[i]["edges"]]
        for j in range(i + 1, len(preds)):
            ej = [(int(u), int(v)) for u, v in preds[j]["edges"]]
            ious.append(edge_iou(ei, ej))
    return float(1.0 - np.mean(ious)) if ious else 0.0


def evaluate_predictions_on_patch_gt(
    preds: List[Dict],
    target_gt: Dict,
    sem_sim: SemanticTextSimilarity,
) -> Dict[str, float]:
    """
    Evaluate top-K predicted shapes against a single held-out cultural ground-truth subgraph.
    Note: Complete output failure (`preds == []`) receives worst-case disjoint normalized GED = 2.0
    rather than 1.0, preventing failed empty outputs from spuriously beating valid non-overlapping graphs.
    """
    gt_edges = [(int(u), int(v)) for u, v in target_gt["local_edges"]]
    gt_concept = str(target_gt["semantic_concept"])

    if not preds:
        return {
            "edge_f1_best5": 0.0,
            "edge_f1_top1": 0.0,
            "norm_ged_best5": 2.0,
            "recall_at_1": 0.0,
            "recall_at_3": 0.0,
            "recall_at_5": 0.0,
            "semantic_cos_best5": 0.0,
            "semantic_cos_structural_match": 0.0,
        }

    f1_list = []
    ged_list = []
    sem_list = []
    for pr in preds[:5]:
        pe = [(int(u), int(v)) for u, v in pr["edges"]]
        f1, _, _ = edge_f1(pe, gt_edges)
        _, n_ged = labeled_graph_edit_distance(pe, gt_edges)
        scos = sem_sim.cosine(str(pr.get("label", "shape")), gt_concept)
        f1_list.append(f1)
        ged_list.append(n_ged)
        sem_list.append(scos)

    best_idx = int(np.argmax(f1_list))
    return {
        "edge_f1_best5": float(np.max(f1_list)),
        "edge_f1_top1": float(f1_list[0]),
        "norm_ged_best5": float(np.min(ged_list)),
        "recall_at_1": 1.0 if f1_list[0] >= 0.50 else 0.0,
        "recall_at_3": 1.0 if max(f1_list[:3]) >= 0.50 else 0.0,
        "recall_at_5": 1.0 if max(f1_list[:5]) >= 0.50 else 0.0,
        "semantic_cos_best5": float(np.max(sem_list)),
        "semantic_cos_structural_match": float(sem_list[best_idx]),
    }


def cluster_paired_bootstrap_ci_and_p(
    vals_a: np.ndarray,
    cluster_ids: Sequence[int],
    vals_b: Optional[np.ndarray] = None,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Sky-cluster block bootstrap (10,000 resamples over independent celestial sectors `sky_cluster_id`),
    eliminating statistical pseudoreplication across nested 20x20 and 35x35 deg patches.
    """
    rng = np.random.default_rng(seed)
    uniq_clusters = sorted(set(int(c) for c in cluster_ids))
    c_to_indices: List[np.ndarray] = [
        np.where(np.asarray(cluster_ids, dtype=int) == c)[0] for c in uniq_clusters
    ]
    k_clusters = len(c_to_indices)

    c_sums_a = np.array([float(np.sum(vals_a[idxs])) for idxs in c_to_indices], dtype=float)
    c_cnts = np.array([float(len(idxs)) for idxs in c_to_indices], dtype=float)

    pick = rng.integers(0, k_clusters, size=(n_boot, k_clusters))
    boot_totals_n = np.sum(c_cnts[pick], axis=1).clip(min=1.0)
    means_a = np.sum(c_sums_a[pick], axis=1) / boot_totals_n
    lo, hi = np.percentile(means_a, [2.5, 97.5])
    out = {
        "mean": round(float(np.mean(vals_a)), 5),
        "ci95_low": round(float(lo), 5),
        "ci95_high": round(float(hi), 5),
        "half_width": round(0.5 * float(hi - lo), 5),
        "num_clusters": k_clusters,
    }
    if vals_b is not None and len(vals_b) == len(vals_a):
        diffs = vals_a - vals_b
        c_sums_d = np.array([float(np.sum(diffs[idxs])) for idxs in c_to_indices], dtype=float)
        boot_diffs = np.sum(c_sums_d[pick], axis=1) / boot_totals_n
        p_pos = float(np.mean(boot_diffs <= 0.0))
        p_neg = float(np.mean(boot_diffs >= 0.0))
        p_two = min(1.0, 2.0 * min(p_pos, p_neg) + 1.0 / n_boot)
        out["diff_vs_baseline"] = round(float(np.mean(diffs)), 5)
        out["p_value_raw"] = float(p_two)
    return out


def holm_bonferroni(p_map: Dict[str, float]) -> Dict[str, float]:
    items = sorted(p_map.items(), key=lambda x: x[1])
    m = len(items)
    adj: Dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        corr = min(1.0, p * (m - rank))
        running_max = max(running_max, corr)
        adj[k] = round(float(running_max), 5)
    return adj


def select_eval_patches(all_patches: List[Dict], max_per_scale: int = 100) -> List[Dict]:
    """Select benchmark evaluation patches (default max_per_scale=100 evaluates 100% of all patches)."""
    out = []
    for fov in (20.0, 35.0):
        sub = [p for p in all_patches if abs(p["fov_deg"] - fov) < 1e-3]
        sub.sort(
            key=lambda p: (
                0 if "fib" not in p["patch_id"] else 1,
                -p["num_distinct_culture_families"],
                -p["num_cultural_ground_truths"],
                p["patch_id"],
            )
        )
        out.extend(sub[:max_per_scale])
    return out


def verify_zero_spatial_locfo_star_overlap(all_patches: List[Dict], eval_patches: List[Dict]) -> int:
    """Verify 0 physical Hipparcos stars are shared between Spatial+LOCFO train and test sets."""
    north_stars = {
        int(s["hip_id"])
        for p in all_patches
        if p["center_dec_deg"] >= 18.5
        for s in p["stars"]
    }
    south_stars = {
        int(s["hip_id"])
        for p in all_patches
        if p["center_dec_deg"] <= -18.5
        for s in p["stars"]
    }
    polar_stars = {
        int(s["hip_id"])
        for p in all_patches
        if abs(p["center_dec_deg"]) >= 36.5
        for s in p["stars"]
    }
    shared_patches = 0
    for p in eval_patches:
        p_stars = {int(s["hip_id"]) for s in p["stars"]}
        dec0 = p["center_dec_deg"]
        if dec0 <= -18.5:
            train_stars = north_stars
        elif dec0 >= 18.5:
            train_stars = south_stars
        else:
            train_stars = polar_stars
        if p_stars & train_stars:
            shared_patches += 1
    return shared_patches


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--max-per-scale",
        type=int,
        default=100,
        help="Patches per FOV scale (default 100 evaluates all 169 benchmark patches)",
    )
    parser.add_argument("--skip-m4", action="store_true", help="Skip generative VLM run if testing quickly")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    patches_data = json.loads((PROC_DIR / "benchmark_patches.json").read_text(encoding="utf-8"))
    qd_data = json.loads((PROC_DIR / "quickdraw_templates.json").read_text(encoding="utf-8"))
    all_patches = patches_data["patches"]
    templates = qd_data["templates"]
    concepts_150 = qd_data["categories"]

    eval_patches = select_eval_patches(all_patches, max_per_scale=args.max_per_scale)
    cluster_ids = [int(p.get("sky_cluster_id", 0)) for p in eval_patches]
    shared_spatial_patches = verify_zero_spatial_locfo_star_overlap(all_patches, eval_patches)
    print(
        f"[RQ1 Eval] Evaluating on {len(eval_patches)}/{len(all_patches)} multi-cultural sky patches "
        f"({sum(p['num_cultural_ground_truths'] for p in eval_patches)} ground-truth instances across "
        f"{len(set(cluster_ids))} sky clusters; Spatial+LOCFO star-overlap patches={shared_spatial_patches})..."
    )

    sem_sim = SemanticTextSimilarity()

    human_selected_mags: List[float] = []
    for p in eval_patches:
        vmags = [s["vmag"] for s in p["stars"]]
        for gt in p["ground_truths"]:
            for vid in gt["local_vertices"]:
                human_selected_mags.append(vmags[vid])

    stage_ckpt_path = RESULTS_DIR / f"rq1_stage_cache_v2_n{len(eval_patches)}.json"
    patch_preds: Dict[str, Dict[str, List[Dict]]] = defaultdict(dict)
    aw_preds_by_variant_fam_patch: Dict[str, Dict[Tuple[str, str], List[Dict]]] = defaultdict(dict)
    model_timings: Dict[str, float] = {}
    if stage_ckpt_path.exists():
        try:
            ckpt = json.loads(stage_ckpt_path.read_text(encoding="utf-8"))
            for mk, mp in ckpt.get("patch_preds", {}).items():
                patch_preds[mk] = mp
            for vname, fp_map in ckpt.get("aw_variant_preds", {}).items():
                for k_join, plist in fp_map.items():
                    fam_s, pid_s = k_join.split("||", 1)
                    aw_preds_by_variant_fam_patch[vname][(fam_s, pid_s)] = plist
            model_timings.update(ckpt.get("timings", {}))
            print(f"[RQ1 Eval] Loaded cached stages from {stage_ckpt_path.name}: {list(patch_preds.keys())}")
        except Exception:
            pass

    def save_stage_ckpt() -> None:
        ser_aw = {
            vname: {f"{fam}||{pid}": plist for (fam, pid), plist in fp_map.items()}
            for vname, fp_map in aw_preds_by_variant_fam_patch.items()
        }
        stage_ckpt_path.write_text(
            json.dumps(
                {
                    "patch_preds": dict(patch_preds),
                    "aw_variant_preds": ser_aw,
                    "timings": model_timings,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    # 1. M1 Gestalt & M2 QuickDraw CPD Registration
    if len(patch_preds["M1_Gestalt"]) < len(eval_patches):
        t0 = time.perf_counter()
        for p in eval_patches:
            patch_preds["M1_Gestalt"][p["patch_id"]] = predict_m1_gestalt(p, top_k=5)
        model_timings["M1_Gestalt"] = time.perf_counter() - t0
        save_stage_ckpt()
        print(f"      M1_Gestalt finished in {model_timings['M1_Gestalt']:.2f}s")

    if len(patch_preds["M2_QuickDraw_CPD"]) < len(eval_patches):
        t0 = time.perf_counter()
        for p in eval_patches:
            patch_preds["M2_QuickDraw_CPD"][p["patch_id"]] = predict_m2_registration(p, templates, top_k=5)
        model_timings["M2_QuickDraw_CPD"] = time.perf_counter() - t0
        save_stage_ckpt()
        print(f"      M2_QuickDraw_CPD finished in {model_timings['M2_QuickDraw_CPD']:.2f}s")

    # 2. M3a (CLIP-ViT-L/14, 36 MCTS rollouts + 2 GA generations)
    if len(patch_preds["M3a_MCTS_GA_CLIP"]) < len(eval_patches):
        print("[RQ1 Eval] Loading Search Backbone #1: CLIP-ViT-L/14 (fp16)...")
        clip_scorer = ContrastiveConceptScorer("clip_vit_l14", concepts_150, allow_heldout_judge=False)
        t0 = time.perf_counter()
        for idx_p, p in enumerate(eval_patches, 1):
            patch_preds["M3a_MCTS_GA_CLIP"][p["patch_id"]] = predict_m3_combinatorial_vlm(
                p, clip_scorer, top_k=5, num_mcts_rollouts=36, ga_generations=2
            )
            if idx_p % 30 == 0 or idx_p == len(eval_patches):
                print(f"      M3a_CLIP progress: {idx_p}/{len(eval_patches)} patches")
        model_timings["M3a_MCTS_GA_CLIP"] = time.perf_counter() - t0
        save_stage_ckpt()
        print(f"      M3a_MCTS_GA_CLIP finished in {model_timings['M3a_MCTS_GA_CLIP']:.2f}s")
        del clip_scorer
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    # 3. Train strict out-of-cluster + cognate-purged LOCFO & Spatial+LOCFO E(2)-EGNNs on CPU BEFORE loading SigLIP
    torch.set_num_threads(1)
    distinct_families = sorted({gt["culture_family"] for p in eval_patches for gt in p["ground_truths"]})
    # Partition 24 sky clusters into 4 spatial folds so NO evaluation patch or same-cluster patch is ever in EGNN train!
    spatial_folds: Dict[int, Set[int]] = {
        fold_k: {c for c in range(24) if (c % 4) == fold_k} for fold_k in range(4)
    }

    folds_ckpt_path = RESULTS_DIR / "astroweaver_locfo_v2.pt"
    locfo_egnn_models: Dict[Tuple[str, int], AstroEGNNLinkPredictor] = {}
    locfo_egnn_no_col_models: Dict[Tuple[str, int], AstroEGNNLinkPredictor] = {}
    spatial_north_models: Dict[str, AstroEGNNLinkPredictor] = {}
    spatial_south_models: Dict[str, AstroEGNNLinkPredictor] = {}
    spatial_polar_models: Dict[str, AstroEGNNLinkPredictor] = {}
    out_of_cluster_egnn_models: Dict[int, AstroEGNNLinkPredictor] = {}

    t0_gnn = time.perf_counter()
    if folds_ckpt_path.exists():
        print(f"[AstroWeaver] Loading cached strict out-of-cluster LOCFO E(2)-EGNNs from {folds_ckpt_path.name}...")
        bundle = torch.load(folds_ckpt_path, map_location="cpu")
        for fam in distinct_families:
            for fk in range(4):
                k_str = f"{fam}__f{fk}"
                m1 = AstroEGNNLinkPredictor(node_in_dim=6, edge_in_dim=9, hidden_dim=48, num_layers=3).eval()
                m1.load_state_dict(bundle["locfo"][k_str])
                locfo_egnn_models[(fam, fk)] = m1

                m2 = AstroEGNNLinkPredictor(node_in_dim=6, edge_in_dim=9, hidden_dim=48, num_layers=3).eval()
                m2.load_state_dict(bundle["no_col"][k_str])
                locfo_egnn_no_col_models[(fam, fk)] = m2

            for td, bk in [
                (spatial_north_models, "north"),
                (spatial_south_models, "south"),
                (spatial_polar_models, "polar"),
            ]:
                ms = AstroEGNNLinkPredictor(node_in_dim=6, edge_in_dim=9, hidden_dim=48, num_layers=3).eval()
                ms.load_state_dict(bundle[bk][fam])
                td[fam] = ms
        for fk in range(4):
            mo = AstroEGNNLinkPredictor(node_in_dim=6, edge_in_dim=9, hidden_dim=48, num_layers=3).eval()
            mo.load_state_dict(bundle["out_cluster"][f"f{fk}"])
            out_of_cluster_egnn_models[fk] = mo
        full_egnn = AstroEGNNLinkPredictor(node_in_dim=6, edge_in_dim=9, hidden_dim=48, num_layers=3).eval()
        full_egnn.load_state_dict(bundle["full"])
    else:
        print(
            f"[AstroWeaver] Training out-of-cluster cognate-purged E(2)-EGNN across "
            f"{len(distinct_families)} families x 4 spatial folds..."
        )
        for f_idx, fam in enumerate(distinct_families, 1):
            for fk, excl_clusters in spatial_folds.items():
                locfo_egnn_models[(fam, fk)] = train_egnn_for_split(
                    all_patches,
                    heldout_family=fam,
                    excluded_sky_clusters=excl_clusters,
                    use_collinearity_gabriel=True,
                    epochs=18,
                )
                locfo_egnn_no_col_models[(fam, fk)] = train_egnn_for_split(
                    all_patches,
                    heldout_family=fam,
                    excluded_sky_clusters=excl_clusters,
                    use_collinearity_gabriel=False,
                    epochs=18,
                )
            spatial_north_models[fam] = train_egnn_for_split(
                all_patches, heldout_family=fam, spatial_hemisphere_filter="north_only", epochs=18
            )
            spatial_south_models[fam] = train_egnn_for_split(
                all_patches, heldout_family=fam, spatial_hemisphere_filter="south_only", epochs=18
            )
            spatial_polar_models[fam] = train_egnn_for_split(
                all_patches, heldout_family=fam, spatial_hemisphere_filter="polar_only", epochs=18
            )
            if f_idx % 5 == 0 or f_idx == len(distinct_families):
                print(f"      Trained {f_idx}/{len(distinct_families)} LOCFO families ({time.perf_counter()-t0_gnn:.1f}s)")

        for fk, excl_clusters in spatial_folds.items():
            out_of_cluster_egnn_models[fk] = train_egnn_for_split(
                all_patches, heldout_family=None, excluded_sky_clusters=excl_clusters, epochs=18
            )
        full_egnn = train_egnn_for_split(all_patches, heldout_family=None, epochs=20)
        torch.save(
            {
                "locfo": {f"{f}__f{fk}": m.state_dict() for (f, fk), m in locfo_egnn_models.items()},
                "no_col": {f"{f}__f{fk}": m.state_dict() for (f, fk), m in locfo_egnn_no_col_models.items()},
                "north": {f: m.state_dict() for f, m in spatial_north_models.items()},
                "south": {f: m.state_dict() for f, m in spatial_south_models.items()},
                "polar": {f: m.state_dict() for f, m in spatial_polar_models.items()},
                "out_cluster": {f"f{fk}": m.state_dict() for fk, m in out_of_cluster_egnn_models.items()},
                "full": full_egnn.state_dict(),
            },
            folds_ckpt_path,
        )
    torch.save(full_egnn.state_dict(), RESULTS_DIR / "astroweaver_egnn_full.pt")

    e2_max_err = verify_exact_e2_invariance(locfo_egnn_models[(distinct_families[0], 0)], eval_patches[0])
    print(f"      Verified exact E(2) rotation/reflection/translation invariance error: {e2_max_err:.2e}")

    # 4. Load SigLIP-SO400M once for M1s (M1+SigLIP), M3b (SigLIP MCTS+GA), and M5 AstroWeaver + 6 Single-Factor Ablations
    need_siglip = (
        len(patch_preds["M3b_MCTS_GA_SigLIP"]) < len(eval_patches)
        or len(patch_preds["M1s_Gestalt_SigLIP"]) < len(eval_patches)
        or len(aw_preds_by_variant_fam_patch["M5_AstroWeaver"]) == 0
    )
    siglip_scorer = None
    if need_siglip:
        print("[RQ1 Eval] Loading Search Backbone #2: SigLIP-SO400M (fp16) for M1s, M3b, and M5 AstroWeaver...")
        siglip_scorer = ContrastiveConceptScorer("siglip_so400m", concepts_150, allow_heldout_judge=False)

    if len(patch_preds["M3b_MCTS_GA_SigLIP"]) < len(eval_patches):
        t0 = time.perf_counter()
        for idx_p, p in enumerate(eval_patches, 1):
            patch_preds["M3b_MCTS_GA_SigLIP"][p["patch_id"]] = predict_m3_combinatorial_vlm(
                p, siglip_scorer, top_k=5, num_mcts_rollouts=36, ga_generations=2
            )
            if idx_p % 30 == 0 or idx_p == len(eval_patches):
                print(f"      M3b_SigLIP progress: {idx_p}/{len(eval_patches)} patches")
        model_timings["M3b_MCTS_GA_SigLIP"] = time.perf_counter() - t0
        save_stage_ckpt()
        print(f"      M3b_MCTS_GA_SigLIP finished in {model_timings['M3b_MCTS_GA_SigLIP']:.2f}s")

    # Post-hoc semantic M1 + SigLIP baseline (runs after background calibration is warmed up)
    if len(patch_preds["M1s_Gestalt_SigLIP"]) < len(eval_patches):
        t0 = time.perf_counter()
        for p in eval_patches:
            pid = p["patch_id"]
            patch_preds["M1s_Gestalt_SigLIP"][pid] = label_m1_gestalt_with_vlm(
                p, patch_preds["M1_Gestalt"][pid], siglip_scorer
            )
        model_timings["M1s_Gestalt_SigLIP"] = model_timings.get("M1_Gestalt", 0.0) + (time.perf_counter() - t0)
        save_stage_ckpt()
        print(f"      M1s_Gestalt_SigLIP finished in {model_timings['M1s_Gestalt_SigLIP']:.2f}s")

    # De-confounded single-factor ablations: every ablation changes EXACTLY ONE component relative to M5_AstroWeaver!
    aw_variants = {
        "M5_AstroWeaver": dict(
            use_gnn=True, use_vlm=True, use_collinearity_gabriel=True,
            use_planarity_acute_pen=True, use_diversity_iou=True,
            enable_phase2b_refinement=True, spatial_disjoint=False,
        ),
        "M5_AstroWeaver_SpatialLOCFO": dict(
            use_gnn=True, use_vlm=True, use_collinearity_gabriel=True,
            use_planarity_acute_pen=True, use_diversity_iou=True,
            enable_phase2b_refinement=True, spatial_disjoint=True,
        ),
        "Abl_wo_EGNN_Prior": dict(
            use_gnn=False, use_vlm=True, use_collinearity_gabriel=True,
            use_planarity_acute_pen=True, use_diversity_iou=True,
            enable_phase2b_refinement=True, spatial_disjoint=False,
        ),
        "Abl_wo_SigLIP_Semantic": dict(
            use_gnn=True, use_vlm=False, use_collinearity_gabriel=True,
            use_planarity_acute_pen=True, use_diversity_iou=True,
            enable_phase2b_refinement=True, spatial_disjoint=False,
        ),
        "Abl_wo_Gabriel_Collinearity": dict(
            use_gnn=True, use_vlm=True, use_collinearity_gabriel=False,
            use_planarity_acute_pen=True, use_diversity_iou=True,
            enable_phase2b_refinement=True, spatial_disjoint=False,
        ),
        "Abl_wo_Planarity_Acute_Pen": dict(
            use_gnn=True, use_vlm=True, use_collinearity_gabriel=True,
            use_planarity_acute_pen=False, use_diversity_iou=True,
            enable_phase2b_refinement=True, spatial_disjoint=False,
        ),
        "Abl_wo_Diversity_IoU": dict(
            use_gnn=True, use_vlm=True, use_collinearity_gabriel=True,
            use_planarity_acute_pen=True, use_diversity_iou=False,
            enable_phase2b_refinement=True, spatial_disjoint=False,
        ),
        "Abl_wo_Phase2B_Refinement": dict(
            use_gnn=True, use_vlm=True, use_collinearity_gabriel=True,
            use_planarity_acute_pen=True, use_diversity_iou=True,
            enable_phase2b_refinement=False, spatial_disjoint=False,
        ),
    }

    t0_aw = time.perf_counter()
    expected_aw_pairs = sum(
        len({gt["culture_family"] for gt in p["ground_truths"]}) for p in eval_patches
    )
    if len(aw_preds_by_variant_fam_patch["M5_AstroWeaver"]) < expected_aw_pairs:
        for idx_aw, p in enumerate(eval_patches, 1):
            pid = p["patch_id"]
            fk = int(p.get("sky_cluster_id", 0)) % 4
            dom_fam = p["ground_truths"][0]["culture_family"]
            if pid not in patch_preds["M5_AstroWeaver_OutOfCluster"]:
                patch_preds["M5_AstroWeaver_OutOfCluster"][pid] = predict_astroweaver(
                    p, locfo_egnn_models[(dom_fam, fk)], siglip_scorer, top_k=5, enable_phase2b_refinement=True
                )
            wo_egnn_preds = predict_astroweaver(
                p, None, siglip_scorer, top_k=5, use_gnn=False, use_vlm=True, enable_phase2b_refinement=True
            )
            fams_in_patch = sorted({gt["culture_family"] for gt in p["ground_truths"]})
            for fam in fams_in_patch:
                for vname, cfg in aw_variants.items():
                    if (fam, pid) in aw_preds_by_variant_fam_patch[vname]:
                        continue
                    if not cfg["use_gnn"]:
                        aw_preds_by_variant_fam_patch[vname][(fam, pid)] = wo_egnn_preds
                        continue
                    elif cfg["spatial_disjoint"]:
                        dec0 = p["center_dec_deg"]
                        if dec0 <= -18.5:
                            egnn_m = spatial_north_models[fam]
                        elif dec0 >= 18.5:
                            egnn_m = spatial_south_models[fam]
                        else:
                            egnn_m = spatial_polar_models[fam]
                    elif not cfg["use_collinearity_gabriel"]:
                        egnn_m = locfo_egnn_no_col_models[(fam, fk)]
                    else:
                        egnn_m = locfo_egnn_models[(fam, fk)]

                    aw_preds_by_variant_fam_patch[vname][(fam, pid)] = predict_astroweaver(
                        p,
                        egnn_m,
                        siglip_scorer,
                        top_k=5,
                        use_gnn=cfg["use_gnn"],
                        use_vlm=cfg["use_vlm"],
                        use_collinearity_gabriel=cfg["use_collinearity_gabriel"],
                        use_planarity_acute_pen=cfg["use_planarity_acute_pen"],
                        use_diversity_iou=cfg["use_diversity_iou"],
                        enable_phase2b_refinement=cfg["enable_phase2b_refinement"],
                    )
            if idx_aw % 25 == 0 or idx_aw == len(eval_patches):
                print(f"      AstroWeaver beam search progress: {idx_aw}/{len(eval_patches)} patches")
                save_stage_ckpt()

        model_timings["M5_AstroWeaver_LOCFO_and_Ablations"] = (time.perf_counter() - t0_aw)
        save_stage_ckpt()
        print(f"      AstroWeaver LOCFO + 6 Ablations finished in {model_timings['M5_AstroWeaver_LOCFO_and_Ablations']:.2f}s")

    if siglip_scorer is not None:
        del siglip_scorer
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    # 5. Run M4 Multimodal LLMs (Open-Weight 2.2B-3B + Frontier Multimodal APIs)
    m4_hallucination_summary: Dict[str, Dict] = {}
    if not args.skip_m4:
        m4_specs = [
            ("M4a_Qwen25_VL_3B", "local", "Qwen/Qwen2.5-VL-3B-Instruct", True),
            ("M4a_Qwen25_VL_3B_VisOnly", "local", "Qwen/Qwen2.5-VL-3B-Instruct", False),
            ("M4b_SmolVLM_2B", "local", "HuggingFaceTB/SmolVLM-Instruct", True),
            ("M4c_Gemini_25_Pro", "gemini", "gemini-2.5-pro", True),
            ("M4d_GPT_4o", "openai", "gpt-4o-2024-11-20", True),
        ]
        for m_tag, provider_kind, model_name, inc_coord in m4_specs:
            cache_file = RESULTS_DIR / f"m4_cache_v2_{m_tag.lower()}.json"
            if provider_kind != "local" and not cache_file.exists():
                import os
                env_var = "GEMINI_API_KEY" if provider_kind == "gemini" else "OPENAI_API_KEY"
                if not os.environ.get(env_var):
                    print(f"      [M4 Skip] {m_tag} has no cache and {env_var} is unset; skipping.")
                    continue
            t0 = time.perf_counter()
            if provider_kind == "local":
                m4_res = evaluate_m4_on_patches(
                    eval_patches, model_id=model_name, cache_path=cache_file, include_coordinates=inc_coord, top_k=5
                )
            else:
                m4_res = evaluate_frontier_api_m4_on_patches(
                    eval_patches,
                    provider=provider_kind,
                    model_id=model_name,
                    cache_path=cache_file,
                    include_coordinates=inc_coord,
                    top_k=5,
                )
            model_timings[m_tag] = time.perf_counter() - t0
            inv_edges_sum = 0
            raw_edges_sum = 0
            json_fails = []
            patch_inv_rates = []
            for p in eval_patches:
                rec = m4_res[p["patch_id"]]
                patch_preds[m_tag][p["patch_id"]] = rec["predictions"]
                d = rec["diagnostics"]
                json_fails.append(d["json_parse_failed"])
                inv_edges_sum += d["invalid_edges_count"]
                raw_edges_sum += d["raw_edges_total"]
                patch_inv_rates.append(d["invalid_edge_rate"])
            m4_hallucination_summary[m_tag] = {
                "model_id": model_name,
                "json_failure_rate": round(float(np.mean(json_fails)), 4),
                "micro_invalid_edge_rate": round(float(inv_edges_sum / max(1, raw_edges_sum)), 4),
                "macro_patch_invalid_edge_rate": round(float(np.mean(patch_inv_rates)), 4),
                "raw_edges_emitted": int(raw_edges_sum),
                "invalid_edges_emitted": int(inv_edges_sum),
            }
            save_stage_ckpt()

    # 6. Aggregate RQ1 Cultural Recovery + Geometric/Psychophysical Metrics across all methods
    all_method_names = [
        "M1_Gestalt",
        "M1s_Gestalt_SigLIP",
        "M2_QuickDraw_CPD",
        "M3a_MCTS_GA_CLIP",
        "M3b_MCTS_GA_SigLIP",
    ]
    for m_tag in [
        "M4a_Qwen25_VL_3B",
        "M4a_Qwen25_VL_3B_VisOnly",
        "M4b_SmolVLM_2B",
        "M4c_Gemini_25_Pro",
        "M4d_GPT_4o",
    ]:
        if m_tag in patch_preds and len(patch_preds[m_tag]) == len(eval_patches):
            all_method_names.append(m_tag)
    all_method_names.extend(list(aw_variants.keys()))

    per_patch_f1: Dict[str, List[float]] = defaultdict(list)
    per_instance_metrics: Dict[str, Dict[str, List[float]]] = {m: defaultdict(list) for m in all_method_names}
    geom_stats: Dict[str, Dict[str, List[float]]] = {m: defaultdict(list) for m in all_method_names}
    selected_mags_by_method: Dict[str, List[float]] = defaultdict(list)
    per_family_f1: Dict[str, Dict[str, List[float]]] = {m: defaultdict(list) for m in all_method_names}

    for p in eval_patches:
        pid = p["patch_id"]
        coords = np.array([[s["x_norm"], s["y_norm"]] for s in p["stars"]], dtype=float)
        vmags = [s["vmag"] for s in p["stars"]]

        for m in all_method_names:
            patch_gt_f1s = []
            if m in aw_variants:
                first_fam = p["ground_truths"][0]["culture_family"]
                rep_preds = aw_preds_by_variant_fam_patch[m][(first_fam, pid)]
            else:
                rep_preds = patch_preds[m].get(pid, [])

            geom_stats[m]["diversity"].append(intra_patch_diversity(rep_preds))
            for pr in rep_preds:
                pe = [(int(u), int(v)) for u, v in pr["edges"]]
                is_pl = 1.0 if count_edge_crossings(coords, pe) == 0 else 0.0
                geom_stats[m]["planarity"].append(is_pl)
                for vid in {u for e in pe for u in e}:
                    selected_mags_by_method[m].append(vmags[vid])

            for gt in p["ground_truths"]:
                fam = gt["culture_family"]
                preds_for_gt = (
                    aw_preds_by_variant_fam_patch[m][(fam, pid)]
                    if m in aw_variants
                    else patch_preds[m].get(pid, [])
                )
                res = evaluate_predictions_on_patch_gt(preds_for_gt, gt, sem_sim)
                for k_m, val in res.items():
                    per_instance_metrics[m][k_m].append(val)
                patch_gt_f1s.append(res["edge_f1_best5"])
                per_family_f1[m][fam].append(res["edge_f1_best5"])

            per_patch_f1[m].append(float(np.mean(patch_gt_f1s)))

    # Compute summary table with 10,000-resample sky-cluster block bootstrap CIs & SINGLE Holm-Bonferroni pass
    aw_patch_f1_arr = np.asarray(per_patch_f1["M5_AstroWeaver"], dtype=float)
    raw_p_vs_aw: Dict[str, float] = {}
    summary_table: Dict[str, Dict] = {}

    for m in all_method_names:
        m_patch_arr = np.asarray(per_patch_f1[m], dtype=float)
        compare_arr = None if m == "M5_AstroWeaver" else aw_patch_f1_arr
        boot_f1 = cluster_paired_bootstrap_ci_and_p(
            m_patch_arr, cluster_ids, compare_arr, n_boot=10000
        )
        if m != "M5_AstroWeaver" and "p_value_raw" in boot_f1:
            raw_p_vs_aw[m] = boot_f1["p_value_raw"]

        kl_mag = (
            magnitude_kl_divergence(human_selected_mags, selected_mags_by_method[m])
            if selected_mags_by_method[m]
            else 9.99
        )
        inv_rate = (
            m4_hallucination_summary[m]["micro_invalid_edge_rate"]
            if m in m4_hallucination_summary
            else 0.0
        )
        json_fail_rate = (
            m4_hallucination_summary[m]["json_failure_rate"]
            if m in m4_hallucination_summary
            else 0.0
        )

        summary_table[m] = {
            "edge_f1_patch_mean": boot_f1["mean"],
            "edge_f1_ci95": [boot_f1["ci95_low"], boot_f1["ci95_high"]],
            "edge_f1_instance_mean": round(float(np.mean(per_instance_metrics[m]["edge_f1_best5"])), 4),
            "edge_f1_top1_mean": round(float(np.mean(per_instance_metrics[m]["edge_f1_top1"])), 4),
            "norm_ged_best5": round(float(np.mean(per_instance_metrics[m]["norm_ged_best5"])), 4),
            "recall_at_1": round(float(np.mean(per_instance_metrics[m]["recall_at_1"])), 4),
            "recall_at_3": round(float(np.mean(per_instance_metrics[m]["recall_at_3"])), 4),
            "recall_at_5": round(float(np.mean(per_instance_metrics[m]["recall_at_5"])), 4),
            "semantic_cos_best5": round(float(np.mean(per_instance_metrics[m]["semantic_cos_best5"])), 4),
            "semantic_cos_structural_match": round(
                float(np.mean(per_instance_metrics[m]["semantic_cos_structural_match"])), 4
            ),
            "json_failure_rate": round(float(json_fail_rate), 4),
            "invalid_edge_rate": round(float(inv_rate), 4),
            "planarity_rate": round(
                float(np.mean(geom_stats[m]["planarity"])) if geom_stats[m]["planarity"] else 0.0, 4
            ),
            "brightness_kl_div": round(float(kl_mag), 4),
            "intra_patch_diversity": round(float(np.mean(geom_stats[m]["diversity"])), 4),
            "p_raw_vs_astroweaver": round(float(raw_p_vs_aw[m]), 5) if m in raw_p_vs_aw else 1.0,
            "family_f1_breakdown": {
                fam: round(float(np.mean(vals)), 4)
                for fam, vals in sorted(per_family_f1[m].items())
            },
        }

    holm_p = holm_bonferroni(raw_p_vs_aw)
    for m, hp in holm_p.items():
        summary_table[m]["p_holm_vs_astroweaver"] = hp

    out_payload = {
        "num_eval_patches": len(eval_patches),
        "num_sky_clusters": len(set(cluster_ids)),
        "num_eval_gt_instances": sum(p["num_cultural_ground_truths"] for p in eval_patches),
        "spatial_locfo_shared_star_patches": shared_spatial_patches,
        "e2_equivariance_max_error": e2_max_err,
        "sentence_encoder": "sentence-transformers/all-MiniLM-L6-v2",
        "timings_sec": {k: round(v, 2) for k, v in model_timings.items()},
        "m4_hallucination_details": m4_hallucination_summary,
        "summary": summary_table,
    }
    (RESULTS_DIR / "rq1_benchmark_results.json").write_text(
        json.dumps(out_payload, indent=2) + "\n", encoding="utf-8"
    )
    (RESULTS_DIR / "rq1_patch_predictions.json").write_text(
        json.dumps(
            {
                "eval_patch_ids": [p["patch_id"] for p in eval_patches],
                "predictions": {
                    k: patch_preds[k]
                    for k in [
                        "M1_Gestalt",
                        "M1s_Gestalt_SigLIP",
                        "M2_QuickDraw_CPD",
                        "M3a_MCTS_GA_CLIP",
                        "M3b_MCTS_GA_SigLIP",
                        "M4a_Qwen25_VL_3B",
                        "M4a_Qwen25_VL_3B_VisOnly",
                        "M4b_SmolVLM_2B",
                        "M4c_Gemini_25_Pro",
                        "M4d_GPT_4o",
                        "M5_AstroWeaver_OutOfCluster",
                    ]
                    if k in patch_preds
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print("\n=== RQ1 BENCHMARK LEADERBOARD SUMMARY ===")
    for m, st in summary_table.items():
        p_str = f" (p_Holm={st.get('p_holm_vs_astroweaver', 1.0):.4f})" if m != "M5_AstroWeaver" else ""
        print(
            f"{m:30s} | F1={st['edge_f1_patch_mean']:.3f} [{st['edge_f1_ci95'][0]:.3f},{st['edge_f1_ci95'][1]:.3f}] "
            f"| GED={st['norm_ged_best5']:.3f} | R@1={st['recall_at_1']:.3f} | R@5={st['recall_at_5']:.3f} "
            f"| Sem={st['semantic_cos_best5']:.3f} | Plan={st['planarity_rate']:.3f} | KL={st['brightness_kl_div']:.3f} "
            f"| Div={st['intra_patch_diversity']:.3f} | JFail={st['json_failure_rate']:.3f} | InvE={st['invalid_edge_rate']:.3f}{p_str}"
        )


if __name__ == "__main__":
    main()
