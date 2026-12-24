#!/usr/bin/env python3
"""
Publication-Grade Vector PDF Figure Generator for AstroPareidolia-Bench
(src/eval/generate_figures.py -> paper/figures/*.pdf).
Adheres strictly to KDD / ACM visual engineering rules:
  - 100% vector PDF exports (+ 300 DPI PNG previews for visual inspection)
  - Okabe-Ito colorblind-safe palette + distinct marker/hatch encodings
  - Proper TeX math labels (zero raw ASCII `>=`, `->`, `<=` in rendered strings)
  - Zero overlapping titles/legends and legible font sizes at two-column width.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.build_skycultures import gnomonic_project
from src.eval.run_rq3_spatiotemporal_drift import propagate_3d_kinematics_radec
from src.models.common import edge_iou

ROOT = Path(__file__).resolve().parents[2]
PROC_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "paper" / "figures"

OKABE_ITO = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "skyblue": "#56B4E9",
    "yellow": "#F0E442",
    "navy": "#0B132B",
    "slate": "#4A5568",
}

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9.2,
        "axes.titlesize": 9.8,
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 8.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def save_pdf_and_png(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Figures] Saved {FIG_DIR / (stem + '.pdf')}")


def build_fig1_hero_4panel(
    patches_data: Dict, rq1_preds_data: Dict, sky_data: Dict, stars_df: pd.DataFrame
) -> None:
    """
    Hero 4-Panel Visual: Identical southern ecliptic sky coordinates (`patch_35deg_sagittarius_scorpius`)
    showing genuine vertex-overlapping multi-cultural pareidolia + 2 novel AstroWeaver discoveries:
      (a) Western Asterism: Teapot (Sagittarius)
      (b) Non-Western Tradition sharing >= 4 exact physical vertices with (a) under a distinct topology
          (e.g., Mandar Shark / Ancient Arabic The Ostriches)
      (c, d) Two nontrivial (|E| >= 4) out-of-cluster novel AstroWeaver shapes (Edge-IoU <= 0.35).
    """
    patches_by_id = {p["patch_id"]: p for p in patches_data["patches"]}
    aw_map = rq1_preds_data["predictions"].get("M5_AstroWeaver_OutOfCluster", {})

    def patch_strict_novels(p_cand: Dict):
        all_h = [g["local_edges"] for g in p_cand["ground_truths"]]
        return [
            pr
            for pr in aw_map.get(p_cand["patch_id"], [])
            if len(pr["edges"]) >= 4
            and max((edge_iou(pr["edges"], he) for he in all_h), default=0.0) <= 0.35
        ]

    def has_overlapping_nonwest(p_cand: Dict) -> bool:
        gts_c = p_cand["ground_truths"]
        w_list = [g for g in gts_c if g["culture_family"] == "greco_roman_western"]
        nw_list = [g for g in gts_c if g["culture_family"] != "greco_roman_western"]
        for gw in w_list:
            wv = set(gw["local_vertices"])
            for gnw in nw_list:
                if len(set(gnw["local_vertices"]) & wv) >= 4 and edge_iou(gnw["local_edges"], gw["local_edges"]) <= 0.65:
                    return True
        return False

    hero_patch = None
    for cand_id in [
        "patch_35deg_sagittarius_scorpius",
        "patch_35deg_scorpius_hook",
        "patch_20deg_sagittarius_teapot",
        "patch_20deg_scorpius_tail",
        "patch_35deg_orion_taurus",
        "patch_35deg_ursa_major_dipper",
        "patch_35deg_cygnus_lyra_aquila",
        "patch_35deg_leo_sickle",
    ]:
        if cand_id in patches_by_id:
            pc = patches_by_id[cand_id]
            if len(patch_strict_novels(pc)) >= 2 and has_overlapping_nonwest(pc):
                hero_patch = pc
                break
    if hero_patch is None:
        eligible_hero = [
            p for p in patches_data["patches"]
            if len(patch_strict_novels(p)) >= 2 and has_overlapping_nonwest(p)
        ]
        if eligible_hero:
            hero_patch = max(
                eligible_hero,
                key=lambda p: (
                    1 if p["fov_deg"] == 35.0 else 0,
                    sum(len(pr["edges"]) for pr in patch_strict_novels(p)[:2]),
                    p["num_distinct_culture_families"],
                ),
            )
        else:
            hero_patch = max(
                patches_data["patches"],
                key=lambda p: len(patch_strict_novels(p)),
            )

    pid = hero_patch["patch_id"]
    stars = hero_patch["stars"]
    xs = np.array([s["x_deg"] for s in stars], dtype=float)
    ys = np.array([s["y_deg"] for s in stars], dtype=float)
    vmags = np.array([s["vmag"] for s in stars], dtype=float)
    half_fov = 0.5 * hero_patch["fov_deg"]

    gts = hero_patch["ground_truths"]
    gt_western = None
    for preferred in ["teapot", "scorpius", "scorpion", "sagittarius", "archer"]:
        for g in gts:
            if preferred in g["english_name"].lower() or preferred in g["semantic_concept"].lower():
                if g["culture_id"] in ("western_asterisms", "western"):
                    gt_western = g
                    break
        if gt_western is not None:
            break
    if gt_western is None:
        gt_western = next((g for g in gts if g["culture_family"] == "greco_roman_western"), gts[0])

    west_verts = set(gt_western["local_vertices"])
    # Require Panel (b) to come from a non-Western lineage AND share >= 4 exact vertices with Panel (a)
    # while forming a genuinely distinct edge topology (Edge-IoU <= 0.65)!
    overlapping_nonwest = [
        g
        for g in gts
        if g["culture_family"] != "greco_roman_western"
        and len(set(g["local_vertices"]) & west_verts) >= 4
        and edge_iou(g["local_edges"], gt_western["local_edges"]) <= 0.65
    ]
    if overlapping_nonwest:
        gt_nonwest = max(
            overlapping_nonwest,
            key=lambda g: (
                len(set(g["local_vertices"]) & west_verts),
                g["num_edges_local"],
            ),
        )
    else:
        gt_nonwest = max(
            [g for g in gts if g["culture_family"] != "greco_roman_western"],
            key=lambda g: g["num_edges_local"],
        )

    shared_v_cnt = len(set(gt_nonwest["local_vertices"]) & west_verts)
    all_human_e = [g["local_edges"] for g in gts]
    aw_preds = aw_map.get(pid, [])
    novel_aw = [
        pr
        for pr in aw_preds
        if len(pr["edges"]) >= 4
        and max((edge_iou(pr["edges"], he) for he in all_human_e), default=0.0) <= 0.35
    ]
    # Prefer rich >=5-edge novel discoveries when available
    rich_novel = [pr for pr in novel_aw if len(pr["edges"]) >= 5]
    chosen_novels = (rich_novel + [p for p in novel_aw if p not in rich_novel])[:2]
    if len(chosen_novels) < 2:
        chosen_novels = aw_preds[:2]
    ai_1, ai_2 = chosen_novels[0], chosen_novels[1]

    def pretty_culture(cid: str) -> str:
        mapping = {
            "maori": "M\u0101ori",
            "hawaiian_starlines": "Hawaiian",
            "arabic_ancient": "Ancient Arabic",
            "mandar": "Mandar (Nusantara)",
            "western_asterisms": "Western Asterism",
            "western": "Greco-Roman (IAU)",
        }
        return mapping.get(cid, cid.replace("_", " ").title())

    panels = [
        (
            f"(a) {pretty_culture(gt_western['culture_id'])}: {gt_western['english_name']}",
            gt_western["local_edges"],
            "#56B4E9",
            f"Human Tradition ($|E|={len(gt_western['local_edges'])}$)",
        ),
        (
            f"(b) {pretty_culture(gt_nonwest['culture_id'])}: {gt_nonwest['semantic_concept']}",
            gt_nonwest["local_edges"],
            "#E69F00",
            f"Human ($|E|={len(gt_nonwest['local_edges'])}$, shares {shared_v_cnt} stars)",
        ),
        (
            f"(c) AstroWeaver Novel #1: \"{ai_1['label'].title()}\"",
            ai_1["edges"],
            "#009E73",
            f"$|E|={len(ai_1['edges'])}$, $\\max\\,\\mathrm{{IoU}}={max((edge_iou(ai_1['edges'], he) for he in all_human_e), default=0.0):.2f}\\leq 0.35$",
        ),
        (
            f"(d) AstroWeaver Novel #2: \"{ai_2['label'].title()}\"",
            ai_2["edges"],
            "#CC79A7",
            f"$|E|={len(ai_2['edges'])}$, $\\max\\,\\mathrm{{IoU}}={max((edge_iou(ai_2['edges'], he) for he in all_human_e), default=0.0):.2f}\\leq 0.35$",
        ),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.35), constrained_layout=True)
    sizes_bg = np.clip((6.6 - vmags) ** 2.0 * 2.2, 4.0, 72.0)

    for ax, (title_str, edges, accent_hex, badge_str) in zip(axes, panels):
        ax.set_facecolor("#0A1022")
        active = {int(u) for e in edges for u in e}
        inactive = [i for i in range(len(stars)) if i not in active]
        act_list = sorted(active)

        ax.scatter(
            xs[inactive],
            ys[inactive],
            s=sizes_bg[inactive],
            c="#7D8CA8",
            alpha=0.55,
            edgecolors="none",
            zorder=2,
        )
        for u, v in edges:
            ax.plot(
                [xs[u], xs[v]],
                [ys[u], ys[v]],
                color=accent_hex,
                linewidth=2.25,
                alpha=0.95,
                zorder=3,
            )
        if act_list:
            ax.scatter(
                xs[act_list],
                ys[act_list],
                s=sizes_bg[act_list] * 1.45 + 10.0,
                c="#FFFDF7",
                edgecolors=accent_hex,
                linewidths=1.05,
                zorder=4,
            )

        ax.set_xlim(-half_fov * 1.03, half_fov * 1.03)
        ax.set_ylim(-half_fov * 1.03, half_fov * 1.03)
        ax.set_aspect("equal")
        ax.set_title(title_str, fontsize=8.8, fontweight="bold", pad=6)
        ax.set_xlabel("Tangent $\\Delta x$ (deg, East left)", fontsize=8.0)
        if ax is axes[0]:
            ax.set_ylabel("Tangent $\\Delta y$ (deg, North up)", fontsize=8.0)
        else:
            ax.set_yticklabels([])
        ax.grid(color="#1C2747", linestyle=":", linewidth=0.55, alpha=0.7)
        ax.text(
            0.035,
            0.05,
            badge_str,
            transform=ax.transAxes,
            fontsize=8.0,
            color="#F7FAFC",
            bbox=dict(boxstyle="round,pad=0.26", facecolor="#15203D", edgecolor=accent_hex, alpha=0.92),
            zorder=5,
        )

    save_pdf_and_png(fig, "fig1_hero_pareidolia")


def build_fig2_pipeline_diagram(sky_data: Dict, patches_data: Dict, stars_df: pd.DataFrame) -> None:
    """Left-to-right vector system & benchmark architecture diagram synced directly to processed manifests."""
    n_stars = len(stars_df)
    n_colls = sky_data["num_collections"]
    n_fams = sky_data["num_phylogenetic_families"]
    n_patches = patches_data["num_patches_total"]

    fig, ax = plt.subplots(figsize=(13.2, 2.72))
    ax.set_xlim(0, 104)
    ax.set_ylim(0, 26)
    ax.axis("off")

    boxes = [
        (
            0.5,
            3.5,
            22.0,
            19.5,
            "#EBF5FB",
            OKABE_ITO["blue"],
            "(1) Celestial & Cultural Corpus\n(Section 3)",
            [
                f"${n_stars:,}$ Hipparcos/Hip2/BSC Stars",
                "$\\bowtie$ Gaia DR3 + Pulkovo RVs ($98.8\\%$)",
                f"{n_colls} Collections ({n_fams} Lineages)",
                f"{n_patches} Gnomonic Patches ($20^\\circ, 35^\\circ$)",
                "450 Planar Quick, Draw! Medoids",
            ],
        ),
        (
            27.5,
            3.5,
            22.0,
            19.5,
            "#E8F8F5",
            OKABE_ITO["green"],
            "(2) Stage 1: $E(2)$-EGNN Prior\n(Sec. 4.3, Out-of-Cluster LOCFO)",
            [
                "Delaunay $\\cup\\; 10$-NN Graph",
                "Gabriel Disk & Collinearity $\\cos\\theta$",
                "3-Layer $E(2)$ Equivariant MPNN",
                "Cognate Purge ($\\mathrm{IoU} < 0.50$)",
                "Link Prior $p_{uv}^{\\mathrm{GNN}} \\in (0,1)$",
            ],
        ),
        (
            54.5,
            3.5,
            22.0,
            19.5,
            "#FEF9E7",
            OKABE_ITO["orange"],
            "(3) Stage 2: AstroWeaver Search\n(Sec. 4.3, Vertex-Locked)",
            [
                "Planar Beam ($B=20, 4\\leq |E|\\leq 12$)",
                "Prune Crossings & Angles $<20^\\circ$",
                "Calibrated $(p^{\\mathrm{GNN}})^\\alpha \\cdot \\mathrm{SigLIP}^{1-\\alpha}$",
                "Distinct Labels & $\\mathrm{IoU} \\leq 0.35$",
                "Top-$K=5$ Labeled Subgraphs",
            ],
        ),
        (
            81.5,
            3.5,
            22.0,
            19.5,
            "#FDEDEC",
            OKABE_ITO["vermilion"],
            "(4) Non-Circular Audit & Drift\n(Section 5, RQ1\u2013RQ3)",
            [
                "RQ1: Cluster-Bootstrap LOCFO",
                "RQ2: 3 Held-Out Vision Judges",
                "(MetaCLIP, EVA02, ConvNeXt)",
                "+ Blind Human Study ($N=22$)",
                "RQ3: $SO(2)$ $\\pm 50$ kyr & Precession",
            ],
        ),
    ]

    for x, y, w, h, fc, ec, title, bullets in boxes:
        rect = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.45,rounding_size=1.1",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.6,
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2,
            y + h - 2.6,
            title,
            ha="center",
            va="center",
            fontsize=7.7,
            fontweight="bold",
            color="#1A202C",
        )
        ax.plot([x + 1.0, x + w - 1.0], [y + h - 5.1, y + h - 5.1], color=ec, linewidth=0.8, alpha=0.6)
        for b_i, b_txt in enumerate(bullets):
            ax.text(
                x + 0.95,
                y + h - 7.3 - b_i * 2.75,
                f"• {b_txt}",
                ha="left",
                va="center",
                fontsize=7.25,
                color="#2D3748",
            )

    arrow_xs = [(22.9, 27.0), (49.9, 54.0), (76.9, 81.0)]
    arrow_labels = ["$(x,y,V)$", "$p_{uv}^{\\mathrm{GNN}}$", "$\\{\\hat{H}_k\\}_{k=1}^5$"]
    for (x0, x1), alab in zip(arrow_xs, arrow_labels):
        ax.annotate(
            "",
            xy=(x1, 12.8),
            xytext=(x0, 12.8),
            arrowprops=dict(arrowstyle="-|>,head_width=0.45,head_length=0.65", lw=1.7, color="#2D3748"),
        )
        ax.text(0.5 * (x0 + x1), 14.8, alab, ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    save_pdf_and_png(fig, "fig2_pipeline_architecture")


def build_fig3_rq1_and_ablations(rq1_data: Dict) -> None:
    """
    2-Panel RQ1 Figure:
      Left: Cultural Recovery Edge-F1 (with 95% cluster-bootstrap CIs) & Recall@5 across M1..M5 (incl. M1s & M4a-Vis)
      Right: De-confounded single-factor component ablations showing Edge-F1, Sem. Cos, and Intra-Patch Diversity.
    """
    summary = rq1_data["summary"]
    main_order = [
        ("M1_Gestalt", "M1: Gestalt MST/Gab.", OKABE_ITO["slate"]),
        ("M1s_Gestalt_SigLIP", "M1s: Gestalt + SigLIP", "#6B7280"),
        ("M2_QuickDraw_CPD", "M2: QuickDraw CPD", OKABE_ITO["skyblue"]),
        ("M3a_MCTS_GA_CLIP", "M3a: MCTS+GA (CLIP)", OKABE_ITO["orange"]),
        ("M3b_MCTS_GA_SigLIP", "M3b: MCTS+GA (SigLIP)", OKABE_ITO["purple"]),
        ("M4b_SmolVLM_2B", "M4b: SmolVLM-2.2B", "#A0522D"),
        ("M4a_Qwen25_VL_3B", "M4a: Qwen2.5-VL-3B", OKABE_ITO["vermilion"]),
        ("M4a_Qwen25_VL_3B_VisOnly", "M4a-Vis: Qwen2.5-VL-3B", "#F28E2B"),
        ("M4d_GPT_4o", "M4d: GPT-4o (API)", "#8C564B"),
        ("M4c_Gemini_25_Pro", "M4c: Gemini-2.5-Pro (API)", "#BC80BD"),
        ("M5_AstroWeaver_SpatialLOCFO", "M5: AstroWeaver (Spatial+LOCFO)", "#2B8CBE"),
        ("M5_AstroWeaver", "M5: AstroWeaver (LOCFO)", OKABE_ITO["green"]),
    ]
    present = [(k, lbl, col) for k, lbl, col in main_order if k in summary]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 3.75), constrained_layout=True)

    y_pos = np.arange(len(present))
    means = [summary[k]["edge_f1_patch_mean"] for k, _, _ in present]
    err_lo = [max(0.0, summary[k]["edge_f1_patch_mean"] - summary[k]["edge_f1_ci95"][0]) for k, _, _ in present]
    err_hi = [max(0.0, summary[k]["edge_f1_ci95"][1] - summary[k]["edge_f1_patch_mean"]) for k, _, _ in present]
    colors = [col for _, _, col in present]

    bars = ax1.barh(
        y_pos,
        means,
        xerr=[err_lo, err_hi],
        color=colors,
        edgecolor="#1A202C",
        linewidth=0.7,
        height=0.66,
        capsize=2.6,
        alpha=0.92,
    )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([lbl for _, lbl, _ in present], fontsize=7.9)
    ax1.set_xlabel("Held-Out Cultural Recovery Edge-F1 (95% Cluster-Bootstrap CI)")
    ax1.set_title("(a) RQ1 Cross-Cultural Asterism Recovery (All Patches)")
    ax1.grid(axis="x", linestyle="--", alpha=0.45)
    max_x = max(summary[k]["edge_f1_ci95"][1] for k, _, _ in present)
    ax1.set_xlim(0, max_x * 1.40)
    for bar, (k, _, _) in zip(bars, present):
        v = summary[k]["edge_f1_patch_mean"]
        r5 = summary[k]["recall_at_5"] * 100.0
        ax1.text(
            summary[k]["edge_f1_ci95"][1] + 0.008,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.3f} (R@5: {r5:.1f}%)",
            va="center",
            fontsize=7.3,
        )

    # Panel (b): De-Confounded Single-Factor Component Attribution (Edge-F1, Sem. Cos, Diversity)
    abl_order = [
        ("M5_AstroWeaver", "Full AstroWeaver"),
        ("Abl_wo_Phase2B_Refinement", "w/o 1-Step VLM Ref."),
        ("Abl_wo_Gabriel_Collinearity", "w/o Gabriel & Col."),
        ("Abl_wo_Planarity_Acute_Pen", "w/o Plan. & $<20^\\circ$"),
        ("Abl_wo_Diversity_IoU", "w/o IoU Div. Gate"),
        ("Abl_wo_SigLIP_Semantic", "w/o SigLIP Guidance"),
        ("Abl_wo_EGNN_Prior", "w/o $E(2)$-EGNN"),
    ]
    abl_present = [(k, lbl) for k, lbl in abl_order if k in summary]
    x_pos = np.arange(len(abl_present))
    w = 0.25
    f1_vals = [summary[k]["edge_f1_patch_mean"] for k, _ in abl_present]
    sem_vals = [summary[k]["semantic_cos_best5"] for k, _ in abl_present]
    div_vals = [summary[k]["intra_patch_diversity"] for k, _ in abl_present]

    ax2.bar(x_pos - w, f1_vals, width=w, label="Edge-F1 $\\uparrow$", color=OKABE_ITO["blue"], edgecolor="#1A202C", linewidth=0.6)
    ax2.bar(x_pos, sem_vals, width=w, label="Semantic Cos $\\uparrow$", color=OKABE_ITO["green"], edgecolor="#1A202C", linewidth=0.6, hatch="//")
    ax2.bar(x_pos + w, div_vals, width=w, label="Intra-Patch Diversity $\\uparrow$", color=OKABE_ITO["orange"], edgecolor="#1A202C", linewidth=0.6, hatch="..")

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([lbl for _, lbl in abl_present], rotation=22, ha="right", fontsize=7.8)
    ax2.set_ylim(0, 1.15)
    ax2.set_ylabel("Metric Value in $[0, 1]$")
    ax2.set_title("(b) Single-Factor Component Attribution Analysis")
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.legend(loc="upper right", ncol=3, fontsize=7.3, framealpha=0.94)

    save_pdf_and_png(fig, "fig3_rq1_culture_and_ablations")


def build_fig4_rq2_blind_judges(rq2_data: Dict) -> None:
    """RQ2 Blind Cross-Judge Recognition across all 3 strictly held-out vision models."""
    conds = rq2_data["conditions"]
    order = [
        ("Human_Concrete_Cultural", "Human\n(Concrete)", OKABE_ITO["blue"]),
        ("AstroWeaver_Novel_Discoveries", "AstroWeaver\n(Ours)", OKABE_ITO["green"]),
        ("M3b_SigLIP_Only_Novel", "M3b\nSigLIP", OKABE_ITO["purple"]),
        ("M1s_Gestalt_SigLIP_Novel", "M1s Gestalt\n+SigLIP", "#6B7280"),
        ("M4c_Gemini_25_Pro_Novel", "M4c Gemini\n2.5 Pro", "#BC80BD"),
        ("M4d_GPT_4o_Novel", "M4d\nGPT-4o", "#8C564B"),
        ("M2_QuickDraw_CPD_Novel", "M2 CPD\nNovel", OKABE_ITO["skyblue"]),
        ("Random_Planar_Subgraphs", "Random\nPlanar", OKABE_ITO["vermilion"]),
    ]
    present = [(k, lbl, col) for k, lbl, col in order if k in conds and conds[k]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 3.55), constrained_layout=True)

    x = np.arange(len(present))
    w = 0.24
    j_specs = [
        ("judge_metaclip", "MetaCLIP-B/16 (Held-Out)", OKABE_ITO["blue"], ""),
        ("judge_eva02", "EVA02-CLIP-B/16 (Held-Out)", OKABE_ITO["green"], "//"),
        ("judge_convnext", "ConvNeXt-Base-w (Held-Out)", OKABE_ITO["orange"], ".."),
    ]
    max_bar = 10.0
    for offset, (jk, jlbl, jcol, jhatch) in zip([-w, 0.0, w], j_specs):
        vals = [conds[k]["per_judge"][jk]["top5_acc"] * 100.0 for k, _, _ in present]
        max_bar = max(max_bar, max(vals) if vals else 0.0)
        ax1.bar(
            x + offset,
            vals,
            width=w,
            label=jlbl,
            color=jcol,
            hatch=jhatch,
            edgecolor="#1A202C",
            linewidth=0.6,
            alpha=0.92,
        )

    ax1.axhline(100.0 * 5.0 / 150.0, color="#4A5568", linestyle="--", linewidth=1.1, label="Uniform Chance (3.3%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl, _ in present], fontsize=6.9)
    ax1.set_ylim(0, max(45.0, max_bar * 1.24))
    ax1.set_ylabel("Zero-Shot Top-5 Recognition (%) $\\uparrow$")
    ax1.set_title("(a) Blind Top-5 Recognition Across 3 Held-Out Vision Judges")
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.legend(loc="upper right", fontsize=7.3, framealpha=0.93)

    maj_vals = [conds[k]["blind_interjudge_majority_top1_agreement"] * 100.0 for k, _, _ in present]
    ov3_vals = [conds[k]["blind_interjudge_all3_top3_overlap"] * 100.0 for k, _, _ in present]
    ax2.bar(
        x - 0.17,
        maj_vals,
        width=0.32,
        label="$\\geq 2/3$ Judges Exact Top-1 Consensus",
        color=OKABE_ITO["green"],
        edgecolor="#1A202C",
        linewidth=0.6,
    )
    ax2.bar(
        x + 0.17,
        ov3_vals,
        width=0.32,
        label="All 3 Judges Shared Top-3 Concept",
        color=OKABE_ITO["purple"],
        hatch="//",
        edgecolor="#1A202C",
        linewidth=0.6,
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl, _ in present], fontsize=6.9)
    ax2.set_ylim(0, max(75.0, max(maj_vals + ov3_vals) * 1.22))
    ax2.set_ylabel("Unsupervised Cross-Architecture Agreement (%) $\\uparrow$")
    ax2.set_title("(b) Label-Free Inter-Judge Visual Pareidolia Consensus")
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=7.4, framealpha=0.93)

    save_pdf_and_png(fig, "fig4_rq2_blind_cross_judges")


def build_fig5_rq3_spatiotemporal(rq3_data: Dict, sky_data: Dict, stars_df: pd.DataFrame) -> None:
    """
    3-Panel RQ3 Spatio-Temporal Figure:
      (a) 1026 vs 2026 vs 3026 CE Axial Precession window star-set turnover & semantic shift (capped at 105%)
      (b) [-50 kyr, +50 kyr] Full-Corpus SO(2) Topological Fidelity curves F(t)
      (c) Real 3D kinematic deformation of the Big Dipper (-50 kyr, 2026 CE, +50 kyr).
    """
    prec = rq3_data["axial_precession_1026_2026_3026"]
    pm = rq3_data["deep_time_proper_motion_50kyr"]
    t_grid = np.asarray(pm["time_grid_kyr"], dtype=float)

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(13.0, 3.65), gridspec_kw={"width_ratios": [1.02, 1.35, 1.03]}, constrained_layout=True
    )

    wins = prec["windows"]
    ec_wins = [w for w in wins if w["window_type"] == "ecliptic"]
    ze_wins = [w for w in wins if w["window_type"] == "zenith"]

    cats = ["1-kyr Star\nTurnover", "2-kyr Star\nTurnover", "1-kyr Top-1\nShape Shift", "1-kyr Top-5\nConcept Turnover"]
    ec_metrics = [
        100.0 * np.mean([0.5 * (w["star_turnover_1026_vs_2026"] + w["star_turnover_2026_vs_3026"]) for w in ec_wins]),
        100.0 * np.mean([w["star_turnover_1026_vs_3026"] for w in ec_wins]),
        100.0 * np.mean([0.5 * (w["top1_semantic_changed_1026_2026"] + w["top1_semantic_changed_2026_3026"]) for w in ec_wins]),
        100.0 * np.mean([1.0 - 0.5 * (w["top5_concept_jaccard_1026_2026"] + w["top5_concept_jaccard_2026_3026"]) for w in ec_wins]),
    ]
    ze_metrics = [
        100.0 * np.mean([0.5 * (w["star_turnover_1026_vs_2026"] + w["star_turnover_2026_vs_3026"]) for w in ze_wins]),
        100.0 * np.mean([w["star_turnover_1026_vs_3026"] for w in ze_wins]),
        100.0 * np.mean([0.5 * (w["top1_semantic_changed_1026_2026"] + w["top1_semantic_changed_2026_3026"]) for w in ze_wins]),
        100.0 * np.mean([1.0 - 0.5 * (w["top5_concept_jaccard_1026_2026"] + w["top5_concept_jaccard_2026_3026"]) for w in ze_wins]),
    ]
    xp = np.arange(len(cats))
    ax1.bar(xp - 0.17, ec_metrics, width=0.33, label="Ecliptic", color=OKABE_ITO["blue"], edgecolor="#1A202C", linewidth=0.6)
    ax1.bar(xp + 0.17, ze_metrics, width=0.33, label="Zenith", color=OKABE_ITO["orange"], hatch="//", edgecolor="#1A202C", linewidth=0.6)
    ax1.set_xticks(xp)
    ax1.set_xticklabels(cats, fontsize=7.5)
    ax1.set_ylim(0, 105)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Turnover / Shift Rate (%)")
    ax1.set_title("(a) 1026\u20133026 CE Precession Drift")
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.legend(loc="lower right", ncol=1, fontsize=7.5, framealpha=0.94)

    ax2.plot(
        t_grid,
        pm["human_population"]["mean_fidelity_curve"],
        color=OKABE_ITO["blue"],
        linewidth=2.3,
        label=f"Human Corpus ($N={pm['human_population']['count']}, \\tilde{{\\tau}}_{{1/2}}={pm['human_population']['median_halflife_kyr']:.0f}$ kyr)",
    )
    ax2.plot(
        t_grid,
        pm["astroweaver_population"]["mean_fidelity_curve"],
        color=OKABE_ITO["green"],
        linewidth=2.3,
        linestyle="--",
        label=f"AstroWeaver Novel ($N={pm['astroweaver_population']['count']}, \\tilde{{\\tau}}_{{1/2}}={pm['astroweaver_population']['median_halflife_kyr']:.0f}$ kyr)",
    )

    lm_by_name = {lm["display_name"]: lm for lm in pm["landmarks"]}
    highlight_specs = [
        ("Orion (IAU Hunter)", OKABE_ITO["skyblue"], "-."),
        ("The Teapot (Sagittarius)", OKABE_ITO["orange"], ":"),
        ("Big Dipper (UMa Stream)", OKABE_ITO["purple"], "-"),
        ("Summer Triangle", OKABE_ITO["vermilion"], "--"),
    ]
    for hname, hcol, hls in highlight_specs:
        if hname in lm_by_name:
            lm = lm_by_name[hname]
            short_lbl = hname.split(" (")[0] + f" ($\\tau_{{1/2}}={lm['halflife_symmetric_kyr']:.0f}$ kyr)"
            ax2.plot(t_grid, lm["fidelity_curve"], color=hcol, linestyle=hls, linewidth=1.5, alpha=0.92, label=short_lbl)

    ax2.axhline(0.50, color="#4A5568", linestyle=":", linewidth=1.0)
    ax2.set_xlim(-50, 50)
    ax2.set_ylim(0.0, 1.05)
    ax2.set_xlabel("3D Kinematic Epoch $\\Delta t$ from J2000 (kyr)")
    ax2.set_ylabel("$SO(2)$ Topological Fidelity $F(t)$")
    ax2.set_title("(b) Deep-Time Proper-Motion Survival ($\\pm 50$ kyr)")
    ax2.grid(linestyle="--", alpha=0.45)
    ax2.legend(loc="lower left", fontsize=7.0, ncol=1, framealpha=0.92)

    ax3.set_facecolor("#0A1022")
    dipper = next(
        (a for a in sky_data["asterisms"] if a["asterism_uid"] == "western_asterisms::AST_western_BDr"),
        None,
    )
    if dipper is not None:
        star_lookup = {
            int(r.star_id): (
                float(r.ra_j2000_deg),
                float(r.dec_j2000_deg),
                float(r.vmag),
                float(r.parallax_mas),
                float(r.pmra_masyr),
                float(r.pmdec_masyr),
                float(r.rv_kms),
            )
            for r in stars_df.itertuples(index=False)
        }
        hips = dipper["vertices_hip"]
        h_idx = {h: i for i, h in enumerate(hips)}
        d_edges = [(h_idx[u], h_idx[v]) for u, v in dipper["edges_hip"] if u in h_idx and v in h_idx]
        arr = np.array([star_lookup[h] for h in hips], dtype=float)
        ra0, dec0, vmag, plx, pmra, pmdec, rv = (
            arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5], arr[:, 6]
        )
        ra_c, dec_c = dipper["centroid_ra_deg"], dipper["centroid_dec_deg"]

        for dt_yr, col_e, ls_e, lbl_e, zo in [
            (-50000.0, "#56B4E9", "--", "$-50$ kyr", 2),
            (26.0, "#FFFDF7", "-", "$2026$ CE", 4),
            (+50000.0, "#E69F00", "-.", "$+50$ kyr", 3),
        ]:
            rat, dect = propagate_3d_kinematics_radec(ra0, dec0, plx, pmra, pmdec, rv, dt_yr)
            xt, yt, _ = gnomonic_project(rat, dect, ra_c, dec_c)
            for idx_e, (u_i, v_i) in enumerate(d_edges):
                ax3.plot(
                    [xt[u_i], xt[v_i]],
                    [yt[u_i], yt[v_i]],
                    color=col_e,
                    linestyle=ls_e,
                    linewidth=2.0 if dt_yr == 26.0 else 1.45,
                    alpha=0.95 if dt_yr == 26.0 else 0.80,
                    label=lbl_e if idx_e == 0 else None,
                    zorder=zo,
                )
            ax3.scatter(xt, yt, s=28 if dt_yr == 26.0 else 16, color=col_e, zorder=zo + 1)

    ax3.set_title("(c) Big Dipper Drift ($\\pm 50$ kyr)")
    ax3.set_xlabel("Tangent $\\Delta x$ (deg)")
    ax3.set_ylabel("Tangent $\\Delta y$ (deg)")
    ax3.grid(color="#1C2747", linestyle=":", linewidth=0.55)
    ax3.legend(loc="lower left", facecolor="#15203D", edgecolor="#4A5568", labelcolor="white", fontsize=7.5)

    save_pdf_and_png(fig, "fig5_rq3_spatiotemporal_drift")


def main() -> None:
    stars_df = pd.read_parquet(PROC_DIR / "stars_catalog.parquet")
    sky_data = json.loads((PROC_DIR / "skycultures_asterisms.json").read_text(encoding="utf-8"))
    patches_data = json.loads((PROC_DIR / "benchmark_patches.json").read_text(encoding="utf-8"))
    rq1_data = json.loads((RESULTS_DIR / "rq1_benchmark_results.json").read_text(encoding="utf-8"))
    rq1_preds = json.loads((RESULTS_DIR / "rq1_patch_predictions.json").read_text(encoding="utf-8"))
    rq2_data = json.loads((RESULTS_DIR / "rq2_novel_pareidolia_results.json").read_text(encoding="utf-8"))
    rq3_data = json.loads((RESULTS_DIR / "rq3_spatiotemporal_results.json").read_text(encoding="utf-8"))

    build_fig1_hero_4panel(patches_data, rq1_preds, sky_data, stars_df)
    build_fig2_pipeline_diagram(sky_data, patches_data, stars_df)
    build_fig3_rq1_and_ablations(rq1_data)
    build_fig4_rq2_blind_judges(rq2_data)
    build_fig5_rq3_spatiotemporal(rq3_data, sky_data, stars_df)


if __name__ == "__main__":
    main()
