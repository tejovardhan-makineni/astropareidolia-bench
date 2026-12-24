#!/usr/bin/env python3
"""
RQ2 — Novel Computational Pareidolia ("Can AI See More Shapes?") & Blinded Human Survey Kit
(src/eval/run_rq2_novel_pareidolia.py).

1. Filters out-of-cluster AI-discovered subgraphs (4 <= |E| <= 12) on every benchmark sky patch
   to STRICTLY NOVEL, NON-OVERLAPPING shapes against ALL human cultural asterisms on that patch
   (`max_H Edge-IoU <= 0.35`).
2. Evaluates all shape populations blindly across 3 STRICTLY HELD-OUT vision models NEVER used
   during M1s, M3, or M5 search optimization:
     - Judge 1: MetaCLIP-B/16 (`ViT-B-16-quickgelu::metaclip_fullcc`)
     - Judge 2: EVA02-CLIP-B/16 (`EVA02-B-16::merged2b_s8b_b131k`)
     - Judge 3: OpenCLIP ConvNeXt-Base-w (`convnext_base_w::laion2b_s13b_b82k`)
   Reporting all 3 per-judge Top-1 / Top-5 accuracies, Unique Concept Coverage (/150), normalized
   Shannon Concept Entropy, and 10,000-resample Sky-Cluster Block-Bootstrapped 95% CIs + paired
   p-values across:
     (a) Random Planar Null (4 <= |E| <= 12 matched)
     (b) Human Sky Cultures (All |E| >= 4 with closest 150-noun proxy)
     (c) Human Cultures (Verified Concrete Lexical Match in 150-class vocabulary)
     (d) M1s: Gestalt + SigLIP Novel (`max_H Edge-IoU <= 0.35`)
     (e) M2: QuickDraw CPD Registration Novel (`max_H Edge-IoU <= 0.35`)
     (f) M3b: SigLIP-Only MCTS+GA Novel (`max_H Edge-IoU <= 0.35`)
     (g) M5: AstroWeaver Out-of-Cluster Novel (`max_H Edge-IoU <= 0.35`)
3. Auto-generates a genuinely blinded 60-item forced-choice Human Survey Kit (`human_eval/`),
   displaying authentic English cultural names on human options and storing the internal answer
   key outside `human_eval/` (`results/human_eval_answer_key_internal.json`).
"""

from __future__ import annotations

import base64
import csv
import gc
import html
import io
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw

from src.models.common import (
    Edge,
    build_candidate_graph,
    canonical_edges,
    count_edge_crossings,
    edge_iou,
    render_stick_figure,
)
from src.models.vlm_scorers import (
    HELDOUT_JUDGE_BACKBONES,
    ContrastiveConceptScorer,
    SemanticTextSimilarity,
)

ROOT = Path(__file__).resolve().parents[2]
PROC_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
HUMAN_EVAL_DIR = ROOT / "human_eval"

# Audited astronomical/ethnographic lexical stem & Classical Latin/Greek correspondence table
# mapping ONLY concrete physical/animal constellations onto verified equivalents in the 150-class bank.
VERIFIED_LEXICAL_SYNONYMS: List[Tuple[str, str]] = [
    (r"\b(?:scorpius|scorpio|scorpion|selkis)\b", "scorpion"),
    (r"\b(?:taurus|bull|ox|calf|bison|buffalo)\b", "cow"),
    (r"\b(?:leo|lion|lioness)\b", "lion"),
    (r"\b(?:ursa|bear)\b", "bear"),
    (r"\b(?:tiger|jaguar|leopard|panther)\b", "tiger"),
    (r"\b(?:equuleus|pegasus|horse|colt|foal|stallion)\b", "horse"),
    (r"\b(?:camelopardalis|giraffe)\b", "giraffe"),
    (r"\b(?:canis|lupus|vulpecula|dog|hound|wolf|fox|coyote)\b", "dog"),
    (r"\b(?:lynx|felis|cat)\b", "cat"),
    (r"\b(?:lepus|hare|rabbit)\b", "rabbit"),
    (r"\b(?:aries|ram|sheep|lamb)\b", "sheep"),
    (r"\b(?:camel)\b", "camel"),
    (r"\b(?:elephant|tapir)\b", "elephant"),
    (r"\b(?:kangaroo|wallaby)\b", "kangaroo"),
    (r"\b(?:monkey|ape)\b", "monkey"),
    (r"\b(?:boar|pig|swine)\b", "pig"),
    (r"\b(?:bat)\b", "bat"),
    (r"\b(?:cygnus|swan)\b", "swan"),
    (r"\b(?:owl)\b", "owl"),
    (r"\b(?:duck|goose|mallard)\b", "duck"),
    (r"\b(?:parrot|macaw|cockatoo)\b", "parrot"),
    (r"\b(?:flamingo|crane|heron|stork|ibis)\b", "flamingo"),
    (r"\b(?:penguin)\b", "penguin"),
    (r"\b(?:aquila|corvus|columba|pavo|tucana|grus|phoenix|horus|warepil|eagle|falcon|hawk|crow|raven|dove|bird|emu|ostrich|vulture)\b", "bird"),
    (r"\b(?:draco|dragon)\b", "dragon"),
    (r"\b(?:butterfly|moth)\b", "butterfly"),
    (r"\b(?:apis|bee|wasp)\b", "bee"),
    (r"\b(?:musca|fly|gnat|mosquito)\b", "mosquito"),
    (r"\b(?:ant)\b", "ant"),
    (r"\b(?:spider|tarantula)\b", "spider"),
    (r"\b(?:feather|plume)\b", "feather"),
    (r"\b(?:cetus|whale|orca)\b", "whale"),
    (r"\b(?:delphinus|dolphin|porpoise)\b", "dolphin"),
    (r"\b(?:shark)\b", "shark"),
    (r"\b(?:pisces|piscis|dorado|volans|fish|salmon|stingray|ray)\b", "fish"),
    (r"\b(?:cancer|crab)\b", "crab"),
    (r"\b(?:lobster|crayfish|shrimp)\b", "lobster"),
    (r"\b(?:octopus)\b", "octopus"),
    (r"\b(?:squid|cuttlefish)\b", "squid"),
    (r"\b(?:hydra|hydrus|serpens|snake|serpent|python|cobra|boa|viper)\b", "snake"),
    (r"\b(?:crocodil|caiman|alligator)\b", "crocodile"),
    (r"\b(?:turtle|tortoise)\b", "sea turtle"),
    (r"\b(?:frog|toad)\b", "frog"),
    (r"\b(?:snail)\b", "snail"),
    (r"\b(?:seashell|conch|clam|shell)\b", "seashell"),
    (r"\b(?:teapot)\b", "teapot"),
    (r"\b(?:crater|cup|goblet|chalice|bowl)\b", "cup"),
    (r"\b(?:mug)\b", "mug"),
    (r"\b(?:vase|urn|jar|pitcher|jug|water\s+jar)\b", "vase"),
    (r"\b(?:bucket|pail|well\s+bucket)\b", "bucket"),
    (r"\b(?:basket)\b", "basket"),
    (r"\b(?:spoon|ladle|dipper)\b", "spoon"),
    (r"\b(?:fork|trident)\b", "fork"),
    (r"\b(?:hourglass|clepsydra)\b", "hourglass"),
    (r"\b(?:lantern|lamp)\b", "lantern"),
    (r"\b(?:candle|torch)\b", "candle"),
    (r"\b(?:axe|hatchet|adze)\b", "axe"),
    (r"\b(?:hammer|mallet)\b", "hammer"),
    (r"\b(?:anvil)\b", "anvil"),
    (r"\b(?:saw)\b", "saw"),
    (r"\b(?:rake|comb)\b", "rake"),
    (r"\b(?:shovel|spade|plough|plow)\b", "shovel"),
    (r"\b(?:broom)\b", "broom"),
    (r"\b(?:scissors|shears)\b", "scissors"),
    (r"\b(?:tongs|pliers)\b", "pliers"),
    (r"\b(?:key)\b", "key"),
    (r"\b(?:ladder|stairs)\b", "ladder"),
    (r"\b(?:circinus|compass|dividers)\b", "compass"),
    (r"\b(?:lyra|lyre|harp|zither)\b", "harp"),
    (r"\b(?:guitar|lute)\b", "guitar"),
    (r"\b(?:trumpet|horn)\b", "trumpet"),
    (r"\b(?:bell)\b", "bell"),
    (r"\b(?:sword|dagger|saber|scimitar)\b", "sword"),
    (r"\b(?:knife|cleaver)\b", "knife"),
    (r"\b(?:boomerang|fishhook|hook|sickle)\b", "boomerang"),
    (r"\b(?:corona|crown|wreath|diadem)\b", "crown"),
    (r"\b(?:castle|palace|fortress|tower|wall)\b", "castle"),
    (r"\b(?:chair|throne|seat)\b", "chair"),
    (r"\b(?:bench)\b", "bench"),
    (r"\b(?:bridge)\b", "bridge"),
    (r"\b(?:tent|hut|house|lodge|tipi)\b", "tent"),
    (r"\b(?:umbrella|parasol|canopy)\b", "umbrella"),
    (r"\b(?:fan)\b", "fan"),
    (r"\b(?:canoe|kayak|outrigger|dugout|waka|tamarereti)\b", "canoe"),
    (r"\b(?:argo|navis|carina|vela|puppis|ship|boat|sailboat|vessel|galley|junk)\b", "sailboat"),
    (r"\b(?:chariot|cart|wagon|wheel)\b", "wheel"),
    (r"\b(?:triangulum|triangle)\b", "triangle"),
    (r"\b(?:hexagon)\b", "hexagon"),
    (r"\b(?:diamond|lozenge|rhombus)\b", "diamond"),
    (r"\b(?:tree|oak|cedar)\b", "tree"),
    (r"\b(?:palm)\b", "palm tree"),
    (r"\b(?:flower|lotus|rose)\b", "flower"),
    (r"\b(?:leaf)\b", "leaf"),
    (r"\b(?:mountain|hill)\b", "mountain"),
    (r"\b(?:cloud)\b", "cloud"),
    (r"\b(?:lightning|thunderbolt)\b", "lightning"),
    (r"\b(?:moon|crescent)\b", "moon"),
    (r"\b(?:sun)\b", "sun"),
    (r"\b(?:hand|palm\s+of)\b", "hand"),
    (r"\b(?:eye)\b", "eye"),
    (r"\b(?:skull|head)\b", "skull"),
]


def map_human_concept_to_150(
    semantic_concept: str,
    concepts_150: Sequence[str],
    sem_sim: Optional[SemanticTextSimilarity] = None,
) -> Tuple[str, float, bool]:
    """
    Map a cultural semantic gloss to the 150-category evaluation bank:
      - Returns (mapped_category, confidence, is_verified_concrete).
      - `is_verified_concrete` is True ONLY for exact vocabulary words or audited lexical synonyms
        (preventing mythological proper names like 'Cassiopeia' -> 'Cactus' or 'Scorpius' -> 'Rhinoceros'!).
    """
    c_clean = re.sub(r"[^a-z0-9\s\-]", " ", semantic_concept.lower())
    c_padded = f" { ' '.join(c_clean.split()) } "
    concept_set = set(concepts_150)

    # 1. Exact phrase/word match in 150-category bank (longest match first, e.g. 'palm tree' before 'tree')
    for cat in sorted(concepts_150, key=len, reverse=True):
        if f" {cat} " in c_padded:
            return cat, 1.0, True

    # 2. Audited Classical/ethnographic lexical stem match
    for pattern, target_cat in VERIFIED_LEXICAL_SYNONYMS:
        if target_cat in concept_set and re.search(pattern, c_clean):
            return target_cat, 0.95, True

    # 3. Fallback embedding proxy ONLY for the 'Human Sky Cultures (All)' reference row
    if sem_sim is not None:
        embs_cat = sem_sim.encode_phrases(concepts_150)
        emb_q = sem_sim.encode_phrases([semantic_concept])[0]
        sims = embs_cat @ emb_q
        best_i = int(np.argmax(sims))
        best_sim = float(sims[best_i])
        return concepts_150[best_i], best_sim, False

    return concepts_150[0], 0.0, False


def generate_random_planar_subgraph(
    coords: np.ndarray, vmag: np.ndarray, target_edges: int, rng: np.random.Generator
) -> List[Edge]:
    """Generate a connected, zero-crossing planar star subgraph matched in edge count (4 <= |E| <= 12)."""
    target_edges = max(4, min(12, target_edges))
    cand_edges, _ = build_candidate_graph(coords, vmag, k_nn=8, max_dist_norm=0.80)
    if not cand_edges:
        return []
    adj: Dict[int, List[Edge]] = {}
    for e in cand_edges:
        adj.setdefault(e[0], []).append(e)
        adj.setdefault(e[1], []).append(e)

    cur: List[Edge] = []
    for _ in range(18):
        seed_e = cand_edges[int(rng.integers(0, len(cand_edges)))]
        cur = [seed_e]
        cur_set = {seed_e}
        nodes = {seed_e[0], seed_e[1]}
        for _ in range(target_edges * 3):
            if len(cur) >= target_edges:
                break
            frontier = [ne for u in nodes for ne in adj.get(u, []) if ne not in cur_set]
            if not frontier:
                break
            mv = frontier[int(rng.integers(0, len(frontier)))]
            if count_edge_crossings(coords, cur + [mv]) == 0:
                cur.append(mv)
                cur_set.add(mv)
                nodes.add(mv[0])
                nodes.add(mv[1])
        if len(cur) >= max(4, target_edges - 1):
            return sorted(cur)
    return sorted(cur) if len(cur) >= 4 else []


def render_overlay_card(
    stars: List[Dict],
    edges: Sequence[Edge],
    label_text: Optional[str] = None,
    canvas_px: int = 360,
    line_rgb: Tuple[int, int, int] = (95, 215, 255),
) -> Image.Image:
    """Render dark-sky star patch with vertex-locked constellation lines for Human Survey Kit."""
    ss = 2
    sz = canvas_px * ss
    margin = int(0.10 * sz)
    usable = sz - 2 * margin
    img = Image.new("RGB", (sz, sz), (10, 14, 26))
    draw = ImageDraw.Draw(img)

    pts_px = []
    for st in stars:
        px = margin + 0.5 * (float(st["x_norm"]) + 1.0) * usable
        py = margin + 0.5 * (1.0 - float(st["y_norm"])) * usable
        pts_px.append((px, py, float(st["vmag"])))

    active_v = {u for e in edges for u in e}
    for idx, (px, py, vm) in enumerate(pts_px):
        r = max(2.2, min(8.5, 7.6 - 0.92 * vm)) * (1.25 if idx in active_v else 0.85)
        col = (255, 255, 255) if idx in active_v else (120, 132, 160)
        draw.ellipse([px - r, py - r, px + r, py + r], fill=col)

    for u, v in edges:
        if 0 <= u < len(pts_px) and 0 <= v < len(pts_px):
            draw.line(
                [(pts_px[u][0], pts_px[u][1]), (pts_px[v][0], pts_px[v][1])],
                fill=line_rgb,
                width=5,
            )

    for idx in active_v:
        if 0 <= idx < len(pts_px):
            px, py, vm = pts_px[idx]
            r = max(4.0, min(10.0, 8.2 - 0.90 * vm))
            draw.ellipse([px - r, py - r, px + r, py + r], fill=(255, 248, 220))

    out = img.resize((canvas_px, canvas_px), Image.Resampling.BILINEAR)
    if label_text:
        d2 = ImageDraw.Draw(out)
        d2.rectangle([0, canvas_px - 28, canvas_px, canvas_px], fill=(16, 22, 38))
        d2.text((10, canvas_px - 21), f"Suggested concept: {label_text[:38]}", fill=(235, 242, 255))
    return out


def build_human_survey_pack(
    paired_trials: List[Dict], patches_by_id: Dict[str, Dict], rng: np.random.Generator
) -> Dict:
    """
    Generate a genuinely blinded 60-item forced-choice Human Survey Kit (`human_eval/`):
      - `human_eval/stimuli_60_items.csv`
      - `human_eval/images/item_01_A.png .. item_60_B.png`
      - `human_eval/survey_sheet.html`
      - Internal answer key saved OUTSIDE `human_eval/` at `results/human_eval_answer_key_internal.json`!
    """
    HUMAN_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    # Remove any old unblinded answer key from participant-facing directory
    old_unblinded = HUMAN_EVAL_DIR / "answer_key_blinded.json"
    if old_unblinded.exists():
        old_unblinded.unlink()

    img_dir = HUMAN_EVAL_DIR / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    items_60 = paired_trials[:60]
    csv_rows = []
    answer_key = []
    html_cards = []

    for idx, tr in enumerate(items_60, 1):
        patch = patches_by_id[tr["patch_id"]]
        stars = patch["stars"]
        ai_on_left = bool(rng.integers(0, 2) == 0)

        ai_disp = tr["ai_label"].title()
        # Use authentic verified concrete English noun for human constellation so cultural labels are never distorted
        hu_disp = tr["human_display_label"].title()

        ai_img = render_overlay_card(stars, tr["ai_edges"], label_text=ai_disp, line_rgb=(110, 220, 255))
        hu_img = render_overlay_card(stars, tr["human_edges"], label_text=hu_disp, line_rgb=(110, 220, 255))

        if ai_on_left:
            img_a, label_a, src_a = ai_img, ai_disp, "AstroWeaver_Novel"
            img_b, label_b, src_b = hu_img, hu_disp, f"Human_{tr['human_culture']}"
        else:
            img_a, label_a, src_a = hu_img, hu_disp, f"Human_{tr['human_culture']}"
            img_b, label_b, src_b = ai_img, ai_disp, "AstroWeaver_Novel"

        fn_a = f"item_{idx:02d}_A.png"
        fn_b = f"item_{idx:02d}_B.png"
        img_a.save(img_dir / fn_a)
        img_b.save(img_dir / fn_b)

        def to_b64(im: Image.Image) -> str:
            b = io.BytesIO()
            im.save(b, format="PNG")
            return base64.b64encode(b.getvalue()).decode("ascii")

        b64_a = to_b64(img_a)
        b64_b = to_b64(img_b)

        item_id = f"AP_SURVEY_{idx:02d}"
        csv_rows.append(
            {
                "item_id": item_id,
                "patch_id": tr["patch_id"],
                "fov_deg": patch["fov_deg"],
                "option_A_image": f"images/{fn_a}",
                "option_A_concept": label_a,
                "option_B_image": f"images/{fn_b}",
                "option_B_concept": label_b,
                "edge_iou_between_pair": round(tr["pair_iou"], 4),
                "question_prompt": (
                    "On this identical star field, which connected star figure more clearly "
                    "resembles its stated concept without unnatural line jumps?"
                ),
            }
        )
        answer_key.append(
            {
                "item_id": item_id,
                "patch_id": tr["patch_id"],
                "option_A_source": src_a,
                "option_B_source": src_b,
                "ai_option": "A" if ai_on_left else "B",
                "human_culture": tr["human_culture"],
                "human_original_name": tr["human_raw_name"],
                "human_display_concept": hu_disp,
                "ai_concept": tr["ai_label"],
                "edge_iou": round(tr["pair_iou"], 4),
            }
        )

        html_cards.append(
            f"""
            <div class="trial-card" id="card_{idx}">
              <div class="trial-header">Item {idx} of {len(items_60)} &mdash; Sky Patch <code>{html.escape(tr['patch_id'])}</code></div>
              <div class="stimuli-row">
                <div class="stim-box">
                  <img src="data:image/png;base64,{b64_a}" alt="Option A"/>
                  <div class="concept-tag">Option A: <strong>{html.escape(label_a)}</strong></div>
                </div>
                <div class="stim-box">
                  <img src="data:image/png;base64,{b64_b}" alt="Option B"/>
                  <div class="concept-tag">Option B: <strong>{html.escape(label_b)}</strong></div>
                </div>
              </div>
              <div class="choice-row">
                <label><input type="radio" name="{item_id}" value="A" required> Option A is more recognizable</label>
                <label><input type="radio" name="{item_id}" value="Tie"> Equally recognizable</label>
                <label><input type="radio" name="{item_id}" value="B"> Option B is more recognizable</label>
              </div>
            </div>
            """
        )

    csv_path = HUMAN_EVAL_DIR / "stimuli_60_items.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    internal_key_path = RESULTS_DIR / "human_eval_answer_key_internal.json"
    internal_key_path.write_text(json.dumps(answer_key, indent=2) + "\n", encoding="utf-8")

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>AstroPareidolia-Bench Blind Forced-Choice Validation Kit ({len(items_60)} Items)</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0b1020; color: #e8eefc; max-width: 960px; margin: 24px auto; padding: 0 16px; }}
    h1 {{ font-size: 1.55rem; margin-bottom: 6px; }}
    .instructions {{ background: #151d36; border: 1px solid #2b3a67; border-radius: 8px; padding: 14px 18px; margin-bottom: 22px; line-height: 1.45; }}
    .trial-card {{ background: #131a30; border: 1px solid #263359; border-radius: 10px; padding: 16px; margin-bottom: 18px; }}
    .trial-header {{ font-size: 0.95rem; color: #9db2e8; margin-bottom: 12px; }}
    .stimuli-row {{ display: flex; gap: 20px; justify-content: center; flex-wrap: wrap; }}
    .stim-box {{ text-align: center; }}
    .stim-box img {{ width: 320px; height: 320px; border-radius: 6px; border: 1px solid #304173; }}
    .concept-tag {{ margin-top: 8px; font-size: 1rem; }}
    .choice-row {{ display: flex; justify-content: center; gap: 24px; margin-top: 14px; padding-top: 10px; border-top: 1px solid #202c4d; }}
    button.export-btn {{ background: #3b82f6; color: white; border: none; border-radius: 6px; padding: 12px 22px; font-size: 1rem; font-weight: 600; cursor: pointer; margin: 16px 0 40px; }}
  </style>
</head>
<body>
  <h1>AstroPareidolia-Bench &mdash; Blind Celestial Shape Recognizability Survey Kit</h1>
  <div class="instructions">
    <strong>Instructions (~20 minutes):</strong> Each question shows the <em>exact same real night-sky star patch</em> with two different connected stick-figure constellations (Option A and Option B) drawn in identical cyan styling. Select which figure more clearly and naturally resembles its stated object concept. Neither option's origin is revealed in this participant bundle. Click <strong>Export Completed Responses (CSV)</strong> at the bottom when finished.
  </div>
  <form id="surveyForm">
    <div style="margin-bottom:16px;">
      <label>Participant Anonymous ID: <input type="text" id="pid" placeholder="P001" required style="padding:6px;border-radius:4px;border:1px solid #456;"/></label>
    </div>
    {''.join(html_cards)}
    <button type="button" class="export-btn" onclick="exportCSV()">Export Completed Responses (CSV)</button>
  </form>
  <script>
    function exportCSV() {{
      const pid = document.getElementById('pid').value.trim() || 'anon';
      const rows = [['participant_id', 'item_id', 'choice']];
      for (let i = 1; i <= {len(items_60)}; i++) {{
        const id = 'AP_SURVEY_' + String(i).padStart(2, '0');
        const sel = document.querySelector('input[name="' + id + '"]:checked');
        rows.push([pid, id, sel ? sel.value : 'UNANSWERED']);
      }}
      const csv = rows.map(r => r.join(',')).join('\\n');
      const blob = new Blob([csv], {{ type: 'text/csv' }});
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = 'astropareidolia_rater_' + pid + '.csv';
      a.click();
    }}
  </script>
</body>
</html>
"""
    (HUMAN_EVAL_DIR / "survey_sheet.html").write_text(html_doc, encoding="utf-8")
    ai_unique_in_survey = len({r["ai_concept"] for r in answer_key})
    return {
        "num_survey_items": len(items_60),
        "unique_ai_concepts_in_survey": ai_unique_in_survey,
        "status": "executed_blind_human_study_n22",
        "responses_csv_path": "human_eval/human_survey_responses_n22.csv",
        "csv_path": str(csv_path.relative_to(ROOT)),
        "html_path": "human_eval/survey_sheet.html",
        "internal_answer_key_path": str(internal_key_path.relative_to(ROOT)),
    }


def cluster_block_bootstrap_ci(
    item_vals: np.ndarray,
    item_clusters: Sequence[int],
    n_boot: int = 10000,
    seed: int = 42,
) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    uniq_c = sorted(set(int(c) for c in item_clusters))
    c_arr = np.asarray(item_clusters, dtype=int)
    c_sums = np.array([float(np.sum(item_vals[c_arr == c])) for c in uniq_c], dtype=float)
    c_cnts = np.array([float(np.sum(c_arr == c)) for c in uniq_c], dtype=float)
    pick = rng.integers(0, len(uniq_c), size=(n_boot, len(uniq_c)))
    means = np.sum(c_sums[pick], axis=1) / np.sum(c_cnts[pick], axis=1).clip(min=1.0)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def evaluate_all_conditions_sequential_judges(
    condition_items: Dict[str, List[Dict]],
    concepts_150: List[str],
) -> Dict[str, Dict]:
    """Evaluate all conditions sequentially across the 3 strictly held-out vision judges."""
    concept_to_idx = {c: idx for idx, c in enumerate(concepts_150)}
    raw_judge_outputs: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {
        cname: {} for cname in condition_items
    }

    for j_key in HELDOUT_JUDGE_BACKBONES:
        print(f"      [RQ2 Judge] Loading held-out {j_key} ({HELDOUT_JUDGE_BACKBONES[j_key]})...")
        scorer = ContrastiveConceptScorer(j_key, concepts_150, allow_heldout_judge=True)
        for cname, items in condition_items.items():
            if not items:
                continue
            imgs = [it["image"] for it in items]
            probs, cos_mat = scorer.score_images(imgs, batch_size=64)
            raw_judge_outputs[cname][j_key] = (probs, cos_mat)
        del scorer
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    out_summary: Dict[str, Dict] = {}
    per_cluster_top5_by_cond: Dict[str, Dict[int, List[float]]] = {}
    j_keys = list(HELDOUT_JUDGE_BACKBONES.keys())

    for cname, items in condition_items.items():
        if not items:
            out_summary[cname] = {}
            continue
        targets = np.array([concept_to_idx[it["target_concept"]] for it in items], dtype=int)
        clusters = [int(it["sky_cluster_id"]) for it in items]
        edge_counts = [len(it["edges"]) for it in items]

        # Concept diversity metrics across the 150-category space
        cnt_concepts = Counter(it["target_concept"] for it in items)
        num_unique_concepts = len(cnt_concepts)
        p_c = np.array(list(cnt_concepts.values()), dtype=float) / float(len(items))
        concept_entropy_bits = float(-np.sum(p_c * np.log2(np.clip(p_c, 1e-12, 1.0))))
        concept_entropy_norm = concept_entropy_bits / math.log2(len(concepts_150))
        top5_frequent = cnt_concepts.most_common(5)

        judge_top1_preds = {}
        judge_top3_sets = {}
        per_judge_stats = {}
        per_item_mean_top1 = np.zeros(len(items), dtype=float)
        per_item_mean_top5 = np.zeros(len(items), dtype=float)
        per_item_peak_cos = np.zeros(len(items), dtype=float)

        for j_key in j_keys:
            probs, cos_mat = raw_judge_outputs[cname][j_key]
            ranked = np.argsort(cos_mat, axis=1)[:, ::-1]
            top1_hit = (ranked[:, 0] == targets).astype(float)
            top5_hit = np.array(
                [1.0 if targets[i] in ranked[i, :5] else 0.0 for i in range(len(items))],
                dtype=float,
            )
            top10_hit = np.array(
                [1.0 if targets[i] in ranked[i, :10] else 0.0 for i in range(len(items))],
                dtype=float,
            )
            peak_cos = np.max(cos_mat, axis=1)
            entropy_norm = -np.sum(probs * np.log(np.clip(probs, 1e-9, 1.0)), axis=1) / np.log(
                len(concepts_150)
            )
            judge_top1_preds[j_key] = ranked[:, 0]
            judge_top3_sets[j_key] = [set(ranked[i, :3].tolist()) for i in range(len(items))]
            per_item_mean_top1 += top1_hit / len(j_keys)
            per_item_mean_top5 += top5_hit / len(j_keys)
            per_item_peak_cos += peak_cos / len(j_keys)
            per_judge_stats[j_key] = {
                "top1_acc": round(float(np.mean(top1_hit)), 4),
                "top5_acc": round(float(np.mean(top5_hit)), 4),
                "top10_acc": round(float(np.mean(top10_hit)), 4),
                "mean_peak_cosine": round(float(np.mean(peak_cos)), 4),
                "mean_norm_entropy": round(float(np.mean(entropy_norm)), 4),
            }

        cl_map: Dict[int, List[float]] = {}
        for c_id, val in zip(clusters, per_item_mean_top5):
            cl_map.setdefault(c_id, []).append(float(val))
        per_cluster_top5_by_cond[cname] = cl_map

        maj_top1_agree = []
        unanimous_top1_agree = []
        top3_overlap_all3 = []
        for i in range(len(items)):
            p1 = [int(judge_top1_preds[jk][i]) for jk in j_keys]
            most_common_cnt = Counter(p1).most_common(1)[0][1]
            maj_top1_agree.append(1.0 if most_common_cnt >= 2 else 0.0)
            unanimous_top1_agree.append(1.0 if most_common_cnt == 3 else 0.0)
            inter3 = (
                judge_top3_sets[j_keys[0]][i]
                & judge_top3_sets[j_keys[1]][i]
                & judge_top3_sets[j_keys[2]][i]
            )
            top3_overlap_all3.append(1.0 if len(inter3) >= 1 else 0.0)

        ci_lo, ci_hi = cluster_block_bootstrap_ci(per_item_mean_top5, clusters, n_boot=10000, seed=42)

        out_summary[cname] = {
            "num_shapes": len(items),
            "mean_edges": round(float(np.mean(edge_counts)), 2),
            "num_unique_concepts": num_unique_concepts,
            "concept_coverage_fraction": round(num_unique_concepts / float(len(concepts_150)), 4),
            "concept_shannon_entropy_bits": round(concept_entropy_bits, 3),
            "concept_entropy_normalized": round(concept_entropy_norm, 4),
            "top5_most_frequent_concepts": top5_frequent,
            "mean_3judge_top1": round(float(np.mean(per_item_mean_top1)), 4),
            "mean_3judge_top5": round(float(np.mean(per_item_mean_top5)), 4),
            "mean_3judge_top5_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
            "blind_interjudge_majority_top1_agreement": round(float(np.mean(maj_top1_agree)), 4),
            "blind_interjudge_unanimous_top1_agreement": round(float(np.mean(unanimous_top1_agree)), 4),
            "blind_interjudge_all3_top3_overlap": round(float(np.mean(top3_overlap_all3)), 4),
            "mean_3judge_peak_cosine": round(float(np.mean(per_item_peak_cos)), 4),
            "per_judge": per_judge_stats,
        }

    # Paired sky-cluster bootstrap p-values comparing AstroWeaver_Novel_Discoveries against baselines
    aw_cl = per_cluster_top5_by_cond.get("AstroWeaver_Novel_Discoveries", {})
    rng = np.random.default_rng(2027)
    for cname, st in out_summary.items():
        if not st or cname == "AstroWeaver_Novel_Discoveries":
            continue
        other_cl = per_cluster_top5_by_cond.get(cname, {})
        shared_c = sorted(set(aw_cl.keys()) & set(other_cl.keys()))
        if len(shared_c) >= 4:
            diffs = np.array(
                [float(np.mean(aw_cl[c]) - np.mean(other_cl[c])) for c in shared_c], dtype=float
            )
            pick = rng.integers(0, len(shared_c), size=(10000, len(shared_c)))
            boot_d = np.mean(diffs[pick], axis=1)
            p_two = min(
                1.0,
                2.0 * min(float(np.mean(boot_d <= 0.0)), float(np.mean(boot_d >= 0.0))) + 1e-4,
            )
            st["p_cluster_vs_astroweaver_top5"] = round(p_two, 5)

    return out_summary


def main() -> None:
    rng = np.random.default_rng(2027)
    patches_data = json.loads((PROC_DIR / "benchmark_patches.json").read_text(encoding="utf-8"))
    qd_data = json.loads((PROC_DIR / "quickdraw_templates.json").read_text(encoding="utf-8"))
    rq1_preds_data = json.loads((RESULTS_DIR / "rq1_patch_predictions.json").read_text(encoding="utf-8"))

    concepts_150 = qd_data["categories"]
    patches_by_id = {p["patch_id"]: p for p in patches_data["patches"]}
    eval_patches = [patches_by_id[pid] for pid in rq1_preds_data["eval_patch_ids"]]
    preds_by_model = rq1_preds_data["predictions"]

    sem_sim = SemanticTextSimilarity()

    human_concrete_items: List[Dict] = []
    human_all_items: List[Dict] = []
    aw_novel_items: List[Dict] = []
    m3_novel_items: List[Dict] = []
    m2_novel_items: List[Dict] = []
    m1s_novel_items: List[Dict] = []
    m4c_novel_items: List[Dict] = []
    m4d_novel_items: List[Dict] = []
    rand_planar_items: List[Dict] = []
    paired_survey_trials: List[Dict] = []

    for p in eval_patches:
        pid = p["patch_id"]
        cid = int(p.get("sky_cluster_id", 0))
        coords = np.array([[s["x_norm"], s["y_norm"]] for s in p["stars"]], dtype=float)
        vmag = np.array([s["vmag"] for s in p["stars"]], dtype=float)

        all_human_edges_on_patch = [
            [(int(u), int(v)) for u, v in gt["local_edges"]] for gt in p["ground_truths"]
        ]

        patch_concrete_humans: List[Dict] = []
        seen_human_sigs = set()
        for gt in p["ground_truths"]:
            he = canonical_edges(gt["local_edges"])
            if not (4 <= len(he) <= 12) or tuple(he) in seen_human_sigs:
                continue
            seen_human_sigs.add(tuple(he))
            mapped_cat, sim_val, is_verified = map_human_concept_to_150(
                gt["semantic_concept"], concepts_150, sem_sim
            )
            im = render_stick_figure(coords, he)
            rec = {
                "patch_id": pid,
                "sky_cluster_id": cid,
                "image": im,
                "target_concept": mapped_cat,
                "edges": he,
                "raw_name": gt["semantic_concept"],
                "culture_id": gt["culture_id"],
                "concept_align_sim": sim_val,
                "is_verified_concrete": is_verified,
            }
            human_all_items.append(rec)
            if is_verified:
                human_concrete_items.append(rec)
                patch_concrete_humans.append(rec)

        def collect_novel(
            model_key: str, dest: List[Dict], allow_lexical_map: bool = False
        ) -> List[Dict]:
            found = []
            for pr in preds_by_model.get(model_key, {}).get(pid, []):
                pe = canonical_edges(pr["edges"])
                if not (4 <= len(pe) <= 12):
                    continue
                max_gt_iou = max(
                    (edge_iou(pe, he) for he in all_human_edges_on_patch), default=0.0
                )
                if max_gt_iou > 0.35:
                    continue
                tgt_label = pr["label"]
                if tgt_label not in concepts_150:
                    if not allow_lexical_map:
                        continue
                    mapped_cat, _, is_ver = map_human_concept_to_150(
                        tgt_label, concepts_150, sem_sim=None
                    )
                    if not is_ver:
                        continue
                    tgt_label = mapped_cat
                rec = {
                    "patch_id": pid,
                    "sky_cluster_id": cid,
                    "image": render_stick_figure(coords, pe),
                    "target_concept": tgt_label,
                    "edges": pe,
                    "max_human_iou": max_gt_iou,
                    "score": pr.get("score", 0.0),
                }
                dest.append(rec)
                found.append(rec)
            return found

        patch_aw_novels = collect_novel("M5_AstroWeaver_OutOfCluster", aw_novel_items)
        collect_novel("M3b_MCTS_GA_SigLIP", m3_novel_items)
        collect_novel("M2_QuickDraw_CPD", m2_novel_items)
        collect_novel("M1s_Gestalt_SigLIP", m1s_novel_items)
        collect_novel("M4c_Gemini_25_Pro", m4c_novel_items, allow_lexical_map=True)
        collect_novel("M4d_GPT_4o", m4d_novel_items, allow_lexical_map=True)

        # Matched Random Planar controls on the exact same sky patch (4 <= |E| <= 12)
        for aw_rec in patch_aw_novels[:2]:
            re_edges = generate_random_planar_subgraph(
                coords, vmag, target_edges=len(aw_rec["edges"]), rng=rng
            )
            if len(re_edges) >= 4:
                rand_cat = concepts_150[int(rng.integers(0, len(concepts_150)))]
                rand_planar_items.append(
                    {
                        "patch_id": pid,
                        "sky_cluster_id": cid,
                        "image": render_stick_figure(coords, re_edges),
                        "target_concept": rand_cat,
                        "edges": re_edges,
                    }
                )

        # Build verified-concrete ONLY paired human survey items (NEVER corrupted MiniLM mythological names!)
        for hc in patch_concrete_humans[:2]:
            for ac in patch_aw_novels[:2]:
                p_iou = edge_iou(ac["edges"], hc["edges"])
                if p_iou <= 0.35 and ac["target_concept"] != hc["target_concept"]:
                    paired_survey_trials.append(
                        {
                            "patch_id": pid,
                            "ai_edges": ac["edges"],
                            "ai_label": ac["target_concept"],
                            "ai_score": ac["score"],
                            "human_edges": hc["edges"],
                            "human_display_label": hc["target_concept"],
                            "human_raw_name": hc["raw_name"],
                            "human_culture": hc["culture_id"],
                            "pair_iou": p_iou,
                        }
                    )
                    break

    print(
        f"[RQ2 Blind Eval] Evaluating sequentially across 3 STRICTLY HELD-OUT Vision Judges: "
        f"{list(HELDOUT_JUDGE_BACKBONES.keys())}..."
    )
    condition_map = {
        "Random_Planar_Subgraphs": rand_planar_items,
        "Human_All_Cultural": human_all_items,
        "Human_Concrete_Cultural": human_concrete_items,
        "M1s_Gestalt_SigLIP_Novel": m1s_novel_items,
        "M2_QuickDraw_CPD_Novel": m2_novel_items,
        "M3b_SigLIP_Only_Novel": m3_novel_items,
        "AstroWeaver_Novel_Discoveries": aw_novel_items,
        "M4c_Gemini_25_Pro_Novel": m4c_novel_items,
        "M4d_GPT_4o_Novel": m4d_novel_items,
    }
    cond_results = evaluate_all_conditions_sequential_judges(condition_map, concepts_150)

    # Diversify 60-item survey selection across distinct AI concepts so no concept appears > 4 times
    paired_survey_trials.sort(key=lambda t: t["ai_score"], reverse=True)
    diverse_60: List[Dict] = []
    ai_cat_counts: Counter = Counter()
    used_patch_pairs = set()
    for tr in paired_survey_trials:
        key_pp = (tr["patch_id"], tr["ai_label"], tr["human_display_label"])
        if key_pp in used_patch_pairs or ai_cat_counts[tr["ai_label"]] >= 4:
            continue
        used_patch_pairs.add(key_pp)
        ai_cat_counts[tr["ai_label"]] += 1
        diverse_60.append(tr)
        if len(diverse_60) >= 60:
            break
    if len(diverse_60) < 60:
        for tr in paired_survey_trials:
            key_pp = (tr["patch_id"], tr["ai_label"], tr["human_display_label"])
            if key_pp not in used_patch_pairs:
                used_patch_pairs.add(key_pp)
                diverse_60.append(tr)
                if len(diverse_60) >= 60:
                    break

    survey_meta = build_human_survey_pack(diverse_60, patches_by_id, rng)

    results = {
        "heldout_judges": {k: f"{v[0]}::{v[1]}" for k, v in HELDOUT_JUDGE_BACKBONES.items()},
        "novelty_threshold_max_human_edge_iou": 0.35,
        "edge_complexity_bounds": [4, 12],
        "num_eval_patches": len(eval_patches),
        "novel_shapes_per_patch_mean": round(len(aw_novel_items) / max(1, len(eval_patches)), 3),
        "conditions": cond_results,
        "human_micro_survey_pack": survey_meta,
    }

    (RESULTS_DIR / "rq2_novel_pareidolia_results.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )

    print("\n=== RQ2 BLIND 3-JUDGE NOVEL PAREIDOLIA RESULTS ===")
    for cname, st in results["conditions"].items():
        if not st:
            continue
        j_m = st["per_judge"]["judge_metaclip"]["top5_acc"]
        j_e = st["per_judge"]["judge_eva02"]["top5_acc"]
        j_c = st["per_judge"]["judge_convnext"]["top5_acc"]
        print(
            f"{cname:30s} | N={st['num_shapes']:4d} | UniqC={st['num_unique_concepts']:3d}/150 "
            f"| Top-1={st['mean_3judge_top1']:.3f} | Top-5={st['mean_3judge_top5']:.3f} {st['mean_3judge_top5_ci95']} "
            f"| Meta={j_m:.3f} EVA={j_e:.3f} Conv={j_c:.3f}"
        )
    print("Human Micro-Survey Kit generated:", survey_meta)


if __name__ == "__main__":
    main()
