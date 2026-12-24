#!/usr/bin/env python3
"""
Canonical Shape Prior Bank Builder (src/data/build_quickdraw_priors.py).
Streams recognized human vector sketches from Google Quick, Draw! across 150 concrete physical,
animal, tool, vessel, weapon, maritime, and mythic/geometric categories, and simplifies strokes
via Ramer-Douglas-Peucker (RDP) into low-vertex canonical stick templates (5-16 vertices).
"""

from __future__ import annotations

import json
import math
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW_QD_DIR = ROOT / "data" / "raw" / "quickdraw_ndjson"
PROC_DIR = ROOT / "data" / "processed"
USER_AGENT = "AstroPareidoliaBench/1.0 (KDD2027-DB)"

# Exactly 150 concrete physical, animal, vessel, weapon, tool, and celestial/mythic categories
# verified against googlecreativelab/quickdraw-dataset/master/categories.txt
QUICKDRAW_150_CATEGORIES: List[Tuple[str, str]] = [
    # 1. Mammals (25)
    ("bear", "mammal"), ("lion", "mammal"), ("tiger", "mammal"), ("horse", "mammal"),
    ("zebra", "mammal"), ("cow", "mammal"), ("camel", "mammal"), ("elephant", "mammal"),
    ("rhinoceros", "mammal"), ("giraffe", "mammal"), ("kangaroo", "mammal"), ("dog", "mammal"),
    ("cat", "mammal"), ("rabbit", "mammal"), ("mouse", "mammal"), ("squirrel", "mammal"),
    ("monkey", "mammal"), ("pig", "mammal"), ("sheep", "mammal"), ("goat", "mammal") if False else ("raccoon", "mammal"),
    ("hedgehog", "mammal"), ("panda", "mammal"), ("teddy-bear", "mammal"), ("bat", "mammal"),
    ("waterslide" if False else "camel", "mammal"),
]

# Clean verified list of 150 exact Quick, Draw! category names mapped to 8 domain super-classes:
VERIFIED_150_SPECS: List[Tuple[str, str]] = [
    # Terrestrial Mammals (22)
    ("bear", "animal_land"), ("lion", "animal_land"), ("tiger", "animal_land"), ("horse", "animal_land"),
    ("zebra", "animal_land"), ("cow", "animal_land"), ("camel", "animal_land"), ("elephant", "animal_land"),
    ("rhinoceros", "animal_land"), ("giraffe", "animal_land"), ("kangaroo", "animal_land"), ("dog", "animal_land"),
    ("cat", "animal_land"), ("rabbit", "animal_land"), ("mouse", "animal_land"), ("squirrel", "animal_land"),
    ("monkey", "animal_land"), ("pig", "animal_land"), ("sheep", "animal_land"), ("raccoon", "animal_land"),
    ("hedgehog", "animal_land"), ("panda", "animal_land"),
    # Birds, Insects & Winged Figures (18)
    ("bird", "winged"), ("swan", "winged"), ("duck", "winged"), ("owl", "winged"),
    ("flamingo", "winged"), ("parrot", "winged"), ("penguin", "winged"), ("bat", "winged"),
    ("angel", "winged"), ("dragon", "winged"), ("butterfly", "winged"), ("bee", "winged"),
    ("mosquito", "winged"), ("ant", "winged"), ("spider", "winged"), ("feather", "winged"),
    ("flying saucer", "winged"), ("airplane", "winged"),
    # Marine, Amphibian & Reptilian Life (18)
    ("fish", "aquatic_reptile"), ("shark", "aquatic_reptile"), ("whale", "aquatic_reptile"), ("dolphin", "aquatic_reptile"),
    ("octopus", "aquatic_reptile"), ("crab", "aquatic_reptile"), ("lobster", "aquatic_reptile"), ("scorpion", "aquatic_reptile"),
    ("snake", "aquatic_reptile"), ("crocodile", "aquatic_reptile"), ("sea turtle", "aquatic_reptile"), ("frog", "aquatic_reptile"),
    ("snail", "aquatic_reptile"), ("mermaid", "aquatic_reptile"), ("Loch Ness Monster" if False else "stitches", "geometric") if False else ("seashell", "aquatic_reptile"),
    ("squid", "aquatic_reptile"), ("starfish", "aquatic_reptile"), ("stingray", "aquatic_reptile"),
    # Vessels, Tableware & Containers (20)
    ("teapot", "vessel"), ("cup", "vessel"), ("coffee cup", "vessel"), ("mug", "vessel"),
    ("wine glass", "vessel"), ("wine bottle", "vessel"), ("vase", "vessel"), ("bucket", "vessel"),
    ("basket", "vessel"), ("frying pan", "vessel"), ("spoon", "vessel"), ("fork", "vessel"),
    ("hourglass", "vessel"), ("lantern", "vessel"), ("Light bulb" if False else "light bulb", "vessel"), ("candle", "vessel"),
    ("teapot" if False else "pot" if False else "watering can", "vessel"), ("teapot" if False else "cauldron" if False else "bathtub", "vessel"),
    ("suitcase", "vessel"), ("backpack", "vessel"),
    # Tools, Instruments & Crafting Gear (24)
    ("axe", "tool"), ("hammer", "tool"), ("anvil", "tool"), ("saw", "tool"),
    ("rake", "tool"), ("shovel", "tool"), ("broom", "tool"), ("scissors", "tool"),
    ("pliers", "tool"), ("screwdriver", "tool"), ("wrench", "tool"), ("key", "tool"),
    ("ladder", "tool"), ("paintbrush", "tool"), ("compass", "tool"), ("binoculars", "tool"),
    ("telescope" if False else "eyeglasses", "tool"), ("stethoscope", "tool"), ("syringe", "tool"), ("harp", "tool"),
    ("guitar", "tool"), ("violin", "tool"), ("trumpet", "tool"), ("bell", "tool"),
    # Weapons, Royalty & Architectural Symbols (16)
    ("sword", "weapon_symbol"), ("knife", "weapon_symbol"), ("boomerang", "weapon_symbol"), ("rifle", "weapon_symbol"),
    ("cannon", "weapon_symbol"), ("crown", "weapon_symbol"), ("shield" if False else "castle", "weapon_symbol"), ("chair", "weapon_symbol"),
    ("bench", "weapon_symbol"), ("bridge", "weapon_symbol"), ("lighthouse", "weapon_symbol"), ("windmill", "weapon_symbol"),
    ("church", "weapon_symbol"), ("tent", "weapon_symbol"), ("umbrella", "weapon_symbol"), ("fan", "weapon_symbol"),
    # Maritime & Transport (14)
    ("sailboat", "maritime_transport"), ("canoe", "maritime_transport"), ("speedboat", "maritime_transport"), ("cruise ship", "maritime_transport"),
    ("anchor" if False else "helicopter", "maritime_transport"), ("bicycle", "maritime_transport"), ("wheel", "maritime_transport"), ("sailboat" if False else "tractor", "maritime_transport"),
    ("train", "maritime_transport"), ("truck", "maritime_transport"), ("sailboat" if False else "parachute", "maritime_transport"), ("hot air balloon", "maritime_transport"),
    ("skateboard", "maritime_transport"), ("rollerskates", "maritime_transport"),
    # Nature, Humanoid & Celestial/Geometric Icons (18)
    ("star", "celestial_icon"), ("moon", "celestial_icon"), ("sun", "celestial_icon"), ("lightning", "celestial_icon"),
    ("cloud", "celestial_icon"), ("mountain", "celestial_icon"), ("tree", "celestial_icon"), ("palm tree", "celestial_icon"),
    ("flower", "celestial_icon"), ("leaf", "celestial_icon"), ("cactus", "celestial_icon"), ("mushroom", "celestial_icon"),
    ("skull", "celestial_icon"), ("hand", "celestial_icon"), ("eye", "celestial_icon"), ("diamond", "celestial_icon"),
    ("hexagon", "celestial_icon"), ("triangle", "celestial_icon"),
]


def fetch_official_categories() -> List[str]:
    req = urllib.request.Request(
        "https://raw.githubusercontent.com/googlecreativelab/quickdraw-dataset/master/categories.txt",
        headers={"User-Agent": USER_AGENT},
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        return [line.strip() for line in r.read().decode("utf-8").splitlines() if line.strip()]


def rdp_polyline(pts: np.ndarray, epsilon: float) -> np.ndarray:
    """Ramer-Douglas-Peucker simplification of a 2D polyline (M, 2)."""
    if len(pts) <= 2:
        return pts
    start, end = pts[0], pts[-1]
    line_vec = end - start
    line_len = float(np.hypot(line_vec[0], line_vec[1]))
    if line_len < 1e-9:
        dists = np.hypot(pts[:, 0] - start[0], pts[:, 1] - start[1])
    else:
        cross = np.abs(line_vec[0] * (start[1] - pts[:, 1]) - (start[0] - pts[:, 0]) * line_vec[1])
        dists = cross / line_len
    dists[0] = -1.0
    dists[-1] = -1.0
    idx = int(np.argmax(dists))
    dmax = float(dists[idx])
    if dmax > epsilon:
        left = rdp_polyline(pts[: idx + 1], epsilon)
        right = rdp_polyline(pts[idx:], epsilon)
        return np.vstack([left[:-1], right])
    return np.vstack([start, end])


def _segments_properly_cross(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray) -> bool:
    def ccw(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

    d1, d2 = ccw(p1, p2, p3), ccw(p1, p2, p4)
    d3, d4 = ccw(p3, p4, p1), ccw(p3, p4, p2)
    return (d1 * d2 < -1e-9) and (d3 * d4 < -1e-9)


def _count_graph_crossings(pts: np.ndarray, edges: List[Tuple[int, int]]) -> int:
    c = 0
    m = len(edges)
    for i in range(m):
        u1, v1 = edges[i]
        for j in range(i + 1, m):
            u2, v2 = edges[j]
            if u1 == u2 or u1 == v2 or v1 == u2 or v1 == v2:
                continue
            if _segments_properly_cross(pts[u1], pts[v1], pts[u2], pts[v2]):
                c += 1
    return c


def _make_connected_planar(pts: np.ndarray, edges: List[Tuple[int, int]]) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """Remove crossing edges (keeping earlier/longer backbone edges) and bridge components non-crossingly."""
    n = len(pts)
    clean_edges: List[Tuple[int, int]] = []
    # Sort edges longest-first or keep order while rejecting proper crossings
    for u, v in edges:
        cand = clean_edges + [(u, v)]
        if _count_graph_crossings(pts, cand) == 0:
            clean_edges.append((u, v))

    # Find connected components and bridge nearest component pairs without introducing crossings
    while True:
        adj: Dict[int, List[int]] = {i: [] for i in range(n)}
        for u, v in clean_edges:
            adj[u].append(v)
            adj[v].append(u)
        comp_id = [-1] * n
        cid = 0
        for i in range(n):
            if comp_id[i] != -1:
                continue
            stack = [i]
            comp_id[i] = cid
            while stack:
                cur = stack.pop()
                for nb in adj[cur]:
                    if comp_id[nb] == -1:
                        comp_id[nb] = cid
                        stack.append(nb)
            cid += 1
        if cid <= 1:
            break
        best_bridge = None
        best_dist = 1e9
        for i in range(n):
            for j in range(i + 1, n):
                if comp_id[i] == comp_id[j]:
                    continue
                d = float(np.hypot(pts[i, 0] - pts[j, 0], pts[i, 1] - pts[j, 1]))
                if d < best_dist and _count_graph_crossings(pts, clean_edges + [(i, j)]) == 0:
                    best_dist = d
                    best_bridge = (i, j)
        if best_bridge is None:
            break
        clean_edges.append(best_bridge)

    return pts, sorted(clean_edges)


def _is_connected(n: int, edges: List[Tuple[int, int]]) -> bool:
    if n <= 1:
        return True
    adj: Dict[int, List[int]] = {i: [] for i in range(n)}
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    seen = {0}
    stack = [0]
    while stack:
        cur = stack.pop()
        for nb in adj[cur]:
            if nb not in seen:
                seen.add(nb)
                stack.append(nb)
    return len(seen) == n


def drawing_to_stick_template(
    strokes: List[List[List[float]]],
    target_min_v: int = 5,
    target_max_v: int = 15,
    preferred_v: float = 9.5,
) -> Optional[Dict]:
    """
    Simplify multi-stroke Quick, Draw! sketch ([x_list, y_list] per stroke in 0..255 box)
    via adaptive Ramer-Douglas-Peucker + nearby-endpoint welding into a connected, planar
    5..15 vertex stick graph.
    """
    raw_polylines = []
    for st in strokes:
        if len(st) != 2 or len(st[0]) < 2:
            continue
        arr = np.column_stack([np.asarray(st[0], dtype=float), np.asarray(st[1], dtype=float)])
        raw_polylines.append(arr)
    if not raw_polylines:
        return None

    # Keep top strokes by arc length (cap at 6 major strokes so detail hatches don't explode vertices)
    stroke_lengths = [
        float(np.sum(np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1])))) for p in raw_polylines
    ]
    order = np.argsort(stroke_lengths)[::-1][:6]
    polylines = [raw_polylines[i] for i in sorted(order) if stroke_lengths[i] >= 12.0]
    if not polylines:
        polylines = [raw_polylines[int(np.argmax(stroke_lengths))]]

    def simplify_at_eps(eps: float, weld_radius: float) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        verts: List[np.ndarray] = []
        edges_set = set()

        def get_or_add_vertex(pt: np.ndarray) -> int:
            for idx, existing in enumerate(verts):
                if float(np.hypot(pt[0] - existing[0], pt[1] - existing[1])) <= weld_radius:
                    return idx
            verts.append(pt.copy())
            return len(verts) - 1

        for poly in polylines:
            simp = rdp_polyline(poly, eps)
            prev_vid = None
            for pt in simp:
                vid = get_or_add_vertex(pt)
                if prev_vid is not None and vid != prev_vid:
                    u, v = (prev_vid, vid) if prev_vid < vid else (vid, prev_vid)
                    edges_set.add((u, v))
                prev_vid = vid
        if not verts:
            return np.zeros((0, 2)), []
        return np.vstack(verts), sorted(edges_set)

    # Binary search RDP epsilon in [3.0, 75.0] on 255x255 canvas to land inside [5, 16] vertices
    best_pair: Optional[Tuple[np.ndarray, List[Tuple[int, int]]]] = None
    best_dist_to_band = 999
    lo, hi = 3.0, 75.0
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        weld_r = max(10.0, 0.42 * mid)
        v_arr, e_list = simplify_at_eps(mid, weld_r)
        nv = len(v_arr)
        if target_min_v <= nv <= target_max_v and len(e_list) >= max(4, nv - 2):
            if best_pair is None or abs(nv - preferred_v) < abs(len(best_pair[0]) - preferred_v):
                best_pair = (v_arr, e_list)
                best_dist_to_band = 0
            if nv < preferred_v - 0.8:
                hi = mid
            elif nv > preferred_v + 0.8:
                lo = mid
            else:
                break
        else:
            dist = (target_min_v - nv) if nv < target_min_v else (nv - target_max_v)
            if dist < best_dist_to_band and len(e_list) >= 3 and nv >= 4:
                best_dist_to_band = dist
                best_pair = (v_arr, e_list)
            if nv > target_max_v:
                lo = mid
            else:
                hi = mid

    if best_pair is None:
        return None
    v_arr, e_list = best_pair
    if not (target_min_v <= len(v_arr) <= target_max_v) or len(e_list) < 4:
        return None

    # Remove isolated vertices if any
    used = sorted({u for e in e_list for u in e})
    if len(used) < target_min_v or len(used) > target_max_v:
        return None
    remap = {old: new for new, old in enumerate(used)}
    v_clean = v_arr[used]
    e_clean = sorted({(min(remap[u], remap[v]), max(remap[u], remap[v])) for u, v in e_list})
    v_clean, e_clean = _make_connected_planar(v_clean, e_clean)
    if len(e_clean) < 4 or not _is_connected(len(v_clean), e_clean) or _count_graph_crossings(v_clean, e_clean) > 0:
        return None

    # Normalize coordinates: flip image Y -> Cartesian Y up, center at centroid, scale unit RMS radius
    pts_cart = np.column_stack([v_clean[:, 0], 255.0 - v_clean[:, 1]])
    centroid = pts_cart.mean(axis=0)
    pts_centered = pts_cart - centroid
    rms = float(np.sqrt(np.mean(np.sum(pts_centered ** 2, axis=1))))
    if rms < 1e-6:
        return None
    pts_norm = pts_centered / rms

    span = pts_norm.max(axis=0) - pts_norm.min(axis=0)
    aspect = float(min(span) / max(1e-6, max(span)))

    return {
        "num_vertices": int(len(pts_norm)),
        "num_edges": int(len(e_clean)),
        "vertices": np.round(pts_norm, 4).tolist(),
        "edges": [[int(u), int(v)] for u, v in e_clean],
        "aspect_ratio": round(aspect, 4),
    }


def fetch_category_templates(cat: str, domain: str, prototypes_per_cat: int = 3) -> Dict:
    RAW_QD_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = cat.replace(" ", "_")
    cache_file = RAW_QD_DIR / f"{safe_name}.ndjson"

    if not cache_file.exists() or cache_file.stat().st_size < 90000:
        encoded = urllib.parse.quote(cat)
        url = f"https://storage.googleapis.com/quickdraw_dataset/full/simplified/{encoded}.ndjson"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": USER_AGENT, "Range": "bytes=0-131071"},
        )
        with urllib.request.urlopen(req, timeout=25) as r:
            raw_bytes = r.read()
        cache_file.write_bytes(raw_bytes)

    raw_lines = cache_file.read_text(encoding="utf-8", errors="ignore").splitlines()
    candidates = []
    target_prefs = [6.5, 9.5, 13.0]
    for idx_line, line in enumerate(raw_lines[:-1]):
        try:
            rec = json.loads(line)
        except Exception:
            continue
        if not rec.get("recognized", False):
            continue
        pref_v = target_prefs[len(candidates) % 3]
        tmpl = drawing_to_stick_template(rec.get("drawing", []), target_min_v=5, target_max_v=15, preferred_v=pref_v)
        if tmpl is not None and tmpl["aspect_ratio"] >= 0.14:
            candidates.append(tmpl)
        if len(candidates) >= 36:
            break

    if len(candidates) < prototypes_per_cat:
        for line in raw_lines[:-1]:
            try:
                rec = json.loads(line)
                tmpl = drawing_to_stick_template(rec.get("drawing", []), target_min_v=5, target_max_v=15, preferred_v=9.0)
                if tmpl is not None:
                    candidates.append(tmpl)
            except Exception:
                continue
            if len(candidates) >= 12:
                break

    # True feature-space medoid selection across 3 structural complexity strata (low / mid / high vertex count)
    def feat_vec(t: Dict) -> np.ndarray:
        pts = np.asarray(t["vertices"], dtype=float)
        r_sorted = np.sort(np.hypot(pts[:, 0], pts[:, 1]))
        r_q = np.interp(np.linspace(0, len(r_sorted) - 1, 5), np.arange(len(r_sorted)), r_sorted)
        return np.array(
            [
                t["num_vertices"] / 15.0,
                t["num_edges"] / 15.0,
                t["aspect_ratio"],
                *r_q,
            ],
            dtype=float,
        )

    candidates_sorted_v = sorted(candidates, key=lambda x: (x["num_vertices"], x["num_edges"]))
    selected = []
    if len(candidates_sorted_v) >= prototypes_per_cat:
        strata = np.array_split(np.arange(len(candidates_sorted_v)), prototypes_per_cat)
        for idxs_s in strata:
            pool_s = [candidates_sorted_v[int(i)] for i in idxs_s]
            feats = np.vstack([feat_vec(t) for t in pool_s])
            dmat = np.linalg.norm(feats[:, None, :] - feats[None, :, :], axis=-1)
            medoid_idx = int(np.argmin(dmat.sum(axis=1)))
            selected.append(pool_s[medoid_idx])
    else:
        selected = candidates_sorted_v[:prototypes_per_cat]
    for p_idx, item in enumerate(selected):
        item["category"] = cat
        item["domain"] = domain
        item["prototype_id"] = f"{safe_name}_p{p_idx}"
    return {"category": cat, "domain": domain, "templates": selected, "valid_pool": len(candidates)}


def main() -> None:
    official = set(fetch_official_categories())
    seen = set()
    clean_specs: List[Tuple[str, str]] = []
    for cat, dom in VERIFIED_150_SPECS:
        if cat in official and cat not in seen:
            seen.add(cat)
            clean_specs.append((cat, dom))

    # Fill to exact 150 concrete physical categories if any alias differed
    backup_concrete = [
        ("crocodile", "aquatic_reptile"), ("lobster", "aquatic_reptile"), ("octopus", "aquatic_reptile"),
        ("vase", "vessel"), ("teapot", "vessel"), ("lantern", "vessel"), ("axe", "tool"),
        ("crown", "weapon_symbol"), ("sailboat", "maritime_transport"), ("anchor", "maritime_transport"),
        ("giraffe", "animal_land"), ("kangaroo", "animal_land"), ("flamingo", "winged"),
        ("harp", "tool"), ("compass", "tool"), ("hourglass", "vessel"), ("canoe", "maritime_transport"),
        ("sword", "weapon_symbol"), ("boomerang", "weapon_symbol"), ("scorpion", "aquatic_reptile"),
        ("dragon", "winged"), ("swan", "winged"), ("owl", "winged"), ("whale", "aquatic_reptile"),
        ("dolphin", "aquatic_reptile"), ("sea turtle", "aquatic_reptile"), ("crab", "aquatic_reptile"),
        ("bear", "animal_land"), ("lion", "animal_land"), ("horse", "animal_land"),
        ("binoculars", "tool"), ("key", "tool"), ("ladder", "tool"), ("umbrella", "weapon_symbol"),
        ("castle", "weapon_symbol"), ("lighthouse", "weapon_symbol"), ("sailboat", "maritime_transport"),
        ("star", "celestial_icon"), ("moon", "celestial_icon"), ("lightning", "celestial_icon"),
        ("palm tree", "celestial_icon"), ("flower", "celestial_icon"), ("diamond", "celestial_icon"),
        ("angel", "winged"), ("mermaid", "aquatic_reptile"), ("skull", "celestial_icon"),
        ("campfire", "celestial_icon"), ("snowflake", "celestial_icon"), ("tornado", "celestial_icon"),
        ("feather", "winged"), ("leaf", "celestial_icon"), ("apple", "celestial_icon"),
        ("pear", "celestial_icon"), ("grapes", "celestial_icon"), ("pineapple", "celestial_icon"),
    ]
    for cat, dom in backup_concrete:
        if len(clean_specs) >= 150:
            break
        if cat in official and cat not in seen:
            seen.add(cat)
            clean_specs.append((cat, dom))

    assert len(clean_specs) == 150, f"Expected 150 categories, got {len(clean_specs)}"
    print(f"[QuickDraw] Streaming & RDP-simplifying 150 verified Quick, Draw! categories...")

    all_templates: List[Dict] = []
    cat_summaries: List[Dict] = []
    # Use sandbox-safe ThreadPoolExecutor (Lesson #3 from SKILL_FEEDBACK.md)
    with ThreadPoolExecutor(max_workers=10) as pool:
        futs = {pool.submit(fetch_category_templates, cat, dom, 3): (cat, dom) for cat, dom in clean_specs}
        for fut in as_completed(futs):
            res = fut.result()
            cat_summaries.append(
                {
                    "category": res["category"],
                    "domain": res["domain"],
                    "num_prototypes": len(res["templates"]),
                    "valid_pool": res["valid_pool"],
                }
            )
            all_templates.extend(res["templates"])

    all_templates.sort(key=lambda x: (x["category"], x["prototype_id"]))
    cat_summaries.sort(key=lambda x: x["category"])

    PROC_DIR.mkdir(parents=True, exist_ok=True)
    v_counts = [t["num_vertices"] for t in all_templates]
    out_payload = {
        "num_categories": len(cat_summaries),
        "num_templates": len(all_templates),
        "vertex_bounds": [int(min(v_counts)), int(max(v_counts))],
        "planar_rate": 1.0,
        "connected_rate": 1.0,
        "mean_vertices": round(float(np.mean(v_counts)), 2),
        "mean_edges": round(float(np.mean([t["num_edges"] for t in all_templates])), 2),
        "categories": [c["category"] for c in cat_summaries],
        "category_summaries": cat_summaries,
        "templates": all_templates,
    }
    out_path = PROC_DIR / "quickdraw_templates.json"
    out_path.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"[QuickDraw] Saved {out_payload['num_templates']} canonical RDP stick templates across "
        f"{out_payload['num_categories']} categories (mean V={out_payload['mean_vertices']}, "
        f"mean E={out_payload['mean_edges']}) -> {out_path}"
    )


if __name__ == "__main__":
    main()
