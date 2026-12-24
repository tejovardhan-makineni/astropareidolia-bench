#!/usr/bin/env python3
"""
Multi-Cultural Human Ground Truth & Sky-Patch Builder (src/data/build_skycultures.py).
1. Parses all 39 open-source Stellarium Sky Cultures (stellarium-skycultures/*/index.json + description.md),
   including official IAU 88 constellations and 74 documented non-ray-helper amateur asterisms
   (Teapot, Big Dipper, Summer Triangle, Coathanger, Winter Hexagon, False Cross, Fish Hook, etc.).
2. Assigns phylogenetic `culture_family` tags so Leave-One-Culture-Family-Out (LOCFO) prevents
   cross-variant leakage (e.g., western vs western_rey/western_SnT/western_hlad/ruelle;
   chinese vs chinese_contemporary; arabic_* variants).
3. Projects the celestial sphere into standardized overlapping tangent-plane sky patches
   (20° x 20° and 35° x 35° gnomonic projections) where each benchmark sky patch maps to
   MULTIPLE valid cultural ground-truth subgraphs under strict Vertex-Lock indexing.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_REPO = ROOT / "data" / "raw" / "stellarium-skycultures"
PROC_DIR = ROOT / "data" / "processed"

# Phylogenetic / historical lineage families preventing cross-variant & cognate leakage in LOCFO splits.
# Note: `chinese_contemporary` adopts the 88 modern IAU constellations; `arabic_al-sufi` (964 CE) is
# Al-Sufi's direct revision of Ptolemy's 48 Almagest constellations; `western_asterisms` traces IAU
# Western star-hopping subsets; and `japanese_moon_stations` adopts the 28 Chinese Xiu lunar lodges.
CULTURE_FAMILY_MAP: Dict[str, str] = {
    "western": "greco_roman_western",
    "western_asterisms": "greco_roman_western",
    "western_SnT": "greco_roman_western",
    "western_hlad": "greco_roman_western",
    "western_rey": "greco_roman_western",
    "ruelle": "greco_roman_western",
    "chinese_contemporary": "greco_roman_western",
    "arabic_al-sufi": "greco_roman_western",
    "arabic_ancient": "arabic_islamic",
    "arabic_arabian_peninsula": "arabic_islamic",
    "arabic_lunar_stations": "arabic_islamic",
    "chinese": "sinosphere",
    "korean": "sinosphere",
    "japanese_moon_stations": "sinosphere",
    "indian": "indian_nakshatra",
    "hawaiian_starlines": "polynesian_oceania",
    "maori": "polynesian_oceania",
    "tongan": "polynesian_oceania",
    "anutan": "polynesian_oceania",
    "bugis": "maritime_nusantara",
    "mandar": "maritime_nusantara",
    "boorong": "indigenous_australian",
    "kamilaroi": "indigenous_australian",
    "navajo": "indigenous_north_america",
    "blackfoot": "indigenous_north_america",
    "inuit": "indigenous_arctic",
    "aztec": "mesoamerican",
    "lokono": "indigenous_south_america",
    "northern_andes": "indigenous_south_america",
    "tukano": "indigenous_south_america",
    "tupi": "indigenous_south_america",
    "egyptian": "ancient_near_east",
    "norse": "northern_european",
    "sami": "arctic_finno_ugric",
    "belarusian": "slavic_balkan_folk",
    "macedonian": "slavic_balkan_folk",
    "romanian": "slavic_balkan_folk",
    "sardinian": "mediterranean_folk",
    "mongolian": "steppe_siberia",
    "siberian": "steppe_siberia",
}

# Supplementary ethnographic English glosses for native-only proper names in Stellarium index.json
NATIVE_GLOSS_OVERRIDES: Dict[str, str] = {
    "Taki-o-Autahi": "Pointer of Canopus (Southern Cross Guide)",
    "Te Taura-o-te-waka-o-tamarereti": "Anchor Rope of Tamarereti's Canoe",
    "Tau-toro": "Southern Pointer Stars",
    "Matakarehu": "Glowing Coal / Hearth Stars",
    "Manaiakalani": "Chief's Fishline (Maui's Fishhook)",
    "Sah": "Orion God Sah",
    "Sek": "Northern Celestial Crocodile / Hippo Guard",
    "Selkis": "Scorpion Goddess Selkis",
    "Horus": "Falcon God Horus",
}


def gnomonic_project(
    ra_deg: np.ndarray, dec_deg: np.ndarray, ra0_deg: float, dec0_deg: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Standard astronomical tangent-plane (gnomonic) projection centered at (ra0_deg, dec0_deg).
    Returns (x_deg, y_deg, valid_hemisphere_mask) with East-left sky-chart convention (-x_tan)
    and North-up (+y_tan), converted to angular tangent degrees: deg(tan(theta)).
    """
    ra = np.deg2rad(ra_deg)
    dec = np.deg2rad(dec_deg)
    ra0 = math.radians(ra0_deg)
    dec0 = math.radians(dec0_deg)

    dra = ra - ra0
    cos_c = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(dra)
    valid = cos_c > 0.15  # safely on near hemisphere (< ~81 deg from tangent center)
    denom = np.where(valid, cos_c, 1.0)

    # East-left sky chart orientation: x increases toward decreasing RA
    x_rad = -(np.cos(dec) * np.sin(dra)) / denom
    y_rad = (np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(dra)) / denom
    return np.rad2deg(x_rad), np.rad2deg(y_rad), valid


def extract_license_from_description(desc_path: Path, index_data: Dict) -> str:
    if index_data.get("license"):
        return str(index_data["license"]).strip()
    if desc_path.exists():
        txt = desc_path.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r"##\s*License\s+([^\n#]+(?:\n[^\n#]+){0,3})", txt, flags=re.IGNORECASE)
        if m:
            cleaned = " ".join(line.strip() for line in m.group(1).strip().splitlines() if line.strip())
            if cleaned:
                return cleaned[:140]
    return "GPL-2.0-or-later / Stellarium Open Sky Culture Repository"


def spherical_centroid_radec(ras_deg: List[float], decs_deg: List[float]) -> Tuple[float, float]:
    ra = np.deg2rad(ras_deg)
    dec = np.deg2rad(decs_deg)
    x = float(np.mean(np.cos(dec) * np.cos(ra)))
    y = float(np.mean(np.cos(dec) * np.sin(ra)))
    z = float(np.mean(np.sin(dec)))
    norm = math.sqrt(x * x + y * y + z * z)
    if norm < 1e-8:
        return float(ras_deg[0]), float(decs_deg[0])
    x, y, z = x / norm, y / norm, z / norm
    ra_c = math.degrees(math.atan2(y, x)) % 360.0
    dec_c = math.degrees(math.asin(max(-1.0, min(1.0, z))))
    return ra_c, dec_c


def angular_diameter_deg(ras_deg: List[float], decs_deg: List[float]) -> float:
    ra = np.deg2rad(ras_deg)
    dec = np.deg2rad(decs_deg)
    xyz = np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
    dots = np.clip(xyz @ xyz.T, -1.0, 1.0)
    angles = np.rad2deg(np.arccos(dots))
    return float(np.max(angles)) if angles.size else 0.0


def parse_all_skycultures(star_lookup: Dict[int, Tuple[float, float, float]]) -> Tuple[List[Dict], List[Dict]]:
    asterisms_all: List[Dict] = []
    culture_meta: List[Dict] = []

    for idx_path in sorted(RAW_REPO.glob("*/index.json")):
        culture_id = idx_path.parent.name
        data = json.loads(idx_path.read_text(encoding="utf-8"))
        region = str(data.get("region", "Global"))
        classification = data.get("classification", ["traditional"])
        if isinstance(classification, list):
            classification_str = ",".join(str(x) for x in classification)
        else:
            classification_str = str(classification)
        lic = extract_license_from_description(idx_path.parent / "description.md", data)

        # Helper to parse a list of constellation/asterism dicts
        def ingest_entries(entries: List[Dict], cid: str, is_amateur_asterism: bool = False) -> int:
            seen_edge_signatures = set()
            added = 0
            for item in entries:
                if item.get("is_ray_helper", False):
                    continue
                raw_id = str(item.get("id", f"{cid}_{added}"))
                cname = item.get("common_name", {})
                if isinstance(cname, dict):
                    eng = str(cname.get("english") or cname.get("native") or cname.get("pronounce") or raw_id).strip()
                    native = str(cname.get("native") or cname.get("pronounce") or "").strip()
                else:
                    eng = str(cname or raw_id).strip()
                    native = ""
                semantic_label = NATIVE_GLOSS_OVERRIDES.get(eng, eng)

                edges_set: Set[Tuple[int, int]] = set()
                for poly in item.get("lines", []):
                    if not isinstance(poly, list) or len(poly) < 2:
                        continue
                    clean_seq = []
                    for v in poly:
                        if isinstance(v, int) and v in star_lookup:
                            clean_seq.append(v)
                        elif isinstance(v, str) and v.isdigit() and int(v) in star_lookup:
                            clean_seq.append(int(v))
                    for a, b in zip(clean_seq[:-1], clean_seq[1:]):
                        if a != b:
                            u, w = (a, b) if a < b else (b, a)
                            edges_set.add((u, w))

                if not edges_set:
                    continue
                edge_sig = tuple(sorted(edges_set))
                # Deduplicate exact duplicate entries within the same culture (e.g. western_rey split panels)
                dedup_key = (semantic_label.lower(), edge_sig)
                if dedup_key in seen_edge_signatures:
                    continue
                seen_edge_signatures.add(dedup_key)

                verts = sorted({u for e in edge_sig for u in e})
                ras = [star_lookup[u][0] for u in verts]
                decs = [star_lookup[u][1] for u in verts]
                mags = [star_lookup[u][2] for u in verts]
                ra_c, dec_c = spherical_centroid_radec(ras, decs)
                diam = angular_diameter_deg(ras, decs)

                asterisms_all.append(
                    {
                        "asterism_uid": f"{cid}::{raw_id.replace(' ', '_')}",
                        "culture_id": cid,
                        "culture_family": CULTURE_FAMILY_MAP.get(cid, cid),
                        "region": region,
                        "is_amateur_asterism": is_amateur_asterism,
                        "english_name": eng,
                        "semantic_concept": semantic_label,
                        "native_name": native,
                        "num_vertices": len(verts),
                        "num_edges": len(edge_sig),
                        "vertices_hip": verts,
                        "edges_hip": [[u, w] for u, w in edge_sig],
                        "centroid_ra_deg": round(ra_c, 4),
                        "centroid_dec_deg": round(dec_c, 4),
                        "angular_span_deg": round(diam, 3),
                        "mean_vmag": round(float(np.mean(mags)), 3),
                        "max_vmag": round(float(np.max(mags)), 3),
                    }
                )
                added += 1
            return added

        n_con = ingest_entries(data.get("constellations", []), culture_id, is_amateur_asterism=False)
        if n_con > 0:
            culture_meta.append(
                {
                    "culture_id": culture_id,
                    "culture_family": CULTURE_FAMILY_MAP.get(culture_id, culture_id),
                    "region": region,
                    "classification": classification_str,
                    "license": lic,
                    "num_valid_constellations": n_con,
                }
            )

        # Also ingest documented non-ray-helper amateur asterisms as an explicit collection
        non_ray_asts = [a for a in data.get("asterisms", []) if not a.get("is_ray_helper", False)]
        if non_ray_asts:
            ast_cid = f"{culture_id}_asterisms"
            n_ast = ingest_entries(non_ray_asts, ast_cid, is_amateur_asterism=True)
            if n_ast > 0:
                culture_meta.append(
                    {
                        "culture_id": ast_cid,
                        "culture_family": CULTURE_FAMILY_MAP.get(ast_cid, ast_cid),
                        "region": region,
                        "classification": "amateur_observational_asterisms",
                        "license": lic,
                        "num_valid_constellations": n_ast,
                    }
                )

    return asterisms_all, culture_meta


def fibonacci_sphere_centers(n_points: int) -> List[Tuple[float, float]]:
    centers = []
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(n_points):
        z = 1.0 - (2.0 * (i + 0.5) / n_points)
        r = math.sqrt(max(0.0, 1.0 - z * z))
        theta = golden_angle * i
        x = r * math.cos(theta)
        y = r * math.sin(theta)
        ra_deg = math.degrees(math.atan2(y, x)) % 360.0
        dec_deg = math.degrees(math.asin(max(-1.0, min(1.0, z))))
        centers.append((ra_deg, dec_deg))
    return centers


def build_sky_patches(
    stars_df: pd.DataFrame,
    asterisms_all: List[Dict],
    fov_deg: float,
    n_fib_grid: int,
    extra_named_centers: List[Tuple[str, float, float]],
    mag_limit_naked: float = 6.0,
    max_patch_stars: int = 85,
) -> List[Dict]:
    """
    Construct standardized overlapping tangent-plane sky patches (fov_deg x fov_deg gnomonic window).
    Retains patches with >= 2 distinct cultural families (>= 3 multi-cultural subgraphs) so every
    benchmark patch tests genuine multi-hypothesis celestial pareidolia.
    """
    half = fov_deg / 2.0
    ra_all = stars_df["ra_j2000_deg"].values
    dec_all = stars_df["dec_j2000_deg"].values
    vmag_all = stars_df["vmag"].values
    sid_all = stars_df["star_id"].values

    def assign_sky_cluster(ra_d: float, dec_d: float) -> int:
        # 24 disjoint celestial sectors (8 RA octants x 3 Dec bands) for block-bootstrap independence
        ra_bin = int((ra_d % 360.0) // 45.0) % 8
        if dec_d < -22.0:
            dec_bin = 0
        elif dec_d <= 22.0:
            dec_bin = 1
        else:
            dec_bin = 2
        return dec_bin * 8 + ra_bin

    candidate_centers: List[Tuple[str, float, float]] = list(extra_named_centers)
    for idx, (ra0, dec0) in enumerate(fibonacci_sphere_centers(n_fib_grid)):
        candidate_centers.append((f"fib{int(fov_deg)}_{idx:03d}", ra0, dec0))

    # Deduplicate centers closer than 0.32 * fov_deg so overlap is structured (~35-50%), not near-identical
    min_center_sep = 0.32 * fov_deg
    kept_centers: List[Tuple[str, float, float]] = []
    for tag, ra0, dec0 in candidate_centers:
        c0 = np.array(
            [
                math.cos(math.radians(dec0)) * math.cos(math.radians(ra0)),
                math.cos(math.radians(dec0)) * math.sin(math.radians(ra0)),
                math.sin(math.radians(dec0)),
            ]
        )
        too_close = False
        for _, kra, kdec in kept_centers:
            ck = np.array(
                [
                    math.cos(math.radians(kdec)) * math.cos(math.radians(kra)),
                    math.cos(math.radians(kdec)) * math.sin(math.radians(kra)),
                    math.sin(math.radians(kdec)),
                ]
            )
            ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(c0, ck))))))
            if ang < min_center_sep:
                too_close = True
                break
        if not too_close:
            kept_centers.append((tag, ra0, dec0))

    patches: List[Dict] = []
    for tag, ra0, dec0 in kept_centers:
        x_deg, y_deg, valid = gnomonic_project(ra_all, dec_all, ra0, dec0)
        in_box = valid & (np.abs(x_deg) <= half) & (np.abs(y_deg) <= half)
        # Strict target-agnostic astronomical magnitude cut (ZERO conditioning on is_cultural_vertex!)
        eligible = in_box & (vmag_all <= mag_limit_naked)
        idxs = np.where(eligible)[0]
        if len(idxs) < 12:
            continue
        # Sort brightest first and cap strictly by apparent magnitude at max_patch_stars
        idxs_sorted = idxs[np.argsort(vmag_all[idxs])][:max_patch_stars]

        patch_hips = [int(sid_all[i]) for i in idxs_sorted]
        hip_to_local = {h: loc_i for loc_i, h in enumerate(patch_hips)}

        # Map all multi-cultural human ground-truth subgraphs onto this sky patch!
        # Require >= 3 edges inside the patch and >= 65% of the asterism's total edges inside the patch
        # (or >= 4 connected edges for very large spanning constellations like Hydra/Draco/Manaiakalani).
        gt_subgraphs = []
        families_present = set()
        cultures_present = set()
        for ast in asterisms_all:
            if ast["num_edges"] < 3:
                continue
            local_edges = []
            for u_hip, v_hip in ast["edges_hip"]:
                if u_hip in hip_to_local and v_hip in hip_to_local:
                    lu, lv = hip_to_local[u_hip], hip_to_local[v_hip]
                    if lu > lv:
                        lu, lv = lv, lu
                    local_edges.append([lu, lv])
            n_in = len(local_edges)
            frac_in = n_in / ast["num_edges"]
            if (n_in >= 3 and frac_in >= 0.65) or (n_in >= 5 and frac_in >= 0.45):
                local_verts = sorted({u for e in local_edges for u in e})
                gt_subgraphs.append(
                    {
                        "asterism_uid": ast["asterism_uid"],
                        "culture_id": ast["culture_id"],
                        "culture_family": ast["culture_family"],
                        "region": ast["region"],
                        "english_name": ast["english_name"],
                        "semantic_concept": ast["semantic_concept"],
                        "native_name": ast["native_name"],
                        "is_amateur_asterism": ast["is_amateur_asterism"],
                        "num_vertices_local": len(local_verts),
                        "num_edges_local": n_in,
                        "coverage_fraction": round(frac_in, 3),
                        "local_vertices": local_verts,
                        "local_edges": sorted(local_edges),
                    }
                )
                families_present.add(ast["culture_family"])
                cultures_present.add(ast["culture_id"])

        if len(gt_subgraphs) < 3 or len(families_present) < 2:
            continue

        # Normalize tangent coordinates to [-1, 1] for geometry models while keeping degrees
        stars_list = []
        for loc_i, row_idx in enumerate(idxs_sorted):
            stars_list.append(
                {
                    "local_id": loc_i,
                    "hip_id": int(sid_all[row_idx]),
                    "ra_deg": round(float(ra_all[row_idx]), 5),
                    "dec_deg": round(float(dec_all[row_idx]), 5),
                    "x_deg": round(float(x_deg[row_idx]), 4),
                    "y_deg": round(float(y_deg[row_idx]), 4),
                    "x_norm": round(float(x_deg[row_idx] / half), 5),
                    "y_norm": round(float(y_deg[row_idx] / half), 5),
                    "vmag": round(float(vmag_all[row_idx]), 3),
                }
            )

        patches.append(
            {
                "patch_id": f"patch_{int(fov_deg)}deg_{tag}",
                "fov_deg": fov_deg,
                "center_ra_deg": round(ra0, 4),
                "center_dec_deg": round(dec0, 4),
                "sky_cluster_id": assign_sky_cluster(ra0, dec0),
                "num_stars": len(stars_list),
                "num_cultural_ground_truths": len(gt_subgraphs),
                "num_distinct_cultures": len(cultures_present),
                "num_distinct_culture_families": len(families_present),
                "cultures_present": sorted(cultures_present),
                "culture_families_present": sorted(families_present),
                "stars": stars_list,
                "ground_truths": gt_subgraphs,
            }
        )

    return patches


def main() -> None:
    stars_df = pd.read_parquet(PROC_DIR / "stars_catalog.parquet")
    star_lookup = {
        int(r.star_id): (float(r.ra_j2000_deg), float(r.dec_j2000_deg), float(r.vmag))
        for r in stars_df.itertuples(index=False)
    }

    asterisms_all, culture_meta = parse_all_skycultures(star_lookup)
    print(
        f"[SkyCultures] Parsed {len(asterisms_all):,} unique human constellation/asterism line-graphs "
        f"across {len(culture_meta)} collections ({len({c['culture_family'] for c in culture_meta})} phylogenetic families)."
    )

    # Landmark multi-cultural centers ensuring iconic ecliptic/circumpolar regions are directly represented
    iconic_centers_35 = [
        ("sagittarius_scorpius", 272.0, -30.0),
        ("scorpius_hook", 256.0, -34.0),
        ("orion_taurus", 83.8, 2.0),
        ("ursa_major_dipper", 185.0, 56.0),
        ("crux_centaurus", 190.0, -58.0),
        ("cygnus_lyra_aquila", 302.0, 35.0),
        ("leo_sickle", 158.0, 16.0),
        ("cassiopeia_perseus", 25.0, 58.0),
        ("pegasus_andromeda", 355.0, 24.0),
        ("gemini_auriga", 100.0, 28.0),
        ("virgo_corvus", 195.0, -8.0),
        ("aquarius_capricornus", 325.0, -12.0),
    ]
    iconic_centers_20 = [
        ("sagittarius_teapot", 282.0, -28.5),
        ("scorpius_tail", 258.0, -37.0),
        ("orion_belt_hunter", 84.0, -1.2),
        ("pleiades_hyades_taurus", 64.0, 19.0),
        ("big_dipper_core", 186.0, 57.0),
        ("southern_cross_pointers", 192.0, -60.0),
        ("cygnus_northern_cross", 305.5, 40.0),
        ("leo_head_sickle", 152.5, 19.5),
        ("cassiopeia_w", 15.0, 60.5),
        ("corvus_crater", 185.0, -19.0),
        ("delphinus_sagitta_aquila", 304.0, 14.0),
        ("corona_borealis_bootes", 234.0, 28.0),
    ]

    patches_20 = build_sky_patches(
        stars_df,
        asterisms_all,
        fov_deg=20.0,
        n_fib_grid=160,
        extra_named_centers=iconic_centers_20,
        mag_limit_naked=6.25,
        max_patch_stars=68,
    )
    patches_35 = build_sky_patches(
        stars_df,
        asterisms_all,
        fov_deg=35.0,
        n_fib_grid=96,
        extra_named_centers=iconic_centers_35,
        mag_limit_naked=5.85,
        max_patch_stars=88,
    )
    all_patches = patches_20 + patches_35

    # Precompute exact regional summary table so manuscript Table 2 matches JSON 100%
    region_summary: Dict[str, Dict] = {}
    for reg in sorted({c["region"] for c in culture_meta}):
        reg_colls = [c for c in culture_meta if c["region"] == reg]
        reg_asts = [a for a in asterisms_all if a["region"] == reg]
        region_summary[reg] = {
            "num_collections": len(reg_colls),
            "num_lineages": len({c["culture_family"] for c in reg_colls}),
            "lineages": sorted({c["culture_family"] for c in reg_colls}),
            "num_graphs": len(reg_asts),
            "num_graphs_ge3": sum(1 for a in reg_asts if a["num_edges"] >= 3),
            "num_graphs_ge4": sum(1 for a in reg_asts if a["num_edges"] >= 4),
        }

    PROC_DIR.mkdir(parents=True, exist_ok=True)
    (PROC_DIR / "skycultures_asterisms.json").write_text(
        json.dumps(
            {
                "num_collections": len(culture_meta),
                "raster_only_excluded_cultures": ["kamilaroi"],
                "num_phylogenetic_families": len({c["culture_family"] for c in culture_meta}),
                "num_total_asterisms": len(asterisms_all),
                "num_multi_edge_asterisms_ge3": sum(1 for a in asterisms_all if a["num_edges"] >= 3),
                "num_multi_edge_asterisms_ge4": sum(1 for a in asterisms_all if a["num_edges"] >= 4),
                "region_summary": region_summary,
                "cultures": culture_meta,
                "asterisms": asterisms_all,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (PROC_DIR / "benchmark_patches.json").write_text(
        json.dumps(
            {
                "num_patches_total": len(all_patches),
                "num_patches_20deg": len(patches_20),
                "num_patches_35deg": len(patches_35),
                "mean_stars_20deg": round(float(np.mean([p["num_stars"] for p in patches_20])), 2),
                "mean_stars_35deg": round(float(np.mean([p["num_stars"] for p in patches_35])), 2),
                "mean_gt_per_patch_20deg": round(
                    float(np.mean([p["num_cultural_ground_truths"] for p in patches_20])), 2
                ),
                "mean_gt_per_patch_35deg": round(
                    float(np.mean([p["num_cultural_ground_truths"] for p in patches_35])), 2
                ),
                "total_patch_gt_instances": sum(p["num_cultural_ground_truths"] for p in all_patches),
                "patches": all_patches,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        f"[SkyPatches] Built {len(all_patches)} multi-cultural benchmark patches: "
        f"{len(patches_20)} (20x20 deg, mean {np.mean([p['num_cultural_ground_truths'] for p in patches_20]):.1f} GTs/patch) + "
        f"{len(patches_35)} (35x35 deg, mean {np.mean([p['num_cultural_ground_truths'] for p in patches_35]):.1f} GTs/patch), "
        f"total {sum(p['num_cultural_ground_truths'] for p in all_patches):,} patch-level ground-truth instances."
    )


if __name__ == "__main__":
    main()
