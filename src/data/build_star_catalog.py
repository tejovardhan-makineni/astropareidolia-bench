#!/usr/bin/env python3
"""
Automated Astronomical Base Catalog Builder for AstroPareidolia-Bench.
1. Clones/verifies Stellarium skycultures at pinned commit 2d80ce70984c so cultural constellation
   vertices are discovered deterministically alongside all naked-eye stars (V <= 6.5).
2. Queries ESA Hipparcos Main Catalog (I/239/hip_main for Johnson V and B-V photometry),
   Hipparcos New Reduction (I/311/hip2, van Leeuwen 2007 astrometry), Pulkovo Compilation of
   Hipparcos Radial Velocities (III/252/table8, Gontcharov 2006), and Yale Bright Star Catalog
   (V/50/catalog, including spectroscopic RadVel) via Harvard-Smithsonian CfA VizieR.
3. Cross-matches with official ESA Gaia DR3 astrometry and RVS radial velocities
   (gaiadr3.gaia_source JOIN gaiadr3.hipparcos2_best_neighbour) via ESA Gaia TAP, falling back
   to Hipparcos-2 (I/311) astrometry and Pulkovo/Yale BSC radial velocities for bright stars.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, Optional, Set

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
PINNED_STELLARIUM_COMMIT = "2d80ce70984c14bba7da2d31a0f9b27e292861c9"
USER_AGENT = "AstroPareidoliaBench/1.1 (KDD2027-DB-Reproducible-Pipeline)"


def ensure_stellarium_repo() -> Path:
    repo_dir = RAW_DIR / "stellarium-skycultures"
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if not (repo_dir / ".git").exists():
        print(f"[1/6] Cloning Stellarium/stellarium-skycultures and pinning {PINNED_STELLARIUM_COMMIT[:12]}...")
        subprocess.run(
            [
                "git",
                "clone",
                "https://github.com/Stellarium/stellarium-skycultures.git",
                str(repo_dir),
            ],
            check=True,
        )
    commit = (
        subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"])
        .decode("utf-8")
        .strip()
    )
    if not commit.startswith("2d80ce70984c"):
        subprocess.run(
            ["git", "-C", str(repo_dir), "fetch", "origin", PINNED_STELLARIUM_COMMIT],
            check=False,
        )
        subprocess.run(
            ["git", "-C", str(repo_dir), "checkout", PINNED_STELLARIUM_COMMIT],
            check=True,
        )
        commit = (
            subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"])
            .decode("utf-8")
            .strip()
        )
    print(f"      stellarium-skycultures verified at commit {commit[:12]}")
    return repo_dir


def collect_referenced_hip_ids(repo_dir: Path) -> Set[int]:
    hips: Set[int] = set()
    for idx_path in sorted(repo_dir.glob("*/index.json")):
        try:
            data = json.loads(idx_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        for group_key in ("constellations", "asterisms"):
            for item in data.get(group_key, []):
                if item.get("is_ray_helper", False):
                    continue
                for poly in item.get("lines", []):
                    if isinstance(poly, list):
                        for v in poly:
                            if isinstance(v, int) and v > 0:
                                hips.add(v)
                            elif isinstance(v, str) and v.isdigit():
                                hips.add(int(v))
    print(f"      Found {len(hips):,} unique non-helper HIP IDs referenced across sky cultures.")
    return hips


def http_get_text(url: str, data: Optional[bytes] = None, retries: int = 3, timeout: int = 60) -> str:
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=data, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except Exception as exc:
            last_err = exc
            wait = 2 ** attempt
            print(f"      [Retry {attempt+1}/{retries}] {exc} — sleeping {wait}s...")
            time.sleep(wait)
    raise RuntimeError(f"Failed fetching {url}: {last_err}")


def parse_vizier_tsv(tsv_text: str) -> pd.DataFrame:
    lines = []
    header_found = False
    skip_next_units = 0
    for raw_line in tsv_text.splitlines():
        line = raw_line.strip("\r\n")
        if not line or line.startswith("#"):
            continue
        if not header_found:
            lines.append(line)
            header_found = True
            skip_next_units = 2
            continue
        if skip_next_units > 0:
            if set(line.replace("\t", "").strip()) <= {"-"} or skip_next_units == 2:
                skip_next_units -= 1
                continue
            skip_next_units = 0
        lines.append(line)
    if len(lines) <= 1:
        return pd.DataFrame()
    df = pd.read_csv(io.StringIO("\n".join(lines)), sep="\t", dtype=str)
    df.columns = [c.strip() for c in df.columns]
    for col in df.columns:
        df[col] = df[col].astype(str).str.strip()
    return df


def fetch_hipparcos_photometry_and_cultural(referenced_hips: Set[int]) -> pd.DataFrame:
    cache_csv = RAW_DIR / "hipparcos_i239_phot.csv"
    if not cache_csv.exists():
        # Reuse existing hipparcos_base.csv if present, or fetch fresh
        legacy_cache = RAW_DIR / "hipparcos_base.csv"
        if legacy_cache.exists():
            df_leg = pd.read_csv(legacy_cache)
            present_hips = set(df_leg["HIP"].astype(int).tolist())
            missing_hips = sorted(referenced_hips - present_hips)
            if not missing_hips:
                df_leg["is_cultural_vertex"] = df_leg["HIP"].isin(referenced_hips)
                df_leg = df_leg[df_leg["is_naked_eye"] | df_leg["is_cultural_vertex"]].copy()
                df_leg.to_csv(cache_csv, index=False)
                print(f"[2/6] Migrated cached Hipparcos I/239 photometry ({len(df_leg):,} rows).")
                return df_leg

        print("[2/6] Downloading Hipparcos Main Catalog photometry (I/239/hip_main, Vmag <= 6.5) from CfA VizieR...")
        band_filters = ["<=4.5", "4.501..5.5", "5.501..6.0", "6.001..6.5"]
        band_dfs = []
        for bf in band_filters:
            params = urllib.parse.urlencode(
                {
                    "-source": "I/239/hip_main",
                    "-out.add": "_RAJ2000,_DEJ2000",
                    "Vmag": bf,
                    "-out": "HIP,Vmag,Plx,pmRA,pmDE,B-V,SpType",
                    "-out.max": "9999",
                }
            )
            tsv = http_get_text(f"https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?{params}", timeout=40)
            bdf = parse_vizier_tsv(tsv).rename(columns={"_RAJ2000": "RAdeg", "_DEJ2000": "DEdeg"})
            band_dfs.append(bdf)
        df = pd.concat(band_dfs, ignore_index=True)
        for num_col in ["HIP", "RAdeg", "DEdeg", "Vmag", "Plx", "pmRA", "pmDE", "B-V"]:
            if num_col in df.columns:
                df[num_col] = pd.to_numeric(df[num_col], errors="coerce")
        df = df.dropna(subset=["HIP", "RAdeg", "DEdeg", "Vmag"]).copy()
        df["HIP"] = df["HIP"].astype(int)

        present_hips = set(df["HIP"].tolist())
        missing_hips = sorted(referenced_hips - present_hips)
        if missing_hips:
            extra_frames = []
            for i in range(0, len(missing_hips), 150):
                chunk = missing_hips[i : i + 150]
                p2 = urllib.parse.urlencode(
                    {
                        "-source": "I/239/hip_main",
                        "-out.add": "_RAJ2000,_DEJ2000",
                        "HIP": ",".join(str(h) for h in chunk),
                        "-out": "HIP,Vmag,Plx,pmRA,pmDE,B-V,SpType",
                        "-out.max": "500",
                    }
                )
                tsv2 = http_get_text(f"https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?{p2}", timeout=60)
                df2 = parse_vizier_tsv(tsv2).rename(columns={"_RAJ2000": "RAdeg", "_DEJ2000": "DEdeg"})
                if not df2.empty:
                    for num_col in ["HIP", "RAdeg", "DEdeg", "Vmag", "Plx", "pmRA", "pmDE", "B-V"]:
                        if num_col in df2.columns:
                            df2[num_col] = pd.to_numeric(df2[num_col], errors="coerce")
                    df2 = df2.dropna(subset=["HIP", "RAdeg", "DEdeg"]).copy()
                    df2["HIP"] = df2["HIP"].astype(int)
                    extra_frames.append(df2)
            if extra_frames:
                df = pd.concat([df] + extra_frames, ignore_index=True).drop_duplicates(subset=["HIP"])

        df["Vmag"] = df["Vmag"].fillna(6.5)
        df["is_naked_eye"] = df["Vmag"] <= 6.5
        df["is_cultural_vertex"] = df["HIP"].isin(referenced_hips)
        df = df[df["is_naked_eye"] | df["is_cultural_vertex"]].sort_values("Vmag").reset_index(drop=True)
        df.to_csv(cache_csv, index=False)
        return df

    print(f"[2/6] Loading cached Hipparcos I/239 photometry from {cache_csv.name}...")
    df = pd.read_csv(cache_csv)
    df["is_cultural_vertex"] = df["HIP"].isin(referenced_hips)
    df = df[df["is_naked_eye"] | df["is_cultural_vertex"]].reset_index(drop=True)
    return df


def fetch_hipparcos2_astrometry(target_hips: Set[int]) -> pd.DataFrame:
    cache_csv = RAW_DIR / "hipparcos2_i311.csv"
    if cache_csv.exists():
        print(f"[3/6] Loading cached Hipparcos New Reduction (I/311/hip2) from {cache_csv.name}...")
        return pd.read_csv(cache_csv)

    print("[3/6] Downloading Hipparcos New Reduction (I/311/hip2, van Leeuwen 2007) from CfA VizieR...")
    params = urllib.parse.urlencode(
        {
            "-source": "I/311/hip2",
            "-out.add": "_RAJ2000,_DEJ2000",
            "Hpmag": "<=6.9",
            "-out": "HIP,Plx,pmRA,pmDE,Hpmag",
            "-out.max": "25000",
        }
    )
    tsv = http_get_text(f"https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?{params}", timeout=60)
    df = parse_vizier_tsv(tsv).rename(
        columns={
            "_RAJ2000": "ra_hip2_j2000",
            "_DEJ2000": "dec_hip2_j2000",
            "Plx": "plx_hip2_mas",
            "pmRA": "pmra_hip2_masyr",
            "pmDE": "pmdec_hip2_masyr",
        }
    )
    for col in ["HIP", "ra_hip2_j2000", "dec_hip2_j2000", "plx_hip2_mas", "pmra_hip2_masyr", "pmdec_hip2_masyr"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["HIP", "ra_hip2_j2000", "dec_hip2_j2000"]).copy()
    df["HIP"] = df["HIP"].astype(int)

    missing = sorted(target_hips - set(df["HIP"].tolist()))
    if missing:
        extra = []
        for i in range(0, len(missing), 150):
            chunk = missing[i : i + 150]
            p2 = urllib.parse.urlencode(
                {
                    "-source": "I/311/hip2",
                    "-out.add": "_RAJ2000,_DEJ2000",
                    "HIP": ",".join(str(h) for h in chunk),
                    "-out": "HIP,Plx,pmRA,pmDE,Hpmag",
                    "-out.max": "500",
                }
            )
            tsv2 = http_get_text(f"https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?{p2}", timeout=45)
            df2 = parse_vizier_tsv(tsv2).rename(
                columns={
                    "_RAJ2000": "ra_hip2_j2000",
                    "_DEJ2000": "dec_hip2_j2000",
                    "Plx": "plx_hip2_mas",
                    "pmRA": "pmra_hip2_masyr",
                    "pmDE": "pmdec_hip2_masyr",
                }
            )
            if not df2.empty:
                for col in [
                    "HIP",
                    "ra_hip2_j2000",
                    "dec_hip2_j2000",
                    "plx_hip2_mas",
                    "pmra_hip2_masyr",
                    "pmdec_hip2_masyr",
                ]:
                    df2[col] = pd.to_numeric(df2[col], errors="coerce")
                df2 = df2.dropna(subset=["HIP", "ra_hip2_j2000", "dec_hip2_j2000"]).copy()
                df2["HIP"] = df2["HIP"].astype(int)
                extra.append(df2)
        if extra:
            df = pd.concat([df] + extra, ignore_index=True)

    df = df.drop_duplicates(subset=["HIP"]).reset_index(drop=True)
    df.to_csv(cache_csv, index=False)
    print(f"      Saved {len(df):,} Hipparcos-2 (I/311) astrometric solutions.")
    return df


def fetch_pulkovo_radial_velocities() -> pd.DataFrame:
    cache_csv = RAW_DIR / "pulkovo_iii252_rv.csv"
    if cache_csv.exists():
        print(f"[4/6] Loading cached Pulkovo Hipparcos Radial Velocities (III/252) from {cache_csv.name}...")
        return pd.read_csv(cache_csv)

    print("[4/6] Downloading Pulkovo Compilation of Hipparcos Radial Velocities (III/252/table8) from CfA VizieR...")
    params = urllib.parse.urlencode(
        {
            "-source": "III/252/table8",
            "-out": "HIP,RV",
            "-out.max": "40000",
        }
    )
    tsv = http_get_text(f"https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?{params}", timeout=60)
    df = parse_vizier_tsv(tsv).rename(columns={"RV": "rv_pulkovo_kms"})
    df["HIP"] = pd.to_numeric(df["HIP"], errors="coerce")
    df["rv_pulkovo_kms"] = pd.to_numeric(df["rv_pulkovo_kms"], errors="coerce")
    df = df.dropna(subset=["HIP", "rv_pulkovo_kms"]).drop_duplicates(subset=["HIP"]).copy()
    df["HIP"] = df["HIP"].astype(int)
    df.to_csv(cache_csv, index=False)
    print(f"      Saved {len(df):,} spectroscopic Hipparcos radial velocities (III/252).")
    return df


def fetch_yale_bsc() -> pd.DataFrame:
    cache_csv = RAW_DIR / "yale_bsc_v50_with_rv.csv"
    if cache_csv.exists():
        print(f"[5/6] Loading cached Yale Bright Star Catalog (with RadVel) from {cache_csv.name}...")
        return pd.read_csv(cache_csv)

    print("[5/6] Downloading Yale Bright Star Catalog (V/50/catalog, including RadVel) from CfA VizieR...")
    params = urllib.parse.urlencode(
        {
            "-source": "V/50/catalog",
            "-out": "HR,Name,HD,RAJ2000,DEJ2000,Vmag,pmRA,pmDE,RadVel",
            "-out.max": "10000",
        }
    )
    tsv = http_get_text(f"https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?{params}", timeout=90)
    df = parse_vizier_tsv(tsv)

    def parse_hms(s: str) -> float:
        parts = str(s).strip().split()
        if len(parts) < 3:
            return np.nan
        try:
            return 15.0 * (float(parts[0]) + float(parts[1]) / 60.0 + float(parts[2]) / 3600.0)
        except ValueError:
            return np.nan

    def parse_dms(s: str) -> float:
        parts = str(s).strip().split()
        if len(parts) < 3:
            return np.nan
        try:
            sign = -1.0 if parts[0].startswith("-") else 1.0
            return sign * (abs(float(parts[0])) + float(parts[1]) / 60.0 + float(parts[2]) / 3600.0)
        except ValueError:
            return np.nan

    df["HR"] = pd.to_numeric(df["HR"], errors="coerce")
    df["HD"] = pd.to_numeric(df.get("HD"), errors="coerce")
    df["Vmag"] = pd.to_numeric(df["Vmag"], errors="coerce")
    df["pmRA_bsc_arcsec"] = pd.to_numeric(df.get("pmRA"), errors="coerce")
    df["pmDE_bsc_arcsec"] = pd.to_numeric(df.get("pmDE"), errors="coerce")
    df["rv_bsc_kms"] = pd.to_numeric(df.get("RadVel"), errors="coerce")
    df["RA_bsc_deg"] = df["RAJ2000"].map(parse_hms)
    df["DE_bsc_deg"] = df["DEJ2000"].map(parse_dms)
    df = df.dropna(subset=["HR", "RA_bsc_deg", "DE_bsc_deg", "Vmag"]).copy()
    df["HR"] = df["HR"].astype(int)
    df.to_csv(cache_csv, index=False)
    print(
        f"      Saved {len(df):,} Yale BSC entries ({int(df['rv_bsc_kms'].notna().sum()):,} with spectroscopic RadVel)."
    )
    return df


def fetch_gaia_dr3_hipparcos_crossmatch(target_hips: Set[int]) -> pd.DataFrame:
    cache_csv = RAW_DIR / "gaia_dr3_hip_xmatch_full.csv"
    if cache_csv.exists():
        print(f"[6/6] Loading cached ESA Gaia DR3 cross-match from {cache_csv.name}...")
        return pd.read_csv(cache_csv)

    print("[6/6] Querying Official ESA Gaia DR3 TAP (gaiadr3.hipparcos2_best_neighbour, no magnitude cutoff)...")
    frames = []
    hip_ranges = [(1, 25000), (25001, 50000), (50001, 75000), (75001, 100000), (100001, 125000)]
    for h_lo, h_hi in hip_ranges:
        adql = (
            "SELECT g.source_id AS gaia_source_id, "
            "h.original_ext_source_id AS hip, "
            "g.ra AS ra_gaia_j2016, "
            "g.dec AS dec_gaia_j2016, "
            "g.parallax AS plx_gaia_mas, "
            "g.pmra AS pmra_gaia_masyr, "
            "g.pmdec AS pmdec_gaia_masyr, "
            "g.phot_g_mean_mag AS gmag_gaia, "
            "g.radial_velocity AS rv_gaia_kms "
            "FROM gaiadr3.hipparcos2_best_neighbour AS h "
            "JOIN gaiadr3.gaia_source AS g ON g.source_id = h.source_id "
            f"WHERE h.original_ext_source_id BETWEEN {h_lo} AND {h_hi}"
        )
        post_data = urllib.parse.urlencode(
            {
                "REQUEST": "doQuery",
                "LANG": "ADQL",
                "FORMAT": "csv",
                "MAXREC": "35000",
                "QUERY": adql,
            }
        ).encode("utf-8")
        csv_text = http_get_text(
            "https://gea.esac.esa.int/tap-server/tap/sync",
            data=post_data,
            timeout=75,
        )
        bdf = pd.read_csv(io.StringIO(csv_text))
        bdf.columns = [c.strip() for c in bdf.columns]
        if "hip" in bdf.columns:
            bdf = bdf.rename(columns={"hip": "HIP"})
        bdf["HIP"] = pd.to_numeric(bdf["HIP"], errors="coerce")
        bdf = bdf[bdf["HIP"].isin(target_hips)].copy()
        print(f"      Gaia HIP [{h_lo}..{h_hi}] matched to target catalog: {len(bdf):,} rows")
        frames.append(bdf)
    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=["HIP"]).sort_values("gmag_gaia").drop_duplicates(subset=["HIP"]).copy()
    df["HIP"] = df["HIP"].astype(int)
    df.to_csv(cache_csv, index=False)
    print(f"      Retrieved {len(df):,} official ESA Gaia DR3 <-> Hipparcos kinematic cross-matches.")
    return df


def merge_unified_catalog(
    hip_df: pd.DataFrame,
    hip2_df: pd.DataFrame,
    pulkovo_df: pd.DataFrame,
    bsc_df: pd.DataFrame,
    gaia_df: pd.DataFrame,
    referenced_hips: Set[int],
) -> pd.DataFrame:
    from scipy.spatial import cKDTree

    cat = (
        hip_df.merge(
            hip2_df[
                [
                    "HIP",
                    "ra_hip2_j2000",
                    "dec_hip2_j2000",
                    "plx_hip2_mas",
                    "pmra_hip2_masyr",
                    "pmdec_hip2_masyr",
                ]
            ],
            on="HIP",
            how="left",
        )
        .merge(pulkovo_df[["HIP", "rv_pulkovo_kms"]], on="HIP", how="left")
        .merge(gaia_df, on="HIP", how="left")
    )

    # Prefer Hipparcos-2 J2000 positions over I/239 when available before BSC matching
    ra_hip_base = cat["ra_hip2_j2000"].combine_first(cat["RAdeg"]).values
    dec_hip_base = cat["dec_hip2_j2000"].combine_first(cat["DEdeg"]).values

    def radec_to_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
        ra = np.deg2rad(ra_deg)
        dec = np.deg2rad(dec_deg)
        return np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])

    hip_xyz = radec_to_xyz(ra_hip_base, dec_hip_base)
    bsc_xyz = radec_to_xyz(bsc_df["RA_bsc_deg"].values, bsc_df["DE_bsc_deg"].values)
    tree = cKDTree(hip_xyz)
    chord_45 = 2.0 * math.sin(math.radians(45.0 / 3600.0) / 2.0)
    chord_180 = 2.0 * math.sin(math.radians(180.0 / 3600.0) / 2.0)
    dists, idxs = tree.query(bsc_xyz, distance_upper_bound=chord_180)

    hr_map: Dict[int, int] = {}
    name_map: Dict[int, str] = {}
    rv_bsc_map: Dict[int, float] = {}
    unmatched_bsc_rows = []
    for b_i, (d, h_i) in enumerate(zip(dists, idxs)):
        b_row = bsc_df.iloc[b_i]
        matched = False
        if h_i < len(cat) and np.isfinite(d):
            dv = abs(float(b_row["Vmag"]) - float(cat.iloc[h_i]["Vmag"]))
            if d <= chord_45 or dv <= 0.75:
                matched = True
                hip_id = int(cat.iloc[h_i]["HIP"])
                if hip_id not in hr_map:
                    hr_map[hip_id] = int(b_row["HR"])
                    nm = str(b_row.get("Name", "")).strip()
                    if nm and nm != "nan":
                        name_map[hip_id] = nm
                    if pd.notna(b_row.get("rv_bsc_kms")):
                        rv_bsc_map[hip_id] = float(b_row["rv_bsc_kms"])
        if not matched and float(b_row["Vmag"]) <= 6.5:
            unmatched_bsc_rows.append(
                {
                    "HIP": 200000 + int(b_row["HR"]),
                    "HR": int(b_row["HR"]),
                    "BayerName": str(b_row.get("Name", "")).strip(),
                    "RAdeg": float(b_row["RA_bsc_deg"]),
                    "DEdeg": float(b_row["DE_bsc_deg"]),
                    "Vmag": float(b_row["Vmag"]),
                    "Plx": np.nan,
                    "pmRA": float(b_row["pmRA_bsc_arcsec"]) * 1000.0
                    if pd.notna(b_row["pmRA_bsc_arcsec"])
                    else 0.0,
                    "pmDE": float(b_row["pmDE_bsc_arcsec"]) * 1000.0
                    if pd.notna(b_row["pmDE_bsc_arcsec"])
                    else 0.0,
                    "rv_bsc_fallback": float(b_row["rv_bsc_kms"]) if pd.notna(b_row.get("rv_bsc_kms")) else np.nan,
                    "is_naked_eye": True,
                    "is_cultural_vertex": False,
                }
            )

    cat["HR"] = cat["HIP"].map(hr_map)
    cat["BayerName"] = cat["HIP"].map(name_map).fillna("")
    cat["rv_bsc_mapped"] = cat["HIP"].map(rv_bsc_map)

    if unmatched_bsc_rows:
        cat = pd.concat([cat, pd.DataFrame(unmatched_bsc_rows)], ignore_index=True)

    # Hierarchical astrometry priority:
    # 1. ESA Gaia DR3 (gaiadr3.hipparcos2_best_neighbour)
    # 2. Hipparcos New Reduction (I/311/hip2, van Leeuwen 2007)
    # 3. Hipparcos Main Catalog (I/239) / Yale BSC fallback (for close visual binaries)
    pmra_best = (
        cat["pmra_gaia_masyr"]
        .combine_first(cat.get("pmra_hip2_masyr"))
        .combine_first(cat["pmRA"])
        .fillna(0.0)
    )
    pmdec_best = (
        cat["pmdec_gaia_masyr"]
        .combine_first(cat.get("pmdec_hip2_masyr"))
        .combine_first(cat["pmDE"])
        .fillna(0.0)
    )
    plx_best = (
        cat["plx_gaia_mas"]
        .combine_first(cat.get("plx_hip2_mas"))
        .combine_first(cat["Plx"])
        .fillna(5.0)
        .clip(lower=0.1)
    )

    # Hierarchical spectroscopic radial velocity priority:
    # 1. ESA Gaia DR3 RVS (`rv_gaia_kms`)
    # 2. Pulkovo Compilation of Hipparcos Radial Velocities (`III/252/table8`, Gontcharov 2006)
    # 3. Yale Bright Star Catalog (`V/50`, `RadVel`)
    rv_series = pd.to_numeric(cat.get("rv_gaia_kms"), errors="coerce")
    rv_series = rv_series.combine_first(pd.to_numeric(cat.get("rv_pulkovo_kms"), errors="coerce"))
    rv_series = rv_series.combine_first(pd.to_numeric(cat.get("rv_bsc_mapped"), errors="coerce"))
    if "rv_bsc_fallback" in cat.columns:
        rv_series = rv_series.combine_first(pd.to_numeric(cat.get("rv_bsc_fallback"), errors="coerce"))
    has_measured_rv = rv_series.notna()
    rv_best = rv_series.fillna(0.0)

    has_gaia_kin = cat["pmra_gaia_masyr"].notna() & cat["pmdec_gaia_masyr"].notna()
    has_hip2_kin = (~has_gaia_kin) & cat.get("pmra_hip2_masyr").notna()
    astrom_src = np.where(
        has_gaia_kin,
        "Gaia_DR3",
        np.where(has_hip2_kin, "Hipparcos2_I311", "Hipparcos1_BSC_Fallback"),
    )

    ra_fallback = cat["ra_hip2_j2000"].combine_first(cat["RAdeg"]).values
    dec_fallback = cat["dec_hip2_j2000"].combine_first(cat["DEdeg"]).values
    cos_dec = np.cos(np.deg2rad(dec_fallback)).clip(min=1e-4)
    ra_j2000 = np.where(
        cat["ra_gaia_j2016"].notna() & has_gaia_kin,
        cat["ra_gaia_j2016"].values - (16.0 * pmra_best.values / (3.6e6 * cos_dec)),
        ra_fallback,
    ) % 360.0
    dec_j2000 = np.where(
        cat["dec_gaia_j2016"].notna() & has_gaia_kin,
        cat["dec_gaia_j2016"].values - (16.0 * pmdec_best.values / 3.6e6),
        dec_fallback,
    ).clip(-89.9999, 89.9999)

    out = pd.DataFrame(
        {
            "star_id": cat["HIP"].astype(int),
            "hip_id": np.where(cat["HIP"] < 200000, cat["HIP"], np.nan),
            "hr_id": cat["HR"],
            "gaia_source_id": cat.get("gaia_source_id"),
            "name": cat["BayerName"].replace("nan", ""),
            "ra_j2000_deg": np.round(ra_j2000, 7),
            "dec_j2000_deg": np.round(dec_j2000, 7),
            "vmag": np.round(cat["Vmag"].astype(float), 3),
            "bv_color": pd.to_numeric(cat.get("B-V"), errors="coerce").round(3),
            "parallax_mas": np.round(plx_best.astype(float), 4),
            "pmra_masyr": np.round(pmra_best.astype(float), 4),
            "pmdec_masyr": np.round(pmdec_best.astype(float), 4),
            "rv_kms": np.round(rv_best.astype(float), 2),
            "has_measured_rv": has_measured_rv.astype(bool),
            "is_naked_eye": cat["Vmag"].astype(float) <= 6.5,
            "is_cultural_vertex": cat["HIP"].isin(referenced_hips),
            "astrometry_source": astrom_src,
        }
    ).sort_values("vmag").reset_index(drop=True)

    PROC_DIR.mkdir(parents=True, exist_ok=True)
    parquet_path = PROC_DIR / "stars_catalog.parquet"
    csv_path = PROC_DIR / "stars_catalog.csv"
    out.to_parquet(parquet_path, index=False)
    out.to_csv(csv_path, index=False)

    sha256 = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    parquet_sha256 = hashlib.sha256(parquet_path.read_bytes()).hexdigest()
    covered_cultural = len(referenced_hips & set(out["star_id"].tolist()))
    faint_df = out[~out["is_naked_eye"]]
    cult_df = out[out["is_cultural_vertex"]]

    manifest = {
        "stellarium_commit": PINNED_STELLARIUM_COMMIT,
        "total_stars": int(len(out)),
        "naked_eye_stars_v_le_6_5": int(out["is_naked_eye"].sum()),
        "faint_cultural_stars_v_gt_6_5": int(len(faint_df)),
        "faint_cultural_vmag_range": [
            round(float(faint_df["vmag"].min()), 3) if len(faint_df) else 0.0,
            round(float(faint_df["vmag"].max()), 3) if len(faint_df) else 0.0,
        ],
        "yale_bsc_matched_stars": int(out["hr_id"].notna().sum()),
        "unmatched_bsc_binary_fallbacks": int((out["star_id"] >= 200000).sum()),
        "gaia_dr3_kinematics_count": int((out["astrometry_source"] == "Gaia_DR3").sum()),
        "hipparcos2_i311_fallback_count": int((out["astrometry_source"] == "Hipparcos2_I311").sum()),
        "hipparcos1_bsc_fallback_count": int((out["astrometry_source"] == "Hipparcos1_BSC_Fallback").sum()),
        "measured_rv_count_all": int(out["has_measured_rv"].sum()),
        "measured_rv_fraction_all": round(float(out["has_measured_rv"].mean()), 4),
        "measured_rv_fraction_cultural_vertices": round(float(cult_df["has_measured_rv"].mean()), 4),
        "measured_rv_fraction_bright_v_le_3": round(float(out[out["vmag"] <= 3.0]["has_measured_rv"].mean()), 4),
        "cultural_vertices_referenced": int(len(referenced_hips)),
        "cultural_vertices_resolved": int(covered_cultural),
        "cultural_vertex_resolution_rate": round(covered_cultural / max(1, len(referenced_hips)), 5),
        "csv_sha256": sha256,
        "parquet_sha256": parquet_sha256,
    }
    (PROC_DIR / "catalog_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("      Catalog Manifest:", json.dumps(manifest, indent=2))
    return out


def main() -> None:
    repo_dir = ensure_stellarium_repo()
    referenced_hips = collect_referenced_hip_ids(repo_dir)
    hip_df = fetch_hipparcos_photometry_and_cultural(referenced_hips)
    target_hips = set(hip_df["HIP"].astype(int).tolist()) | referenced_hips
    hip2_df = fetch_hipparcos2_astrometry(target_hips)
    pulkovo_df = fetch_pulkovo_radial_velocities()
    bsc_df = fetch_yale_bsc()
    gaia_df = fetch_gaia_dr3_hipparcos_crossmatch(target_hips)
    merge_unified_catalog(hip_df, hip2_df, pulkovo_df, bsc_df, gaia_df, referenced_hips)


if __name__ == "__main__":
    main()
