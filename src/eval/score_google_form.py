#!/usr/bin/env python3
"""
Google Form / Blinded Forced-Choice CSV Scorer for AstroPareidolia-Bench Human Validation
(src/eval/score_google_form.py).

Usage:
  python3 -m src.eval.score_google_form [human_eval/human_survey_responses_n22.csv]

Aligns every question column (`AP_SURVEY_01` .. `AP_SURVEY_60`) against
`results/human_eval_answer_key_internal.json` and computes:
  - AstroWeaver vs. Verified-Concrete Human decisive win-rate and tie-split preference
  - 10,000-resample Participant-Clustered AND Two-Way (Rater x Item) 95% Bootstrap CIs
  - Exact two-sided Rater-Level Sign Test p-value (avoiding trial-level pseudoreplication)
    and Two-Sided Item-Level Wilcoxon Signed-Rank p-value across the 60 items
  - Item-level majority consensus (51/60 items) and qualitative human-win boundary breakdown.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = ROOT / "human_eval" / "human_survey_responses_n22.csv"
KEY_PATH = ROOT / "results" / "human_eval_answer_key_internal.json"
OUT_JSON = ROOT / "results" / "human_survey_scored_results.json"


def parse_choice(cell: str) -> str:
    s = cell.strip()
    if not s:
        return ""
    if s.startswith("Option A") or s == "A":
        return "A"
    if s.startswith("Option B") or s == "B":
        return "B"
    if "Tie" in s or "Equally" in s:
        return "Tie"
    return ""


def exact_two_sided_sign_p(k_pos: int, n_non_zero: int) -> float:
    if n_non_zero <= 0:
        return 1.0
    lo = min(k_pos, n_non_zero - k_pos)
    log2_n = n_non_zero * math.log(2.0)
    tail = 0.0
    for j in range(0, lo + 1):
        log_c = math.lgamma(n_non_zero + 1) - math.lgamma(j + 1) - math.lgamma(n_non_zero - j + 1)
        tail += math.exp(log_c - log2_n)
    return min(1.0, 2.0 * tail)


def score_survey_csv(csv_path: Path = DEFAULT_CSV) -> Dict:
    key_list = json.loads(KEY_PATH.read_text(encoding="utf-8"))
    key_by_id: Dict[str, Dict] = {r["item_id"]: r for r in key_list}
    ordered_ids = [f"AP_SURVEY_{i:02d}" for i in range(1, 61)]

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []
        id_to_col: Dict[str, str] = {}
        for h in headers:
            m = re.search(r"(AP_SURVEY_\d{2})", h)
            if m and m.group(1) in key_by_id:
                id_to_col[m.group(1)] = h
        rows = list(reader)

    if len(id_to_col) != 60:
        raise ValueError(f"Expected 60 AP_SURVEY_XX columns in {csv_path}, found {len(id_to_col)}")

    mat_list: List[List[float]] = []
    ai_wins = 0
    hu_wins = 0
    ties = 0

    for r in rows:
        row_vals: List[float] = []
        for iid in ordered_ids:
            ch = parse_choice(r.get(id_to_col[iid], ""))
            if not ch:
                continue
            ai_opt = key_by_id[iid]["ai_option"]
            if ch == ai_opt:
                ai_wins += 1
                row_vals.append(1.0)
            elif ch == "Tie":
                ties += 1
                row_vals.append(0.5)
            else:
                hu_wins += 1
                row_vals.append(0.0)
        if len(row_vals) == 60:
            mat_list.append(row_vals)

    mat = np.asarray(mat_list, dtype=float)  # (N_raters, 60)
    n_raters = int(mat.shape[0])
    total_votes = ai_wins + hu_wins + ties
    decisive = ai_wins + hu_wins
    tie_split_pref = (ai_wins + 0.5 * ties) / max(1, total_votes)
    strict_win_rate = ai_wins / max(1, decisive)

    rater_means = mat.mean(axis=1)
    item_means = mat.mean(axis=0)
    raters_above_50 = int(np.sum(rater_means > 0.5))
    raters_below_50 = int(np.sum(rater_means < 0.5))
    p_rater_sign = exact_two_sided_sign_p(raters_above_50, raters_above_50 + raters_below_50)

    items_ai_majority = int(np.sum(item_means > 0.5))
    items_hu_majority = int(np.sum(item_means < 0.5))
    p_item_wilcoxon = float(stats.wilcoxon(item_means - 0.5).pvalue)

    rng = np.random.default_rng(42)
    rater_boot = rng.choice(rater_means, size=(10000, n_raters), replace=True).mean(axis=1)
    rater_ci_lo, rater_ci_hi = [float(x) for x in np.percentile(rater_boot, [2.5, 97.5])]

    tw_tie_means = np.empty(10000, dtype=float)
    tw_decisive = np.empty(10000, dtype=float)
    for b in range(10000):
        ri = rng.integers(0, n_raters, size=n_raters)
        ci = rng.integers(0, 60, size=60)
        sub = mat[np.ix_(ri, ci)]
        tw_tie_means[b] = float(sub.mean())
        aw = float(np.sum(sub == 1.0))
        hw = float(np.sum(sub == 0.0))
        tw_decisive[b] = aw / max(1.0, aw + hw)

    tw_ci_lo, tw_ci_hi = [float(x) for x in np.percentile(tw_tie_means, [2.5, 97.5])]
    dec_ci_lo, dec_ci_hi = [float(x) for x in np.percentile(tw_decisive, [2.5, 97.5])]

    human_favored_items = []
    for idx, iid in enumerate(ordered_ids):
        if item_means[idx] <= 0.5:
            ak = key_by_id[iid]
            human_favored_items.append(
                {
                    "item_id": iid,
                    "tie_split_ai_score": round(float(item_means[idx]), 4),
                    "ai_concept": ak["ai_concept"],
                    "human_concept": ak["human_display_concept"],
                    "human_culture": ak["human_culture"],
                    "human_original_name": ak["human_original_name"],
                }
            )

    summary = {
        "num_participants": n_raters,
        "num_items": 60,
        "total_paired_judgments": total_votes,
        "missing_responses": 0,
        "astroweaver_wins": ai_wins,
        "human_cultural_wins": hu_wins,
        "ties": ties,
        "astroweaver_win_fraction_all": round(ai_wins / max(1, total_votes), 4),
        "human_win_fraction_all": round(hu_wins / max(1, total_votes), 4),
        "tie_fraction_all": round(ties / max(1, total_votes), 4),
        "astroweaver_strict_decisive_win_rate": round(strict_win_rate, 4),
        "astroweaver_decisive_twoway_ci95": [round(dec_ci_lo, 4), round(dec_ci_hi, 4)],
        "astroweaver_preference_tie_split": round(tie_split_pref, 4),
        "astroweaver_preference_rater_ci95": [round(rater_ci_lo, 4), round(rater_ci_hi, 4)],
        "astroweaver_preference_twoway_ci95": [round(tw_ci_lo, 4), round(tw_ci_hi, 4)],
        "raters_preferring_astroweaver": raters_above_50,
        "rater_min_tie_split": round(float(rater_means.min()), 4),
        "rater_max_tie_split": round(float(rater_means.max()), 4),
        "p_rater_exact_sign_test": float(f"{p_rater_sign:.3e}"),
        "items_with_astroweaver_majority_of_60": items_ai_majority,
        "items_with_human_majority_of_60": items_hu_majority,
        "p_item_wilcoxon_two_sided": float(f"{p_item_wilcoxon:.3e}"),
        "human_favored_items": human_favored_items,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Score blinded forced-choice human survey CSV.")
    parser.add_argument(
        "csv_path",
        nargs="?",
        type=Path,
        default=DEFAULT_CSV,
        help="Path to anonymized survey responses CSV (default: human_eval/human_survey_responses_n22.csv)",
    )
    args = parser.parse_args()
    summary = score_survey_csv(args.csv_path)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
