#!/usr/bin/env python3
"""
Unit & Forensic Hygiene Verification Suite for AstroPareidolia-Bench.
Run via: python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import math
import unittest

import numpy as np
import torch

from src.models.common import (
    count_acute_angles,
    count_edge_crossings,
    edge_f1,
    edge_iou,
    validate_raw_vlm_edges,
)
from src.models.m1_gestalt import predict_m1_gestalt
from src.models.m5_astroweaver import (
    AstroEGNNLinkPredictor,
    predict_egnn_link_probs,
)
from src.models.vlm_scorers import ContrastiveConceptScorer


def make_synthetic_patch(n_stars: int = 18) -> dict:
    rng = np.random.default_rng(123)
    xy = rng.uniform(-0.85, 0.85, size=(n_stars, 2))
    vmag = np.sort(rng.uniform(1.2, 5.8, size=n_stars))
    stars = [
        {
            "local_id": i,
            "hip_id": 1000 + i,
            "ra_deg": 180.0 + float(xy[i, 0]) * 5.0,
            "dec_deg": 20.0 + float(xy[i, 1]) * 5.0,
            "x_deg": float(xy[i, 0]) * 10.0,
            "y_deg": float(xy[i, 1]) * 10.0,
            "x_norm": float(xy[i, 0]),
            "y_norm": float(xy[i, 1]),
            "vmag": float(vmag[i]),
        }
        for i in range(n_stars)
    ]
    return {
        "patch_id": "test_patch",
        "fov_deg": 20.0,
        "center_ra_deg": 180.0,
        "center_dec_deg": 20.0,
        "num_stars": n_stars,
        "stars": stars,
        "ground_truths": [],
    }


class TestAstroPareidoliaIntegrity(unittest.TestCase):
    def test_exact_e2_equivariance_invariance(self) -> None:
        torch.manual_seed(7)
        model = AstroEGNNLinkPredictor(node_in_dim=6, edge_in_dim=9, hidden_dim=32, num_layers=3).eval()
        patch = make_synthetic_patch(16)
        e1, p1, _ = predict_egnn_link_probs(model, patch)

        # Apply arbitrary 2D rotation + mirror reflection + translation
        angle = 2.194
        rot = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        refl = np.array([[-1.0, 0.0], [0.0, 1.0]])
        Q = rot @ refl
        shift = np.array([0.42, -0.31])

        patch2 = dict(patch)
        stars2 = []
        for s in patch["stars"]:
            pt = np.array([s["x_norm"], s["y_norm"]]) @ Q + shift
            s2 = dict(s)
            s2["x_norm"] = float(pt[0])
            s2["y_norm"] = float(pt[1])
            stars2.append(s2)
        patch2["stars"] = stars2

        e2, p2, _ = predict_egnn_link_probs(model, patch2)
        self.assertEqual(e1, e2)
        max_diff = float(np.max(np.abs(p1 - p2)))
        self.assertLess(max_diff, 1e-5, f"E(2) invariance violated: max_diff={max_diff}")

    def test_planarity_and_acute_angle_detectors(self) -> None:
        # Unit square: diagonals (0,2) and (1,3) cross once; perimeter has 0 crossings
        coords = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
        self.assertEqual(count_edge_crossings(coords, [(0, 1), (1, 2), (2, 3), (0, 3)]), 0)
        self.assertEqual(count_edge_crossings(coords, [(0, 2), (1, 3)]), 1)

        # Acute angle < 20 deg at origin
        acute_coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 0.15]])  # atan(0.15) = 8.53 deg
        self.assertEqual(count_acute_angles(acute_coords, [(0, 1), (0, 2)], min_deg=20.0), 1)
        self.assertEqual(count_acute_angles(coords, [(0, 1), (0, 3)], min_deg=20.0), 0)

    def test_vertex_lock_and_vlm_hallucination_counter(self) -> None:
        # 5 stars (1..5): [1,2] valid, [2,2] self-loop invalid, [1,9] out-of-range invalid, [2,1] duplicate invalid
        raw = [[1, 2], [2, 2], [1, 9], [2, 1], [3, 5]]
        valid, n_inv, n_tot = validate_raw_vlm_edges(raw, num_stars=5, one_indexed=True)
        self.assertEqual(n_tot, 5)
        self.assertEqual(n_inv, 3)
        self.assertEqual(valid, [(0, 1), (2, 4)])

        patch = make_synthetic_patch(20)
        preds = predict_m1_gestalt(patch, top_k=5)
        for pr in preds:
            for u, v in pr["edges"]:
                self.assertTrue(0 <= u < 20 and 0 <= v < 20 and u != v)

    def test_heldout_judge_hygiene_guard(self) -> None:
        # Instantiating a held-out RQ2 cross-judge without explicit allow_heldout_judge=True MUST fail
        with self.assertRaises(ValueError):
            ContrastiveConceptScorer("judge_metaclip", ["teapot", "bear"], allow_heldout_judge=False)

    def test_so2_procrustes_chirality_and_m4_json_separation(self) -> None:
        from src.eval.run_rq2_novel_pareidolia import map_human_concept_to_150
        from src.models.m2_registration import fit_similarity_2d
        from src.models.m4_multimodal_llm import parse_vlm_json_response

        # Asymmetric L-shape reflected across X: SO(2) must keep det(R) == +1 and non-zero residual
        src = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [0.2, 0.8]])
        dst_mirror = src.copy()
        dst_mirror[:, 0] *= -1.0
        _, R_so2, _ = fit_similarity_2d(src, dst_mirror, allow_reflection=False)
        self.assertAlmostEqual(float(np.linalg.det(R_so2)), 1.0, places=5)

        # Malformed/empty JSON must record json_parse_failed=1.0 and invalid_edge_rate=0.0 (no conflation!)
        shapes, diag = parse_vlm_json_response("unparseable non-json text", num_stars=20)
        self.assertEqual(shapes, [])
        self.assertEqual(diag["json_parse_failed"], 1.0)
        self.assertEqual(diag["invalid_edge_rate"], 0.0)

        # Lexical mapper must map Scorpius -> scorpion and reject mythological Cassiopeia as non-concrete
        vocab = ["scorpion", "rhinoceros", "cactus", "cow", "squirrel", "swan"]
        cat1, _, ok1 = map_human_concept_to_150("Scorpius", vocab, sem_sim=None)
        self.assertEqual(cat1, "scorpion")
        self.assertTrue(ok1)
        _, _, ok2 = map_human_concept_to_150("Cassiopeia", vocab, sem_sim=None)
        self.assertFalse(ok2)

    def test_frontier_api_offline_cache_determinism(self) -> None:
        import json
        import os
        from pathlib import Path
        from src.models.m4_multimodal_llm import evaluate_frontier_api_m4_on_patches

        root = Path(__file__).resolve().parents[1]
        patches = json.loads((root / "data/processed/benchmark_patches.json").read_text())["patches"][:3]
        # Verify cached frontier evaluations load deterministically offline with zero API keys set
        old_g = os.environ.pop("GEMINI_API_KEY", None)
        old_o = os.environ.pop("OPENAI_API_KEY", None)
        try:
            gem_cache = evaluate_frontier_api_m4_on_patches(
                patches, "gemini", "gemini-2.5-pro", root / "results/m4_cache_v2_m4c_gemini_25_pro.json"
            )
            oai_cache = evaluate_frontier_api_m4_on_patches(
                patches, "openai", "gpt-4o-2024-11-20", root / "results/m4_cache_v2_m4d_gpt_4o.json"
            )
            self.assertEqual(len(gem_cache), 169)
            self.assertEqual(len(oai_cache), 169)
        finally:
            if old_g is not None:
                os.environ["GEMINI_API_KEY"] = old_g
            if old_o is not None:
                os.environ["OPENAI_API_KEY"] = old_o

    def test_human_survey_n22_reproducibility(self) -> None:
        from src.eval.score_google_form import score_survey_csv

        res = score_survey_csv()
        self.assertEqual(res["num_participants"], 22)
        self.assertEqual(res["total_paired_judgments"], 1320)
        self.assertEqual(res["missing_responses"], 0)
        self.assertEqual(res["astroweaver_wins"], 776)
        self.assertEqual(res["human_cultural_wins"], 203)
        self.assertEqual(res["ties"], 341)
        self.assertEqual(res["raters_preferring_astroweaver"], 22)
        self.assertEqual(res["items_with_astroweaver_majority_of_60"], 51)


if __name__ == "__main__":
    unittest.main()
