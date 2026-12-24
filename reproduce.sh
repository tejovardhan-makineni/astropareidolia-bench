#!/usr/bin/env bash
# ==============================================================================
# AstroPareidolia-Bench — 1-Command Reproducible Pipeline (KDD 2027 D&B Track)
# Reproduces:
#   1. Unit & Forensic Hygiene Tests (E(2) invariance, SO(2) chirality, Vertex-Lock, Judge Guard)
#   2. Live Astronomical Catalogs (Hipparcos I/239 + Hipparcos-2 I/311 + Pulkovo III/252 RVs + Yale BSC + ESA Gaia DR3 TAP)
#   3. Multi-Cultural Sky Patches (39 Non-Empty Sky-Culture Collections across 17 Lineages -> 169 Gnomonic Patches)
#   4. 150-Category Connected Planar Google Quick, Draw! RDP Medoid Stick Template Bank (450 Templates)
#   5. Full 169-Patch RQ1 Cultural Recovery, Psychophysical Quality, M1..M5 & 6 De-Confounded Ablations
#   6. Full 169-Patch RQ2 Blind 3-Judge Novel Pareidolia Audit + Blinded 60-Item Human Survey Kit
#   7. RQ3 1026/2026/3026 CE Precession & +/-50 kyr Full-Corpus SO(2) Topological Half-Life
#   8. Publication Vector PDF Figures (paper/figures/*.pdf) & 2-Column Manuscript Preview PDF
# ==============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

export HF_HUB_DISABLE_XET=1
export PYTHONHASHSEED=42

echo "[1/8] Running Unit & Forensic Hygiene Tests..."
python3 -m unittest discover -s tests -v

echo "[2/8] Building Unified Hipparcos / Hipparcos-2 / Pulkovo RV / Yale BSC / ESA Gaia DR3 Star Catalog..."
python3 -u src/data/build_star_catalog.py

echo "[3/8] Ingesting Stellarium Sky Cultures (commit 2d80ce70984c) & Building 169 Gnomonic Patches..."
python3 -u src/data/build_skycultures.py

echo "[4/8] Building 150-Category Connected Planar Quick, Draw! RDP Medoid Stick Templates..."
python3 -u src/data/build_quickdraw_priors.py

echo "[5/8] Executing Full 169-Patch RQ1 Cross-Cultural Recovery (M1, M1s, M2, M3a, M3b, M4a..M4d, M5 + 6 Ablations)..."
python3 -u -m src.eval.run_rq1_culture_recovery --max-per-scale 100 --skip-m4
python3 -u -c '
import json; from pathlib import Path
from src.eval.run_rq1_culture_recovery import select_eval_patches
from src.models.m4_multimodal_llm import evaluate_m4_on_patches
eval_p = select_eval_patches(json.loads(Path("data/processed/benchmark_patches.json").read_text())["patches"], 100)
evaluate_m4_on_patches(eval_p, "Qwen/Qwen2.5-VL-3B-Instruct", Path("results/m4_cache_v2_m4a_qwen25_vl_3b.json"), True, 5)
'
python3 -u -c '
import json; from pathlib import Path
from src.eval.run_rq1_culture_recovery import select_eval_patches
from src.models.m4_multimodal_llm import evaluate_m4_on_patches
eval_p = select_eval_patches(json.loads(Path("data/processed/benchmark_patches.json").read_text())["patches"], 100)
evaluate_m4_on_patches(eval_p, "Qwen/Qwen2.5-VL-3B-Instruct", Path("results/m4_cache_v2_m4a_qwen25_vl_3b_visonly.json"), False, 5)
'
python3 -u -c '
import json; from pathlib import Path
from src.eval.run_rq1_culture_recovery import select_eval_patches
from src.models.m4_multimodal_llm import evaluate_m4_on_patches
eval_p = select_eval_patches(json.loads(Path("data/processed/benchmark_patches.json").read_text())["patches"], 100)
evaluate_m4_on_patches(eval_p, "HuggingFaceTB/SmolVLM-Instruct", Path("results/m4_cache_v2_m4b_smolvlm_2b.json"), True, 5)
'
python3 -u -m src.eval.run_rq1_culture_recovery --max-per-scale 100

echo "[6/8] Executing RQ2 3-Judge Blind Novel Pareidolia Audit & Scoring N=22 Blinded Human Survey..."
python3 -u -m src.eval.run_rq2_novel_pareidolia
python3 -u -m src.eval.score_google_form

echo "[7/8] Executing RQ3 1026/2026/3026 CE Precession & +/-50 kyr Full-Corpus SO(2) Proper-Motion Drift..."
python3 -u -m src.eval.run_rq3_spatiotemporal_drift

echo "[8/8] Generating Publication Vector Figures (paper/figures/*.pdf) & Compiling Official ACM Manuscript..."
python3 -u -m src.eval.generate_figures
if command -v tectonic >/dev/null 2>&1; then
  (cd paper && tectonic main.tex)
elif command -v pdflatex >/dev/null 2>&1; then
  (cd paper && pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex)
fi
python3 paper/build_arxiv_zip.py

echo "[DONE] All datasets, results/ JSON logs, human_eval/ survey kit, paper/figures/ PDFs, paper/main.pdf, and paper/arxiv_submission.zip reproduced."
