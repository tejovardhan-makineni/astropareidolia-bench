# AstroPareidolia-Bench

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25616285.svg)](https://doi.org/10.5281/zenodo.25616285)

**A Multi-Cultural and Deep-Time Benchmark for Vertex-Constrained Shape Discovery on Celestial Point Clouds**  
*Target Venue: ACM SIGKDD 2027 — Datasets and Benchmarks Track (Cycle 2, Single-Blind)*

## Overview

Human civilizations have observed identical celestial point clouds and constructed distinct semantic line-graphs (for example, interpreting the southern ecliptic stars around Scorpius and Sagittarius as *The Teapot*, *Scorpius*, or *Manaiakalani / Māui's Fishhook*). **AstroPareidolia-Bench** formalizes **vertex-constrained multi-hypothesis shape discovery** across:

1. **Unified Naked-Eye & 3D Kinematic Star Catalog (`data/processed/stars_catalog.parquet`)**: `9,168` stars combining ESA Hipparcos (`I/239`), Hipparcos New Reduction (`I/311`, van Leeuwen 2007), Pulkovo Hipparcos Radial Velocities (`III/252`, Gontcharov 2006), Yale Bright Star Catalog (`V/50`), and official ESA Gaia DR3 astrometry (`parallax`, `pmRA`, `pmDec`, `RV`), providing `98.75%` measured spectroscopic radial velocities and `99.882%` cultural vertex coverage.
2. **Multi-Cultural Human Ground Truth (`data/processed/skycultures_asterisms.json`, `benchmark_patches.json`)**: `1,618` constellation and asterism line-graphs across `39` non-empty polyline collections (`38` Stellarium sky cultures at `commit 2d80ce70984c` plus `63` Western observational asterisms) grouped into `17` phylogenetic `culture_family` lineages and projected onto `169` target-agnostic $20^\circ \times 20^\circ$ and $35^\circ \times 35^\circ$ gnomonic sky patches (`2,756` ground-truth subgraph instances across `24` celestial sectors).
3. **Canonical Shape Prior Bank (`data/processed/quickdraw_templates.json`)**: `450` connected, planar Ramer–Douglas–Peucker medoid stick templates (`5–15` vertices) across `150` verified Google *Quick, Draw!* categories.
4. **Five Vertex-Locked Benchmark Model Families (`src/models/`)**:
   - `M1` & `M1s`: Perceptual Gestalt Heuristic (`MST / Gabriel Graph`) and Post-Hoc Semantic `M1 + SigLIP`
   - `M2`: Classical Geometric Registration (`Delaunay + RANSAC / Coherent Point Drift / Orthogonal Procrustes`)
   - `M3`: Combinatorial Graph Search (`MCTS + Genetic Subgraph Search`) + Contrastive VLMs (`CLIP-ViT-L/14`, `SigLIP-SO400M`)
   - `M4`: Multimodal LLMs — Open-Weight (`Qwen2.5-VL-3B-Instruct`, `SmolVLM-2.2B-Instruct`) and Frontier APIs (`Gemini-2.5-Pro`, `GPT-4o`) with Visual + Coordinate Prompting, Schema Failure & Vertex Hallucination Auditing
   - `M5`: **`AstroWeaver`** (Out-of-Cluster Cognate-Purged $E(2)$-Equivariant GNN Perceptual Link Predictor + Calibrated Diversity-Penalized Neuro-Symbolic Beam Search)

## Setup & One-Command Reproduction

```bash
pip install -r requirements.txt
chmod +x reproduce.sh
./reproduce.sh
```

## Repository Structure

- `src/data/` — Deterministic ingestion for Hipparcos/Hipparcos-2/Pulkovo/Yale/Gaia DR3, Stellarium Sky Cultures, and *Quick, Draw!* connected planar RDP medoids.
- `src/models/` — Vertex-locked model implementations (`M1`–`M5`) and non-circular calibrated VLM scorers.
- `src/eval/` — Full 169-patch `RQ1` LOCFO cultural recovery & 6 single-factor ablations, `RQ2` 3-held-out-judge blind pareidolia evaluation, `RQ3` 1026/2026/3026 CE precession & $\pm 50\text{ kyr}$ full-corpus $SO(2)$ topological half-life, and vector PDF figure generation.
- `human_eval/` — Participant-blinded 60-item forced-choice HTML/CSV/Google-Form replication kit plus anonymized `N = 22` human validation dataset (`human_survey_responses_n22.csv`, `1,320` paired judgments; `79.3%` decisive preference for `AstroWeaver` across `51/60` items; internal answer key stored separately in `results/`).
- `results/` — Reproducible JSON experiment logs and trained `AstroWeaver` checkpoints.
- `paper/` — ACM `sigconf` LaTeX manuscript (`main.tex`), official ACM PDF (`main.pdf`), ready-to-upload arXiv preprint source bundle (`arxiv_submission.zip`, generated reproducibly via `build_arxiv_zip.py` with `nonacm` + precompiled `main.bbl`), verified `references.bib`, and colorblind-safe vector figures (`figures/*.pdf`).
- `croissant.json` & `dataset_card.md` — Standalone MLCommons *Croissant 1.0* JSON-LD metadata and Gebru *Datasheets for Datasets* documentation.
- `LICENSE` — Three-tier component-level licensing (`MIT` code, `CC-BY-4.0` star catalog / target-agnostic patches / planar priors, and preserved upstream per-culture Stellarium licenses).
