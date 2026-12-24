# Dataset Card: AstroPareidolia-Bench (Datasheet & MLCommons Croissant 1.0)

**Dataset Name**: `AstroPareidolia-Bench`  
**Version**: `1.1.0` (January 2027 ACM SIGKDD Datasets & Benchmarks Release)  
**License (Component-Level)**:
- **Benchmark Code & Evaluation Suite (`src/`, `tests/`, `reproduce.sh`)**: `MIT` (`https://opensource.org/licenses/MIT`)
- **Benchmark Metadata, Target-Agnostic Patch Schemas, Unified Star Catalog & Planar *Quick, Draw!* Stick Priors (`catalog_manifest.json`, `stars_catalog.csv`/`.parquet`, `quickdraw_templates.json`, and patch-definition metadata in `benchmark_patches.json`)**: `CC-BY-4.0` (`https://creativecommons.org/licenses/by/4.0/`)
- **Multi-Cultural Sky-Polyline Corpus (`skycultures_asterisms.json` and embedded `ground_truths` in `benchmark_patches.json`)**: Governed strictly by preserved upstream per-culture open licenses from `Stellarium/stellarium-skycultures` (`commit 2d80ce70984c`) recorded verbatim in `$.cultures[*].license` (`23` `CC-BY-SA-4.0`/`2.0`, `10` `GPL-2.0-or-later`, `3` `CC-BY-ND-4.0`, `1` `CC-BY-NC-4.0`, `2` `Public Domain`); upstream copyleft/ShareAlike/non-derivative traditions are never re-licensed under `CC-BY-4.0`.

---

## Part I — Datasheets for Datasets (Gebru et al., 2021)

### 1. Motivation
- **For what purpose was the dataset created?**
  `AstroPareidolia-Bench` benchmarks **vertex-constrained multi-hypothesis geometric shape discovery** (computational pareidolia) on real 3D/spherical celestial point clouds across diverse human astronomical traditions and astronomical deep time. Unlike 2D natural-image pareidolia or single-label graph link prediction, identical star fields support multiple valid, culturally grounded semantic line-graphs while strictly prohibiting hallucinated Steiner vertices in empty space.
- **Who created the dataset and on behalf of which entity?**
  Created by the authors for the ACM SIGKDD 2027 Datasets and Benchmarks Track.

### 2. Composition
- **What do the instances that comprise the dataset represent?**
  The benchmark comprises four relationally linked layers:
  1. **Unified Naked-Eye & Kinematic Star Catalog (`data/processed/stars_catalog.parquet` / `.csv`)**: `9,168` unique physical stars combining Johnson $V$ and $B-V$ photometry from the ESA Hipparcos Main Catalog (`I/239/hip_main`, `8,972` naked-eye stars with $V \le 6.5$ plus `196` fainter cultural vertices spanning $6.51 \le V \le 9.73$), cross-matched against:
     - **ESA Gaia Data Release 3 (`gaiadr3.hipparcos2_best_neighbour`)**: `7,082` direct micro-arcsecond parallax, proper-motion, and Gaia RVS solutions;
     - **Hipparcos New Reduction (`I/311/hip2`, van Leeuwen 2007)**: `1,984` astrometric solutions for bright CCD-saturated or multiple stars;
     - **Yale Bright Star Catalog (`V/50/catalog`) & Pulkovo Hipparcos Radial Velocities (`III/252/table8`, Gontcharov 2006)**: `8,436` matched HR entries (`102` close visual binary BSC entries), providing **`9,053 / 9,168` (`98.75%`) measured spectroscopic radial velocities** (`98.89%` across cultural vertices; `99.44%` across bright stars $V \le 3.0$) and resolving `99.882%` (`2,529 / 2,532`) of all non-helper Hipparcos vertices referenced across human sky cultures.
  2. **Multi-Cultural Human Constellation & Asterism Corpus (`data/processed/skycultures_asterisms.json`)**: `1,618` deduplicated human celestial line-graphs (`1,196` with $|E| \ge 3$; `1,011` with $|E| \ge 4$) across `39` non-empty polyline collections (`38` open-source Stellarium sky-culture directories at pinned `commit 2d80ce70984c`—excluding raster-only dark-cloud `kamilaroi`—plus `63` documented non-ray-helper Western observational asterisms in `western_asterisms`), grouped into `17` phylogenetic `culture_family` lineages (placing cognate modern IAU `chinese_contemporary`, Ptolemaic `arabic_al-sufi`, and `western_asterisms` inside `greco_roman_western`, and Chinese-derived `japanese_moon_stations` inside `sinosphere`) to prevent cross-lineage split leakage.
  3. **Multi-Scale Target-Agnostic Gnomonic Benchmark Sky Patches (`data/processed/benchmark_patches.json`)**: `169` standardized overlapping tangent-plane sky patches (`74` fine $20^\circ \times 20^\circ$ patches with $V \le 6.25$, mean `60.84` stars and `10.38` cultural ground-truth subgraphs/patch; `95` wide $35^\circ \times 35^\circ$ patches with $V \le 5.85$, mean `85.38` stars and `20.93` cultural ground-truth subgraphs/patch), totaling `2,756` patch-level multi-cultural ground-truth subgraph instances partitioned into `24` disjoint celestial sectors (`sky_cluster_id`) for block-bootstrap statistical inference. Patch star selection uses pure apparent magnitude thresholds with **zero conditioning on ground-truth vertex membership**.
  4. **Canonical Connected Planar Stick-Shape Prior Bank (`data/processed/quickdraw_templates.json`)**: `450` Ramer–Douglas–Peucker (RDP) simplified, `100.0%` connected, `100.0%` planar (`0` crossings) feature-space medoid stick templates (`5–15` vertices, mean `10.17` vertices and `9.72` edges) spanning `150` verified concrete categories from Google *Quick, Draw!*.
- **Are there any errors, sources of noise, or redundancies in the dataset?**
  Three retired Hipparcos identifiers out of `2,532` (`55203, 78727, 115125`, `0.12%`) lack valid coordinates in `I/239`/`I/311` and are excluded during edge canonicalization. Duplicate multi-panel polylines (`western_rey`) and synthetic navigation guide rays (`is_ray_helper: true`) are deterministically stripped.
- **Does the dataset contain confidential, personal, or offensive data?**
  Zero personal data or PII is present (`0` personally identifiable records). Cultural and Indigenous sky traditions are ingested exclusively from open-access, community-documented repositories in `stellarium-skycultures`, respecting upstream exclusions of restricted ceremonial star lore. The companion `human_eval/` directory provides both the participant-blinded 60-item forced-choice HTML/CSV/Google-Form replication kit and the anonymized `N = 22` participant response matrix (`human_eval/human_survey_responses_n22.csv`, `1,320` paired forced-choice judgments using synthetic IDs `P01..P22` with zero timestamps, emails, or PII; internal answer key stored separately under `results/`).

### 3. Collection Process & Preprocessing
- `src/data/build_star_catalog.py`: Pins `Stellarium/stellarium-skycultures` (`2d80ce70984c`), queries CfA VizieR (`I/239/hip_main`, `I/311/hip2`, `III/252/table8`, `V/50/catalog`) and ESA Gaia DR3 TAP (`gea.esac.esa.int/tap-server/tap/sync`), propagates all coordinates to canonical ICRS J2000.0, and writes SHA-256 checksums (`catalog_manifest.json`).
- `src/data/build_skycultures.py`: Canonicalizes undirected Hipparcos edge lists, assigns `17` phylogenetic `culture_family` tags and `24` spatial `sky_cluster_id` sectors, and projects `(RA, Dec)` onto East-left, North-up gnomonic tangent planes in intermediate degrees.
- `src/data/build_quickdraw_priors.py`: Streams recognized drawings from `storage.googleapis.com/quickdraw_dataset/full/simplified/*.ndjson`, applies adaptive RDP simplification + non-crossing component bridging, and selects 3 complexity-stratified medoid prototypes per category.

### 4. Uses, Distribution, and Maintenance
- **Recommended tasks**: Multi-hypothesis geometric graph discovery, vertex-constrained VLM spatial reasoning evaluation, equivariant GNN perceptual link prediction, cognitive pareidolia modeling, and deep-time astrometric topology survival analysis.
- **Unrecommended uses**: Treating 2D stick-figure abstractions as substitutes for living Indigenous oral narratives, ecological calendars, or ceremonial star knowledge, or redistributing `skycultures_asterisms.json` without preserving per-culture `CC-BY-SA` / `GPL-2.0-or-later` / `CC-BY-ND` / `CC-BY-NC` notices in `$.cultures[*].license`.
- **Licensing & Archival Distribution**: Component-level licensing separates `MIT` benchmark code and `CC-BY-4.0` star-catalog / sky-patch / *Quick, Draw!* stick-prior artifacts from unmodified upstream Stellarium cultural polylines (`CC-BY-SA-4.0`/`2.0`, `GPL-2.0-or-later`, `CC-BY-ND-4.0`, `CC-BY-NC-4.0`, `Public Domain`). Public release artifacts and Croissant 1.0 metadata are distributed at `https://github.com/tejovardhan-makineni/astropareidolia-bench`.
- **Reproducibility**: Full 1-command rebuild via `./reproduce.sh` with pinned dependencies in `requirements.txt`.

---

## Part II — MLCommons Croissant 1.0 Metadata (`application/ld+json`)

```json
{
  "@context": {
    "@language": "en",
    "@vocab": "https://schema.org/",
    "cr": "http://mlcommons.org/croissant/",
    "dct": "http://purl.org/dc/terms/",
    "sc": "https://schema.org/"
  },
  "@type": "sc:Dataset",
  "name": "AstroPareidolia-Bench",
  "version": "1.1.0",
  "url": "https://github.com/tejovardhan-makineni/astropareidolia-bench",
  "sameAs": "https://doi.org/10.5281/zenodo.25616285",
  "description": "Multi-cultural and deep-time benchmark for vertex-constrained multi-hypothesis shape discovery on celestial point clouds, uniting 9,168 Hipparcos/Hipparcos-2/Pulkovo/Yale/Gaia DR3 stars (98.75% measured spectroscopic radial velocities), 39 non-empty sky-culture polyline collections (1,618 asterisms across 17 phylogenetic lineages), 169 target-agnostic multi-scale gnomonic sky patches (2,756 ground-truth instances across 24 sky sectors), and 450 connected planar Quick, Draw! medoid stick priors across 150 categories. Component-level licensing applies: MIT for benchmark code; CC-BY-4.0 for unified star catalog, target-agnostic patch metadata, and Quick, Draw! stick templates; and preserved upstream per-culture licenses (CC-BY-SA-4.0/2.0, GPL-2.0-or-later, CC-BY-ND-4.0, CC-BY-NC-4.0, Public Domain) for Stellarium sky-culture polylines.",
  "license": [
    "https://creativecommons.org/licenses/by/4.0/",
    "https://opensource.org/licenses/MIT",
    "https://creativecommons.org/licenses/by-sa/4.0/",
    "https://www.gnu.org/licenses/old-licenses/gpl-2.0.html",
    "https://creativecommons.org/licenses/by-nd/4.0/",
    "https://creativecommons.org/licenses/by-nc/4.0/"
  ],
  "creditText": "Code: MIT. Benchmark metadata, patch schemas, unified Hipparcos/Gaia DR3 catalog, and Quick, Draw! medoid templates: CC-BY-4.0. Multi-cultural polylines (skycultures_asterisms.json): preserved upstream Stellarium per-culture licenses (CC-BY-SA-4.0/2.0, GPL-2.0-or-later, CC-BY-ND-4.0, CC-BY-NC-4.0, Public Domain) in $.cultures[*].license.",
  "dct:conformsTo": "http://mlcommons.org/croissant/1.0",
  "keywords": [
    "computational pareidolia",
    "celestial point clouds",
    "cultural astronomy",
    "equivariant graph neural networks",
    "vision-language models",
    "Gaia DR3",
    "multi-hypothesis structured prediction"
  ],
  "distribution": [
    {
      "@type": "cr:FileObject",
      "@id": "stars_catalog_csv",
      "name": "stars_catalog.csv",
      "description": "Unified 9,168-star astrometric and photometric catalog (ESA Gaia DR3 CC-BY-4.0 + public CDS VizieR I/239, I/311, III/252, V/50).",
      "license": "https://creativecommons.org/licenses/by/4.0/",
      "contentUrl": "data/processed/stars_catalog.csv",
      "encodingFormat": "text/csv",
      "sha256": "7d295adafb3d2a0975080f638fcb568709c5311883896489fa1dae2d2a540c08"
    },
    {
      "@type": "cr:FileObject",
      "@id": "stars_catalog_parquet",
      "name": "stars_catalog.parquet",
      "description": "Parquet serialization of the unified 9,168-star catalog.",
      "license": "https://creativecommons.org/licenses/by/4.0/",
      "contentUrl": "data/processed/stars_catalog.parquet",
      "encodingFormat": "application/x-parquet",
      "sha256": "7e2ce04c117de7dd50372f60b43e29a38c2310f042486d2a6777eb3ed0c76b78"
    },
    {
      "@type": "cr:FileObject",
      "@id": "skycultures_json",
      "name": "skycultures_asterisms.json",
      "description": "39 sky-culture polyline collections ingested unmodified from Stellarium (commit 2d80ce70984c); governed strictly by preserved per-culture upstream licenses (23 CC-BY-SA-4.0/2.0, 10 GPL-2.0-or-later, 3 CC-BY-ND-4.0, 1 CC-BY-NC-4.0, 2 Public Domain) recorded in $.cultures[*].license.",
      "license": [
        "https://creativecommons.org/licenses/by-sa/4.0/",
        "https://www.gnu.org/licenses/old-licenses/gpl-2.0.html",
        "https://creativecommons.org/licenses/by-nd/4.0/",
        "https://creativecommons.org/licenses/by-nc/4.0/"
      ],
      "contentUrl": "data/processed/skycultures_asterisms.json",
      "encodingFormat": "application/json",
      "sha256": "2754f7b3d84ba02a67455bb9ba5011c2bc094bf05af44426f9e5aaab61dd2668"
    },
    {
      "@type": "cr:FileObject",
      "@id": "benchmark_patches_json",
      "name": "benchmark_patches.json",
      "description": "CC-BY-4.0 target-agnostic gnomonic sky-patch definitions and magnitude-selected star lists, paired with projected cultural ground-truth subgraphs subject to their respective upstream per-culture licenses in skycultures_asterisms.json.",
      "license": [
        "https://creativecommons.org/licenses/by/4.0/",
        "https://creativecommons.org/licenses/by-sa/4.0/",
        "https://www.gnu.org/licenses/old-licenses/gpl-2.0.html",
        "https://creativecommons.org/licenses/by-nd/4.0/",
        "https://creativecommons.org/licenses/by-nc/4.0/"
      ],
      "contentUrl": "data/processed/benchmark_patches.json",
      "encodingFormat": "application/json",
      "sha256": "f7a268d7d785efb952d724bb2d7d69b80a3949f82fbcb9330ac756a3e9116e4f"
    },
    {
      "@type": "cr:FileObject",
      "@id": "quickdraw_templates_json",
      "name": "quickdraw_templates.json",
      "description": "450 connected planar RDP medoid stick templates derived from Google Quick, Draw! (CC-BY-4.0).",
      "license": "https://creativecommons.org/licenses/by/4.0/",
      "contentUrl": "data/processed/quickdraw_templates.json",
      "encodingFormat": "application/json",
      "sha256": "2d5a400d9113b663f8162ecb5995d6c6e58099c1eee1bad55edd045886c31ba8"
    },
    {
      "@type": "cr:FileObject",
      "@id": "human_survey_responses_csv",
      "name": "human_survey_responses_n22.csv",
      "description": "Anonymized N=22 human forced-choice judgments across all 60 paired star-pattern items (1,320 paired ratings, zero PII, CC-BY-4.0).",
      "license": "https://creativecommons.org/licenses/by/4.0/",
      "contentUrl": "human_eval/human_survey_responses_n22.csv",
      "encodingFormat": "text/csv",
      "sha256": "40f427c0672cc62dc66bdc5240769aaf6eb1cfe0c4d43e000000bc6445cf3e16"
    }
  ],
  "recordSet": [
    {
      "@type": "cr:RecordSet",
      "@id": "stars",
      "name": "stars",
      "description": "Unified naked-eye and cultural Hipparcos/Hipparcos-2/Pulkovo/Yale/Gaia DR3 star catalog propagated to ICRS J2000.0.",
      "field": [
        {"@type": "cr:Field", "name": "star_id", "dataType": "sc:Integer", "source": {"fileObject": {"@id": "stars_catalog_csv"}, "extract": {"column": "star_id"}}},
        {"@type": "cr:Field", "name": "hip_id", "dataType": "sc:Float", "source": {"fileObject": {"@id": "stars_catalog_csv"}, "extract": {"column": "hip_id"}}},
        {"@type": "cr:Field", "name": "hr_id", "dataType": "sc:Float", "source": {"fileObject": {"@id": "stars_catalog_csv"}, "extract": {"column": "hr_id"}}},
        {"@type": "cr:Field", "name": "gaia_source_id", "dataType": "sc:Text", "source": {"fileObject": {"@id": "stars_catalog_csv"}, "extract": {"column": "gaia_source_id"}}},
        {"@type": "cr:Field", "name": "name", "dataType": "sc:Text", "source": {"fileObject": {"@id": "stars_catalog_csv"}, "extract": {"column": "name"}}},
        {"@type": "cr:Field", "name": "ra_j2000_deg", "dataType": "sc:Float", "source": {"fileObject": {"@id": "stars_catalog_csv"}, "extract": {"column": "ra_j2000_deg"}}},
        {"@type": "cr:Field", "name": "dec_j2000_deg", "dataType": "sc:Float", "source": {"fileObject": {"@id": "stars_catalog_csv"}, "extract": {"column": "dec_j2000_deg"}}},
        {"@type": "cr:Field", "name": "vmag", "dataType": "sc:Float", "source": {"fileObject": {"@id": "stars_catalog_csv"}, "extract": {"column": "vmag"}}},
        {"@type": "cr:Field", "name": "bv_color", "dataType": "sc:Float", "source": {"fileObject": {"@id": "stars_catalog_csv"}, "extract": {"column": "bv_color"}}},
        {"@type": "cr:Field", "name": "parallax_mas", "dataType": "sc:Float", "source": {"fileObject": {"@id": "stars_catalog_csv"}, "extract": {"column": "parallax_mas"}}},
        {"@type": "cr:Field", "name": "pmra_masyr", "dataType": "sc:Float", "source": {"fileObject": {"@id": "stars_catalog_csv"}, "extract": {"column": "pmra_masyr"}}},
        {"@type": "cr:Field", "name": "pmdec_masyr", "dataType": "sc:Float", "source": {"fileObject": {"@id": "stars_catalog_csv"}, "extract": {"column": "pmdec_masyr"}}},
        {"@type": "cr:Field", "name": "rv_kms", "dataType": "sc:Float", "source": {"fileObject": {"@id": "stars_catalog_csv"}, "extract": {"column": "rv_kms"}}},
        {"@type": "cr:Field", "name": "has_measured_rv", "dataType": "sc:Boolean", "source": {"fileObject": {"@id": "stars_catalog_csv"}, "extract": {"column": "has_measured_rv"}}},
        {"@type": "cr:Field", "name": "is_naked_eye", "dataType": "sc:Boolean", "source": {"fileObject": {"@id": "stars_catalog_csv"}, "extract": {"column": "is_naked_eye"}}},
        {"@type": "cr:Field", "name": "is_cultural_vertex", "dataType": "sc:Boolean", "source": {"fileObject": {"@id": "stars_catalog_csv"}, "extract": {"column": "is_cultural_vertex"}}},
        {"@type": "cr:Field", "name": "astrometry_source", "dataType": "sc:Text", "source": {"fileObject": {"@id": "stars_catalog_csv"}, "extract": {"column": "astrometry_source"}}}
      ]
    },
    {
      "@type": "cr:RecordSet",
      "@id": "skyculture_collections",
      "name": "skyculture_collections",
      "description": "Per-collection metadata and preserved upstream open licenses (CC-BY-SA-4.0/2.0, GPL-2.0-or-later, CC-BY-ND-4.0, CC-BY-NC-4.0, Public Domain) for all 39 sky-culture collections.",
      "field": [
        {"@type": "cr:Field", "name": "culture_id", "dataType": "sc:Text", "source": {"fileObject": {"@id": "skycultures_json"}, "extract": {"jsonPath": "$.cultures[*].culture_id"}}},
        {"@type": "cr:Field", "name": "culture_family", "dataType": "sc:Text", "source": {"fileObject": {"@id": "skycultures_json"}, "extract": {"jsonPath": "$.cultures[*].culture_family"}}},
        {"@type": "cr:Field", "name": "region", "dataType": "sc:Text", "source": {"fileObject": {"@id": "skycultures_json"}, "extract": {"jsonPath": "$.cultures[*].region"}}},
        {"@type": "cr:Field", "name": "classification", "dataType": "sc:Text", "source": {"fileObject": {"@id": "skycultures_json"}, "extract": {"jsonPath": "$.cultures[*].classification"}}},
        {"@type": "cr:Field", "name": "license", "dataType": "sc:Text", "source": {"fileObject": {"@id": "skycultures_json"}, "extract": {"jsonPath": "$.cultures[*].license"}}},
        {"@type": "cr:Field", "name": "num_valid_constellations", "dataType": "sc:Integer", "source": {"fileObject": {"@id": "skycultures_json"}, "extract": {"jsonPath": "$.cultures[*].num_valid_constellations"}}}
      ]
    },
    {
      "@type": "cr:RecordSet",
      "@id": "skyculture_asterisms",
      "name": "skyculture_asterisms",
      "description": "Deduplicated multi-cultural constellation and asterism line-graphs with phylogenetic lineage tags; governed per collection by $.cultures[*].license.",
      "field": [
        {"@type": "cr:Field", "name": "asterism_uid", "dataType": "sc:Text", "source": {"fileObject": {"@id": "skycultures_json"}, "extract": {"jsonPath": "$.asterisms[*].asterism_uid"}}},
        {"@type": "cr:Field", "name": "culture_id", "dataType": "sc:Text", "source": {"fileObject": {"@id": "skycultures_json"}, "extract": {"jsonPath": "$.asterisms[*].culture_id"}}},
        {"@type": "cr:Field", "name": "culture_family", "dataType": "sc:Text", "source": {"fileObject": {"@id": "skycultures_json"}, "extract": {"jsonPath": "$.asterisms[*].culture_family"}}},
        {"@type": "cr:Field", "name": "region", "dataType": "sc:Text", "source": {"fileObject": {"@id": "skycultures_json"}, "extract": {"jsonPath": "$.asterisms[*].region"}}},
        {"@type": "cr:Field", "name": "semantic_concept", "dataType": "sc:Text", "source": {"fileObject": {"@id": "skycultures_json"}, "extract": {"jsonPath": "$.asterisms[*].semantic_concept"}}},
        {"@type": "cr:Field", "name": "num_vertices", "dataType": "sc:Integer", "source": {"fileObject": {"@id": "skycultures_json"}, "extract": {"jsonPath": "$.asterisms[*].num_vertices"}}},
        {"@type": "cr:Field", "name": "num_edges", "dataType": "sc:Integer", "source": {"fileObject": {"@id": "skycultures_json"}, "extract": {"jsonPath": "$.asterisms[*].num_edges"}}}
      ]
    },
    {
      "@type": "cr:RecordSet",
      "@id": "benchmark_patches",
      "name": "benchmark_patches",
      "description": "Standardized 20x20 deg and 35x35 deg gnomonic sky patches with vertex-locked multi-cultural ground-truth subgraphs.",
      "field": [
        {"@type": "cr:Field", "name": "patch_id", "dataType": "sc:Text", "source": {"fileObject": {"@id": "benchmark_patches_json"}, "extract": {"jsonPath": "$.patches[*].patch_id"}}},
        {"@type": "cr:Field", "name": "fov_deg", "dataType": "sc:Float", "source": {"fileObject": {"@id": "benchmark_patches_json"}, "extract": {"jsonPath": "$.patches[*].fov_deg"}}},
        {"@type": "cr:Field", "name": "center_ra_deg", "dataType": "sc:Float", "source": {"fileObject": {"@id": "benchmark_patches_json"}, "extract": {"jsonPath": "$.patches[*].center_ra_deg"}}},
        {"@type": "cr:Field", "name": "center_dec_deg", "dataType": "sc:Float", "source": {"fileObject": {"@id": "benchmark_patches_json"}, "extract": {"jsonPath": "$.patches[*].center_dec_deg"}}},
        {"@type": "cr:Field", "name": "sky_cluster_id", "dataType": "sc:Integer", "source": {"fileObject": {"@id": "benchmark_patches_json"}, "extract": {"jsonPath": "$.patches[*].sky_cluster_id"}}},
        {"@type": "cr:Field", "name": "num_stars", "dataType": "sc:Integer", "source": {"fileObject": {"@id": "benchmark_patches_json"}, "extract": {"jsonPath": "$.patches[*].num_stars"}}},
        {"@type": "cr:Field", "name": "num_cultural_ground_truths", "dataType": "sc:Integer", "source": {"fileObject": {"@id": "benchmark_patches_json"}, "extract": {"jsonPath": "$.patches[*].num_cultural_ground_truths"}}},
        {"@type": "cr:Field", "name": "num_distinct_cultures", "dataType": "sc:Integer", "source": {"fileObject": {"@id": "benchmark_patches_json"}, "extract": {"jsonPath": "$.patches[*].num_distinct_cultures"}}},
        {"@type": "cr:Field", "name": "num_distinct_culture_families", "dataType": "sc:Integer", "source": {"fileObject": {"@id": "benchmark_patches_json"}, "extract": {"jsonPath": "$.patches[*].num_distinct_culture_families"}}}
      ]
    },
    {
      "@type": "cr:RecordSet",
      "@id": "quickdraw_templates",
      "name": "quickdraw_templates",
      "description": "Connected planar Ramer-Douglas-Peucker medoid stick templates across 150 Quick, Draw! categories.",
      "field": [
        {"@type": "cr:Field", "name": "prototype_id", "dataType": "sc:Text", "source": {"fileObject": {"@id": "quickdraw_templates_json"}, "extract": {"jsonPath": "$.templates[*].prototype_id"}}},
        {"@type": "cr:Field", "name": "category", "dataType": "sc:Text", "source": {"fileObject": {"@id": "quickdraw_templates_json"}, "extract": {"jsonPath": "$.templates[*].category"}}},
        {"@type": "cr:Field", "name": "domain", "dataType": "sc:Text", "source": {"fileObject": {"@id": "quickdraw_templates_json"}, "extract": {"jsonPath": "$.templates[*].domain"}}},
        {"@type": "cr:Field", "name": "num_vertices", "dataType": "sc:Integer", "source": {"fileObject": {"@id": "quickdraw_templates_json"}, "extract": {"jsonPath": "$.templates[*].num_vertices"}}},
        {"@type": "cr:Field", "name": "num_edges", "dataType": "sc:Integer", "source": {"fileObject": {"@id": "quickdraw_templates_json"}, "extract": {"jsonPath": "$.templates[*].num_edges"}}},
        {"@type": "cr:Field", "name": "aspect_ratio", "dataType": "sc:Float", "source": {"fileObject": {"@id": "quickdraw_templates_json"}, "extract": {"jsonPath": "$.templates[*].aspect_ratio"}}}
      ]
    }
  ]
}
```
