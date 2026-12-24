#!/usr/bin/env python3
"""
Contrastive Vision-Language & Sentence Embedding Scorers for AstroPareidolia-Bench.
Strictly separates:
  1. Search/Optimization VLM Backbones (used ONLY in M3 and M5 AstroWeaver):
       - 'siglip_so400m': ViT-SO400M-14-SigLIP::webli
       - 'clip_vit_l14':  ViT-L-14::openai
  2. Held-Out Cross-Judge Blind Evaluation Backbones (used ONLY in RQ2 Blind Evaluation):
       - 'judge_metaclip': ViT-B-16-quickgelu::metaclip_fullcc (MetaCLIP 2.5B)
       - 'judge_eva02':    EVA02-B-16::merged2b_s8b_b131k      (BAAI EVA-02 MIM)
       - 'judge_convnext': convnext_base_w::laion2b_s13b_b82k  (Pure ConvNeXt non-ViT)
  3. Semantic Concept Sentence Encoder (used in RQ1 Semantic Cosine Similarity):
       - 'sentence-transformers/all-MiniLM-L6-v2'
"""

from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from typing import Dict, List, Sequence, Tuple

import numpy as np
import open_clip
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer

SEARCH_BACKBONES: Dict[str, Tuple[str, str]] = {
    "siglip_so400m": ("ViT-SO400M-14-SigLIP", "webli"),
    "clip_vit_l14": ("ViT-L-14", "openai"),
}

HELDOUT_JUDGE_BACKBONES: Dict[str, Tuple[str, str]] = {
    "judge_metaclip": ("ViT-B-16-quickgelu", "metaclip_fullcc"),
    "judge_eva02": ("EVA02-B-16", "merged2b_s8b_b131k"),
    "judge_convnext": ("convnext_base_w", "laion2b_s13b_b82k"),
}

PROMPT_TEMPLATES = [
    "a white stick-figure line drawing of a {concept} on a black background",
    "a minimal constellation line diagram shaped like a {concept}",
    "a simple white geometric outline of a {concept} against black space",
]


def get_best_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class ContrastiveConceptScorer:
    """Batched contrastive image-to-concept scorer over a fixed 150-category concept bank."""

    def __init__(self, key: str, concepts: Sequence[str], allow_heldout_judge: bool = False) -> None:
        if key in SEARCH_BACKBONES:
            arch, pretrained = SEARCH_BACKBONES[key]
        elif key in HELDOUT_JUDGE_BACKBONES:
            if not allow_heldout_judge:
                raise ValueError(
                    f"SECURITY/HYGIENE GUARD: Held-out judge '{key}' cannot be instantiated inside search models!"
                )
            arch, pretrained = HELDOUT_JUDGE_BACKBONES[key]
        else:
            raise KeyError(f"Unknown VLM scorer key: {key}")

        self.key = key
        self.arch = arch
        self.pretrained = pretrained
        self.concepts = list(concepts)
        self.device = get_best_device()
        self.dtype = torch.float16 if self.device.type in ("mps", "cuda") else torch.float32
        prec = "fp16" if self.dtype == torch.float16 else "fp32"

        model, _, preprocess = open_clip.create_model_and_transforms(
            arch, pretrained=pretrained, precision=prec, device=self.device
        )
        self.tokenizer = open_clip.get_tokenizer(arch)
        self.preprocess = preprocess
        self.model = model.eval()

        self.text_embeds = self._encode_concept_bank(self.concepts)
        self.subgraph_cache: Dict[Tuple, Tuple[str, float]] = {}
        self.subgraph_vec_cache: Dict[Tuple, np.ndarray] = {}
        self._bg_sum = np.zeros(len(self.concepts), dtype=np.float64)
        self._bg_count = 0

    @torch.inference_mode()
    def _encode_concept_bank(self, concepts: Sequence[str]) -> torch.Tensor:
        """Ensemble prompt embeddings across PROMPT_TEMPLATES -> normalized (C, D) tensor."""
        accum = []
        for tmpl in PROMPT_TEMPLATES:
            prompts = [tmpl.format(concept=c) for c in concepts]
            toks = self.tokenizer(prompts).to(self.device)
            feats = self.model.encode_text(toks).float()
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            accum.append(feats)
        mean_feats = torch.stack(accum, dim=0).mean(dim=0)
        mean_feats = mean_feats / mean_feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        return mean_feats.to(dtype=self.dtype, device=self.device)

    @torch.inference_mode()
    def score_images(
        self, images: Sequence[Image.Image], batch_size: int = 64
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return:
          probs: (B, C) calibrated softmax/sigmoid distribution across concepts
          cos_sims: (B, C) raw cosine similarities in [-1, 1]
        """
        if not images:
            return np.zeros((0, len(self.concepts))), np.zeros((0, len(self.concepts)))

        all_cos = []
        all_probs = []
        for start in range(0, len(images), batch_size):
            batch_imgs = images[start : start + batch_size]
            tens = torch.stack([self.preprocess(im) for im in batch_imgs], dim=0).to(
                device=self.device, dtype=self.dtype
            )
            img_feats = self.model.encode_image(tens)
            img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            cos = (img_feats @ self.text_embeds.T).float()  # (b, C)

            # Use native logit_scale (& logit_bias for SigLIP) mapped to normalized probabilities
            if hasattr(self.model, "logit_bias") and self.model.logit_bias is not None:
                scale = self.model.logit_scale.float().exp().clamp(max=120.0)
                bias = self.model.logit_bias.float()
                logits = cos * scale + bias
                probs = torch.softmax(cos * 30.0, dim=-1)  # normalized comparative ranking across C
                # Also store sigmoid confidence via temperature-calibrated cosine
                _ = logits
            else:
                scale = (
                    self.model.logit_scale.float().exp().clamp(max=100.0)
                    if hasattr(self.model, "logit_scale")
                    else 30.0
                )
                probs = torch.softmax(cos * scale, dim=-1)

            all_cos.append(cos.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

        return np.vstack(all_probs), np.vstack(all_cos)

    def score_patch_subgraphs_matrix_cached(
        self,
        patch_id: str,
        coords: np.ndarray,
        subgraphs: Sequence[Sequence[Tuple[int, int]]],
        render_fn,
        batch_size: int = 64,
        calibrate_lambda: float = 0.72,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Memoized 150-class VLM cosine matrix scoring keyed by (patch_id, canonical_edge_tuple).
        Returns:
          raw_cos_mat: (M, C) raw cosine similarities
          cal_cos_mat: (M, C) background-centered cosine similarities suppressing generic stick-primitive
                       attractor bias (e.g. 'boomerang'/'triangle' unconditional prior).
        """
        if not subgraphs:
            empty = np.zeros((0, len(self.concepts)), dtype=np.float32)
            return empty, empty

        missing_keys = []
        missing_imgs = []
        keys = []
        seen_new = set()
        for sg in subgraphs:
            k = (patch_id, tuple(sg))
            keys.append(k)
            if k not in self.subgraph_vec_cache and k not in seen_new:
                seen_new.add(k)
                missing_keys.append(k)
                missing_imgs.append(render_fn(coords, sg))

        if missing_imgs:
            _, cos_mat_new = self.score_images(missing_imgs, batch_size=batch_size)
            for idx_m, k in enumerate(missing_keys):
                vec = cos_mat_new[idx_m].astype(np.float32)
                self.subgraph_vec_cache[k] = vec
                self._bg_sum += vec.astype(np.float64)
                self._bg_count += 1
                c_i = int(np.argmax(vec))
                self.subgraph_cache[k] = (self.concepts[c_i], float(vec[c_i]))

        raw_mat = np.vstack([self.subgraph_vec_cache[k] for k in keys]).astype(np.float32)
        if calibrate_lambda > 0.0 and self._bg_count >= 8:
            bg_mean = (self._bg_sum / float(self._bg_count)).astype(np.float32)
            # Center background mean around its average across concepts so overall cosine scale is preserved
            bg_centered = bg_mean - float(np.mean(bg_mean))
            cal_mat = raw_mat - calibrate_lambda * bg_centered[None, :]
        else:
            cal_mat = raw_mat.copy()
        return raw_mat, cal_mat

    def score_patch_subgraphs_cached(
        self,
        patch_id: str,
        coords: np.ndarray,
        subgraphs: Sequence[Sequence[Tuple[int, int]]],
        render_fn,
        batch_size: int = 64,
        calibrate_lambda: float = 0.72,
    ) -> List[Tuple[str, float]]:
        """
        Memoized VLM scoring keyed by (patch_id, canonical_edge_tuple).
        Uses background-calibrated concept ranking while returning the true raw cosine similarity
        for the chosen concept.
        """
        if not subgraphs:
            return []
        raw_mat, cal_mat = self.score_patch_subgraphs_matrix_cached(
            patch_id, coords, subgraphs, render_fn, batch_size=batch_size, calibrate_lambda=calibrate_lambda
        )
        best_idx = np.argmax(cal_mat, axis=1)
        return [
            (self.concepts[int(c_i)], float(raw_mat[i, int(c_i)]))
            for i, c_i in enumerate(best_idx)
        ]


class SemanticTextSimilarity:
    """Sentence-embedding cosine similarity for RQ1 Semantic Concept Alignment."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        device = str(get_best_device())
        self.encoder = SentenceTransformer(model_name, device=device)
        self._cache: Dict[str, np.ndarray] = {}

    def encode_phrases(self, phrases: Sequence[str]) -> np.ndarray:
        clean = [str(p).strip().lower() or "constellation" for p in phrases]
        missing = sorted({p for p in clean if p not in self._cache})
        if missing:
            vecs = self.encoder.encode(
                missing, normalize_embeddings=True, show_progress_bar=False
            )
            for p, v in zip(missing, vecs):
                self._cache[p] = np.asarray(v, dtype=np.float32)
        return np.vstack([self._cache[p] for p in clean])

    def cosine(self, phrase_a: str, phrase_b: str) -> float:
        embs = self.encode_phrases([phrase_a, phrase_b])
        return float(np.clip(np.dot(embs[0], embs[1]), -1.0, 1.0))
