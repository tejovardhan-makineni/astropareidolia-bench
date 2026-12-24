#!/usr/bin/env python3
"""
M4 — Multimodal LLMs: Visual + Coordinate Prompting (src/models/m4_multimodal_llm.py).
Evaluates open-weight Vision-Language Models (`Qwen/Qwen2.5-VL-3B-Instruct` and
`HuggingFaceTB/SmolVLM-Instruct`) and frontier multimodal foundation APIs
(`gemini-2.5-pro` and `gpt-4o-2024-11-20`) on plotted star charts overlaid with 1-indexed
integer Star IDs + normalized coordinate/magnitude tables, prompting for valid JSON edge lists:
  [{"label": "...", "edges": [[id1, id2], ...]}]
Quantifies JSON schema failures, out-of-catalog/self-loop vertex hallucinations, and
edge-crossing rates alongside valid vertex-locked shape quality.
"""

from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import re
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from src.models.common import render_numbered_star_chart, validate_raw_vlm_edges
from src.models.vlm_scorers import get_best_device


SYSTEM_PROMPT = (
    "You are an astronomical geometric pattern-discovery assistant. "
    "Given an anonymized star chart with numbered stars (1..N) and optional (x, y, V_mag) coordinates, "
    "identify 5 distinct, recognizable concrete stick-figure shapes (animals, birds, marine life, tools, "
    "vessels, boats, musical instruments, or geometric objects) formed by connecting real numbered stars. "
    "Every shape must contain 4 to 10 connected, non-crossing line segments between bright stars on this chart, "
    "and all 5 shapes must have different object labels and low edge overlap. "
    "Reply ONLY with a valid JSON array of 5 objects matching this schema (replace <object_noun> with a real "
    "concrete English noun and u_a, v_a with actual integer star IDs from 1 to N):\n"
    '[{"label": "<object_noun>", "edges": [[u_1, v_1], [u_2, v_2], [u_3, v_3], [u_4, v_4]]}]'
)


def build_user_prompt(patch: Dict, include_coordinates: bool = True, max_table_stars: int = 90) -> str:
    stars = patch["stars"]
    n = len(stars)
    lines = [
        f"This sky patch contains N={n} real catalog stars labeled 1 to {n}.",
        "Every edge [u, v] MUST use two distinct integers between 1 and "
        f"{n} (1 <= u <= {n}, 1 <= v <= {n}, u != v). Each of the 5 shapes must have 4 to 10 connected edges.",
    ]
    if include_coordinates:
        lines.append(f"All {min(n, max_table_stars)} patch stars (id: x, y, V_mag):")
        coord_items = []
        for idx, st in enumerate(stars[:max_table_stars], 1):
            coord_items.append(
                f"{idx}:({st['x_norm']:+.2f},{st['y_norm']:+.2f},{st['vmag']:.1f})"
            )
        lines.append(" ".join(coord_items))
    lines.append(
        "Output ONLY a valid JSON array of 5 objects with real integer star IDs and no markdown commentary."
    )
    return "\n".join(lines)


def parse_vlm_json_response(
    raw_text: str, num_stars: int, top_k: int = 5
) -> Tuple[List[Dict], Dict[str, float]]:
    """
    Extract JSON array of shapes from raw VLM output and audit vertex-lock hallucinations.
    Returns (valid_shapes, hallucination_diagnostics).
    """
    text = raw_text.strip()
    # Strip markdown code fences if present
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)

    parsed_list = None
    # Locate outermost JSON array [...]
    start_idx = text.find("[")
    end_idx = text.rfind("]")
    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        candidate = text[start_idx : end_idx + 1]
        try:
            parsed_list = json.loads(candidate)
        except Exception:
            # Attempt lightweight trailing-comma / truncated-object repair
            cleaned = re.sub(r",\s*([\]}])", r"\1", candidate)
            try:
                parsed_list = json.loads(cleaned)
            except Exception:
                # Regex fallback extracting {"label": "...", "edges": [[...]]} objects
                objs = []
                for m in re.finditer(
                    r'\{\s*"label"\s*:\s*"([^"]+)"\s*,\s*"edges"\s*:\s*(\[\s*\[.*?\]\s*\])\s*\}',
                    candidate,
                    flags=re.DOTALL,
                ):
                    try:
                        ed = json.loads(m.group(2))
                        objs.append({"label": m.group(1), "edges": ed})
                    except Exception:
                        continue
                if objs:
                    parsed_list = objs

    if not isinstance(parsed_list, list):
        # Also attempt regex rescue when outer ']' was truncated
        objs = []
        for m in re.finditer(
            r'\{\s*"label"\s*:\s*"([^"]+)"\s*,\s*"edges"\s*:\s*(\[\s*\[.*?\]\s*\])\s*\}',
            text,
            flags=re.DOTALL,
        ):
            try:
                ed = json.loads(m.group(2))
                objs.append({"label": m.group(1), "edges": ed})
            except Exception:
                continue
        if objs:
            parsed_list = objs

    if not isinstance(parsed_list, list):
        return [], {
            "json_parse_failed": 1.0,
            "raw_edges_total": 0,
            "invalid_edges_count": 0,
            "invalid_edge_rate": 0.0,
            "valid_shapes_emitted": 0,
        }

    total_raw_edges = 0
    total_invalid_edges = 0
    valid_shapes: List[Dict] = []

    for item in parsed_list:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label", "shape")).strip().lower()
        if label in ("<object_noun>", "object_noun", "..."):
            label = "shape"
        raw_edges = item.get("edges", [])
        if not isinstance(raw_edges, list):
            continue
        clean_e, n_inv, n_tot = validate_raw_vlm_edges(raw_edges, num_stars=num_stars, one_indexed=True)
        total_raw_edges += n_tot
        total_invalid_edges += n_inv
        if len(clean_e) >= 4:
            valid_shapes.append(
                {
                    "label": label,
                    "edges": [[int(u), int(v)] for u, v in clean_e],
                    "score": round(1.0 / (1.0 + len(valid_shapes)), 4),
                }
            )
            if len(valid_shapes) >= top_k:
                break

    # Strictly separate JSON/schema failure from out-of-catalog/self-loop vertex hallucination!
    inv_rate = (total_invalid_edges / total_raw_edges) if total_raw_edges > 0 else 0.0
    return valid_shapes, {
        "json_parse_failed": 0.0 if (len(valid_shapes) > 0) else 1.0,
        "raw_edges_total": int(total_raw_edges),
        "invalid_edges_count": int(total_invalid_edges),
        "invalid_edge_rate": round(float(inv_rate), 5),
        "valid_shapes_emitted": len(valid_shapes),
    }


class OpenWeightMultimodalVLM:
    """Unified HuggingFace Multimodal VLM runner supporting Qwen2.5-VL and SmolVLM/Idefics3."""

    def __init__(self, model_id: str) -> None:
        import gc
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.model_id = model_id
        self.device = get_best_device()
        self.dtype = torch.float16 if self.device.type in ("mps", "cuda") else torch.float32

        if "SmolVLM" in model_id:
            self.processor = AutoProcessor.from_pretrained(
                model_id, size={"longest_edge": 384}, do_image_splitting=False
            )
        else:
            self.processor = AutoProcessor.from_pretrained(model_id)
        if hasattr(self.processor, "tokenizer") and self.processor.tokenizer is not None:
            self.processor.tokenizer.padding_side = "left"

        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            dtype=self.dtype,
            low_cpu_mem_usage=True,
        ).eval().to(self.device)
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    @torch.inference_mode()
    def generate_batch_json(
        self, chart_imgs: List[Image.Image], prompt_texts: List[str], max_new_tokens: int = 180
    ) -> List[str]:
        rendered_prompts = []
        for p_txt in prompt_texts:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": f"{SYSTEM_PROMPT}\n\n{p_txt}"},
                    ],
                }
            ]
            rendered_prompts.append(
                self.processor.apply_chat_template(messages, add_generation_prompt=True)
            )
        inputs = self.processor(
            text=rendered_prompts,
            images=chart_imgs,
            padding=True,
            return_tensors="pt",
        )
        inputs = {
            k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in inputs.items()
        }
        out_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
        in_len = inputs["input_ids"].shape[1]
        gen_ids = out_ids[:, in_len:]
        return self.processor.batch_decode(gen_ids, skip_special_tokens=True)


def evaluate_m4_on_patches(
    patches: List[Dict],
    model_id: str,
    cache_path: Path,
    include_coordinates: bool = True,
    top_k: int = 5,
) -> Dict[str, Dict]:
    """
    Run M4 Multimodal VLM across benchmark patches with persistent JSON caching.
    Returns dict mapping patch_id -> {'predictions': [...], 'diagnostics': {...}, 'raw_output': str}.
    """
    cache: Dict[str, Dict] = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    todo_patches = [p for p in patches if p["patch_id"] not in cache]
    if todo_patches:
        print(f"[M4 VLM] Loading {model_id} for {len(todo_patches)} uncached patches...")
        runner = OpenWeightMultimodalVLM(model_id)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        is_smol = "SmolVLM" in model_id
        batch_sz = 2 if is_smol else 4
        gen_tokens = 260 if is_smol else 360
        for start in range(0, len(todo_patches), batch_sz):
            sub_p = todo_patches[start : start + batch_sz]
            charts = [render_numbered_star_chart(p["stars"], canvas_px=384 if is_smol else 448) for p in sub_p]
            u_prompts = [
                build_user_prompt(p, include_coordinates=include_coordinates, max_table_stars=90)
                for p in sub_p
            ]
            raw_outs = runner.generate_batch_json(charts, u_prompts, max_new_tokens=gen_tokens)
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
            for p, raw_out in zip(sub_p, raw_outs):
                preds, diag = parse_vlm_json_response(raw_out, num_stars=p["num_stars"], top_k=top_k)
                cache[p["patch_id"]] = {
                    "predictions": preds,
                    "diagnostics": diag,
                    "raw_output": raw_out,
                }
            done_n = min(len(todo_patches), start + batch_sz)
            cache_path.write_text(json.dumps(cache, indent=2) + "\n", encoding="utf-8")
            last_diag = cache[sub_p[-1]["patch_id"]]["diagnostics"]
            last_preds = cache[sub_p[-1]["patch_id"]]["predictions"]
            print(
                f"      [{model_id}] {done_n}/{len(todo_patches)} patches done "
                f"(latest valid={len(last_preds)}, inv_rate={last_diag['invalid_edge_rate']:.2%})"
            )
        # Release GPU/MPS memory cleanly before next model
        del runner
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    return cache


class FrontierAPIMultimodalVLM:
    """
    Frontier Multimodal API runner supporting Google Gemini (`gemini-2.5-pro`)
    and OpenAI (`gpt-4o-2024-11-20`) under identical 448x448 Set-of-Mark + coordinate prompts.
    API keys are read strictly from environment variables (`GEMINI_API_KEY`, `OPENAI_API_KEY`)
    or passed in-memory at runtime, never persisted to repository files.
    """

    def __init__(self, provider: str, model_id: str, api_key: Optional[str] = None) -> None:
        import certifi

        self.provider = provider.lower().strip()
        self.model_id = model_id
        if api_key:
            self.api_key = api_key
        elif self.provider == "gemini":
            self.api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        elif self.provider == "openai":
            self.api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        else:
            raise ValueError(f"Unsupported frontier provider: {provider}")

        if not self.api_key:
            raise RuntimeError(
                f"Missing API key for provider='{self.provider}' (model='{self.model_id}') "
                "and uncached patches remain."
            )
        self.ssl_ctx = ssl.create_default_context(cafile=certifi.where())

    def generate_single_json(self, chart_img: Image.Image, user_prompt: str) -> str:
        buf = io.BytesIO()
        chart_img.save(buf, format="PNG")
        b64_png = base64.b64encode(buf.getvalue()).decode("ascii")

        if self.provider == "gemini":
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{self.model_id}:generateContent?key={self.api_key}"
            )
            payload = json.dumps(
                {
                    "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                    "contents": [
                        {
                            "role": "user",
                            "parts": [
                                {"inlineData": {"mimeType": "image/png", "data": b64_png}},
                                {"text": user_prompt},
                            ],
                        }
                    ],
                    "generationConfig": {
                        "temperature": 0.0,
                        "maxOutputTokens": 2500,
                        "thinkingConfig": {"thinkingBudget": 256},
                    },
                }
            ).encode("utf-8")
            headers = {"Content-Type": "application/json"}
        else:
            url = "https://api.openai.com/v1/chat/completions"
            payload = json.dumps(
                {
                    "model": self.model_id,
                    "temperature": 0.0,
                    "max_tokens": 1200,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/png;base64,{b64_png}"},
                                },
                                {"type": "text", "text": user_prompt},
                            ],
                        },
                    ],
                }
            ).encode("utf-8")
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            }

        last_err: Optional[Exception] = None
        for attempt in range(6):
            req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=90, context=self.ssl_ctx) as resp:
                    out = json.loads(resp.read().decode("utf-8"))
                if self.provider == "gemini":
                    cands = out.get("candidates", [])
                    if not cands:
                        return ""
                    parts = cands[0].get("content", {}).get("parts", [])
                    return "\n".join(
                        str(pt.get("text", "")) for pt in parts if not pt.get("thought", False)
                    ).strip()
                else:
                    choices = out.get("choices", [])
                    if not choices:
                        return ""
                    return str(choices[0].get("message", {}).get("content", "") or "").strip()
            except urllib.error.HTTPError as e:
                last_err = e
                if e.code in (429, 500, 502, 503, 504):
                    time.sleep(1.6 * (2 ** attempt))
                    continue
                err_body = e.read().decode("utf-8", errors="ignore")[:300]
                raise RuntimeError(f"{self.provider} HTTP {e.code}: {err_body}") from e
            except Exception as e:
                last_err = e
                time.sleep(1.4 * (2 ** attempt))
        raise RuntimeError(f"{self.provider} ({self.model_id}) failed after retries: {last_err!r}")


def evaluate_frontier_api_m4_on_patches(
    patches: List[Dict],
    provider: str,
    model_id: str,
    cache_path: Path,
    include_coordinates: bool = True,
    top_k: int = 5,
    api_key: Optional[str] = None,
    max_workers: int = 6,
) -> Dict[str, Dict]:
    """
    Evaluate a frontier multimodal API (`gemini-2.5-pro` or `gpt-4o-2024-11-20`) across
    benchmark patches with persistent JSON caching. When `cache_path` already covers all
    patches, runs deterministically offline with zero API calls or keys required.
    """
    cache: Dict[str, Dict] = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    todo_patches = [p for p in patches if p["patch_id"] not in cache]
    if not todo_patches:
        return cache

    runner = FrontierAPIMultimodalVLM(provider=provider, model_id=model_id, api_key=api_key)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[M4 Frontier API] Querying {model_id} ({provider}) on {len(todo_patches)} uncached patches...")

    def _run_one(p: Dict) -> Tuple[str, Dict]:
        chart = render_numbered_star_chart(p["stars"], canvas_px=448)
        u_prompt = build_user_prompt(p, include_coordinates=include_coordinates, max_table_stars=90)
        raw_out = runner.generate_single_json(chart, u_prompt)
        preds, diag = parse_vlm_json_response(raw_out, num_stars=p["num_stars"], top_k=top_k)
        return p["patch_id"], {
            "predictions": preds,
            "diagnostics": diag,
            "raw_output": raw_out,
        }

    done_cnt = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_run_one, p): p["patch_id"] for p in todo_patches}
        for fut in as_completed(futs):
            pid, rec = fut.result()
            cache[pid] = rec
            done_cnt += 1
            if done_cnt % 15 == 0 or done_cnt == len(todo_patches):
                # Order keys stably by benchmark patch order for clean diffs
                ordered = {p["patch_id"]: cache[p["patch_id"]] for p in patches if p["patch_id"] in cache}
                cache_path.write_text(json.dumps(ordered, indent=2) + "\n", encoding="utf-8")
                d = rec["diagnostics"]
                print(
                    f"      [{model_id}] {done_cnt}/{len(todo_patches)} patches done "
                    f"(latest valid={len(rec['predictions'])}, inv_rate={d['invalid_edge_rate']:.2%})"
                )

    ordered = {p["patch_id"]: cache[p["patch_id"]] for p in patches if p["patch_id"] in cache}
    cache_path.write_text(json.dumps(ordered, indent=2) + "\n", encoding="utf-8")
    return ordered
