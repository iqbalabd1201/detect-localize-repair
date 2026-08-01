#!/usr/bin/env python3
"""
Stage 1 — generate answers across models and noise levels.

4 models x 5 noise levels x 2,417 instances = ~48K generations.
Roughly 25-35 GPU-hours on an L4. Checkpoints every 25 instances, so a
dropped session resumes where it left off.

    python scripts/01_generate.py --config configs/musique.yaml
    python scripts/01_generate.py --model qwen2.5-3b   # single model
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import (NOISE_LEVELS, NOISE_NAMES, build_context, build_prompt,
                      load_musique)


def load_model(model_id: str, cache_dir: str | None = None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading {model_id}")
    t0 = time.time()

    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, device_map="auto", cache_dir=cache_dir
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"  ready in {time.time() - t0:.0f}s on {model.device}")
    if torch.cuda.is_available():
        used = torch.cuda.memory_allocated() / 1e9
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  vram {used:.1f}/{total:.1f} GB")

    return model, tokenizer


@torch.no_grad()
def generate(model, tokenizer, prompt: str, max_new_tokens: int = 64):
    """Greedy decoding. Returns (short_answer, full_response)."""
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=4096)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    full = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    answer = full.split("\n")[0].strip()
    if len(answer) > 100:
        answer = answer.split(".")[0].strip()

    return answer, full


def run_model(model_name: str, model_id: str, instances, output_dir: Path,
              cache_dir: str | None = None, checkpoint_every: int = 25):
    out_path = output_dir / f"{model_name}_generation.jsonl"

    results = []
    if out_path.exists():
        with open(out_path) as f:
            results = [json.loads(l) for l in f if l.strip()]
        if len(results) >= len(instances):
            print(f"[{model_name}] already complete")
            return results
        print(f"[{model_name}] resuming from {len(results)}/{len(instances)}")

    model, tokenizer = load_model(model_id, cache_dir)
    start, t0 = len(results), time.time()

    for i in tqdm(range(start, len(instances)), initial=start, total=len(instances)):
        instance = instances[i]
        record = {
            "id": instance.id,
            "question": instance.question,
            "gold_answer": instance.answer,
            "answer_aliases": instance.answer_aliases,
            "hop_count": instance.hop_count,
            "model": model_name,
            "noise_results": {},
        }

        for k in NOISE_LEVELS:
            name = NOISE_NAMES[k]
            try:
                ctx = build_context(instance, k)
                answer, full = generate(
                    model, tokenizer, build_prompt(instance.question, ctx["text"])
                )
                record["noise_results"][name] = {
                    "answer": answer,
                    "full_response": full,
                    "n_docs": ctx["n_docs"],
                    "n_distractors": ctx["n_distractors"],
                }
            except Exception as exc:  # keep going; one bad instance is not fatal
                record["noise_results"][name] = {
                    "answer": "", "full_response": "", "error": str(exc)
                }

        results.append(record)

        if (i + 1) % checkpoint_every == 0 or i == len(instances) - 1:
            with open(out_path, "w") as f:
                for r in results:
                    f.write(json.dumps(r) + "\n")

    print(f"[{model_name}] done in {(time.time() - t0) / 60:.1f} min")

    del model, tokenizer
    torch.cuda.empty_cache()
    gc.collect()
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/musique.yaml")
    parser.add_argument("--model", help="run a single model instead of all")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    output_dir = Path(cfg["paths"]["results"])
    output_dir.mkdir(parents=True, exist_ok=True)

    instances = load_musique(cfg["paths"]["musique_dev"])
    print(f"{len(instances)} instances loaded")

    models = cfg["models"]
    if args.model:
        if args.model not in models:
            raise SystemExit(f"unknown model {args.model}; have {list(models)}")
        models = {args.model: models[args.model]}

    for name, model_id in models.items():
        run_model(name, model_id, instances, output_dir,
                  cache_dir=cfg["paths"].get("model_cache"))


if __name__ == "__main__":
    main()
