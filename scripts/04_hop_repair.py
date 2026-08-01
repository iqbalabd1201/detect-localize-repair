#!/usr/bin/env python3
"""
Stage 4 — hop repair versus generic regeneration.

For every instance: verify, and if flagged, repair the localized hop.
Generic regeneration runs alongside as the comparison arm.

    python scripts/04_hop_repair.py --model qwen2.5-3b
    python scripts/04_hop_repair.py --model phi-3.5-mini --noise noise_all
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import build_context, load_musique
from src.evaluation import compare_repair_methods
from src.labeling import HOP_CLASSES, count_doc_mentions
from src.repair import generic_regenerate, hop_repair
from src.verifier import RetrievalAwareVerifier

NOISE_TO_K = {"noise0": 0, "noise2": 2, "noise4": 4, "noise8": 8, "noise_all": -1}


def load_verifier(verifier_dir: Path):
    model = RetrievalAwareVerifier(num_hop_classes=len(HOP_CLASSES))
    model.load_state_dict(
        torch.load(verifier_dir / "verifier_hop.pt", map_location="cpu")
    )
    model.eval()
    scaler = torch.load(verifier_dir / "feature_scaler.pt", weights_only=False)
    return model, scaler


@torch.no_grad()
def verify(model, encoder, scaler, instance, trace: str, answer: str):
    """Returns (is_corrupted, hop_name, probability)."""
    main = encoder.encode(
        f"{instance.question} [SEP] {trace[:500]} [SEP] {answer}",
        convert_to_tensor=False,
    )
    titles = " | ".join(
        d.title for d in (instance.gold_docs + instance.distractor_docs)[:10]
    )
    doc = encoder.encode(titles[:200], convert_to_tensor=False)

    gold_n, dist_n = count_doc_mentions(instance, trace)
    extra = np.array([[
        instance.hop_count, gold_n, dist_n,
        len(answer.split()), len(trace.split()),
        dist_n / max(gold_n + dist_n, 1),
    ]], dtype=np.float32)
    extra = scaler.transform(extra)

    x = torch.tensor(
        np.concatenate([main, doc, extra[0]]), dtype=torch.float32
    ).unsqueeze(0)

    corr_logit, hop_logit, _ = model(x)
    prob = torch.sigmoid(corr_logit).item()
    hop = HOP_CLASSES[hop_logit.argmax(dim=1).item()]

    corrupted = prob > 0.5
    return corrupted, (hop if corrupted else "clean"), prob


def load_llm(model_id: str, cache_dir: str | None = None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, device_map="auto", cache_dir=cache_dir
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def make_generate_fn(model, tokenizer, max_new_tokens: int = 64):
    @torch.no_grad()
    def _generate(prompt: str) -> str:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=4096)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        out = model.generate(
            **inputs, max_new_tokens=max_new_tokens,
            do_sample=False, pad_token_id=tokenizer.pad_token_id,
        )
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return response.split("\n")[0].strip()

    return _generate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/musique.yaml")
    parser.add_argument("--model", required=True)
    parser.add_argument("--noise", default="noise_all")
    parser.add_argument("--checkpoint-every", type=int, default=50)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    results_dir = Path(cfg["paths"]["results"])
    repair_dir = Path(cfg["paths"]["repair"])
    repair_dir.mkdir(parents=True, exist_ok=True)

    instances = {i.id: i for i in load_musique(cfg["paths"]["musique_dev"])}

    gen_path = results_dir / f"{args.model}_generation.jsonl"
    with open(gen_path) as f:
        generation = [json.loads(l) for l in f if l.strip()]

    verifier, scaler = load_verifier(Path(cfg["paths"]["verifier"]))

    from sentence_transformers import SentenceTransformer
    encoder = SentenceTransformer(cfg["encoder"])

    ckpt = repair_dir / f"{args.model}_{args.noise}_repair.jsonl"
    results = []
    if ckpt.exists():
        with open(ckpt) as f:
            results = [json.loads(l) for l in f if l.strip()]
        if len(results) >= len(generation):
            print("already complete")
            print(json.dumps(compare_repair_methods(results), indent=2))
            return
        print(f"resuming from {len(results)}")

    llm, tokenizer = load_llm(
        cfg["models"][args.model], cfg["paths"].get("model_cache")
    )
    generate_fn = make_generate_fn(llm, tokenizer)

    k = NOISE_TO_K[args.noise]
    start, t0 = len(results), time.time()

    for i in tqdm(range(start, len(generation)), initial=start, total=len(generation)):
        rec = generation[i]
        instance = instances.get(rec["id"])
        if instance is None:
            continue

        nr = rec["noise_results"].get(args.noise, {})
        original = nr.get("answer", "")
        trace = nr.get("full_response", "")

        corrupted, hop_name, prob = verify(
            verifier, encoder, scaler, instance, trace, original
        )
        context = build_context(instance, k)["text"]

        row = {
            "id": instance.id,
            "question": instance.question,
            "gold_answer": instance.answer,
            "aliases": instance.answer_aliases,
            "hop_count": instance.hop_count,
            "original_answer": original,
            "verifier_corrupted": corrupted,
            "verifier_failed_hop": hop_name,
            "verifier_prob": prob,
        }

        if corrupted:
            try:
                row["generic_regen"] = generic_regenerate(
                    instance, context, generate_fn
                ).answer
            except Exception as exc:
                row["generic_regen"] = original
                row["generic_error"] = str(exc)

            try:
                repaired = hop_repair(instance, hop_name, context, generate_fn)
                row["hop_repair"] = repaired.answer
                row["repair_method"] = repaired.method
                row["repair_llm_calls"] = repaired.n_llm_calls
            except Exception as exc:
                row["hop_repair"] = original
                row["repair_error"] = str(exc)
        else:
            row["generic_regen"] = original
            row["hop_repair"] = original

        results.append(row)

        if (i + 1) % args.checkpoint_every == 0 or i == len(generation) - 1:
            with open(ckpt, "w") as f:
                for r in results:
                    f.write(json.dumps(r) + "\n")

    print(f"\ndone in {(time.time() - t0) / 60:.1f} min")

    del llm, tokenizer
    torch.cuda.empty_cache()
    gc.collect()

    comparison = compare_repair_methods(results)
    print("\n=== overall ===")
    for method, m in comparison["overall"].items():
        print(f"  {method:<16} {m['em']:>6.2f}%  ({m['delta']:+.2f}pp)")

    print("\n=== by hop count ===")
    for hops, m in comparison["by_hop_count"].items():
        parts = "  ".join(f"{k}={v:.1f}%" for k, v in m.items())
        print(f"  {hops}-hop  {parts}")

    print("\n=== by predicted failed hop ===")
    for hop, m in comparison["by_failed_hop"].items():
        n = m.pop("n", 0)
        parts = "  ".join(f"{k}={v:.1f}%" for k, v in m.items())
        print(f"  {hop:<12} (n={n:>4})  {parts}")

    with open(repair_dir / f"{args.model}_{args.noise}_comparison.json", "w") as f:
        json.dump(comparison, f, indent=2)


if __name__ == "__main__":
    main()
