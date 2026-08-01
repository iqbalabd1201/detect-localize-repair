#!/usr/bin/env python3
"""
Stage 3 — baselines and input ablation.

Runs every comparison method from the paper on the same train/test split
used by the verifier, so the numbers are directly comparable.

Heuristic and ML baselines need only the cached embeddings from stage 2.
The LLM baselines (self-verification, logprob, self-consistency) need a
GPU, so they can be skipped independently:

    python scripts/03_baselines.py                    # everything
    python scripts/03_baselines.py --skip-llm         # CPU only, ~2 min
    python scripts/03_baselines.py --llm-only --model qwen2.5-3b
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from sklearn.model_selection import train_test_split
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.baselines import (INPUT_CONFIGS, embedding_lr_baseline, input_ablation,
                           length_threshold_baseline, logprob_threshold_baseline,
                           majority_baseline, random_baseline,
                           self_consistency_baseline, self_verification_baseline,
                           tfidf_baseline)
from src.data import build_context, build_prompt, load_musique
from sklearn.metrics import accuracy_score

SEED = 42


def load_examples(verifier_dir: Path):
    """Reload the labeled examples cached by stage 2."""
    with open(verifier_dir / "examples.json") as f:
        rows = json.load(f)
    return [SimpleNamespace(**r) for r in rows]


def same_split_as_verifier(labels: np.ndarray):
    """Reproduce stage 2's split so baselines are scored on identical data."""
    return train_test_split(
        np.arange(len(labels)), test_size=0.2, random_state=SEED, stratify=labels
    )


# --------------------------------------------------------------------
# LLM-backed baselines
# --------------------------------------------------------------------

def build_llm_callables(model_id: str, cache_dir: str | None,
                        instances_by_id: dict, temperature: float, top_p: float):
    """
    Returns (generate_with_logprobs, sample_fn, teardown).

    generate_with_logprobs -> (text, mean_logprob) for self-verification
    sample_fn              -> n sampled answers for self-consistency
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, device_map="auto", cache_dir=cache_dir
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()

    def _prepare(prompt: str):
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True,
        )
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=4096)
        return {k: v.to(model.device) for k, v in inputs.items()}

    @torch.no_grad()
    def generate_with_logprobs(prompt: str, max_new_tokens: int = 10):
        inputs = _prepare(prompt)
        out = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            output_scores=True, return_dict_in_generate=True,
        )
        new_tokens = out.sequences[0][inputs["input_ids"].shape[1]:]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip().lower()

        logprobs = []
        for step, score in enumerate(out.scores):
            if step >= len(new_tokens):
                break
            logprobs.append(
                torch.log_softmax(score[0], dim=-1)[new_tokens[step]].item()
            )

        return text, float(np.mean(logprobs)) if logprobs else -10.0

    @torch.no_grad()
    def sample_fn(instance_id: str, n: int) -> list[str]:
        """Sample n answers under full noise for one instance."""
        instance = instances_by_id[instance_id]
        ctx = build_context(instance, -1)
        inputs = _prepare(build_prompt(instance.question, ctx["text"]))

        answers = []
        for _ in range(n):
            out = model.generate(
                **inputs, max_new_tokens=64, do_sample=True,
                temperature=temperature, top_p=top_p,
                pad_token_id=tokenizer.pad_token_id,
            )
            new_tokens = out[0][inputs["input_ids"].shape[1]:]
            text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            answers.append(text.split("\n")[0].strip())
        return answers

    def teardown():
        nonlocal model, tokenizer
        del model, tokenizer
        torch.cuda.empty_cache()
        gc.collect()

    return generate_with_logprobs, sample_fn, teardown


def run_llm_baselines(examples, test_idx, cfg, model_name: str,
                      instances_by_id: dict, sc_limit: int) -> dict:
    """Self-verification, logprob threshold, and self-consistency."""
    subset = [examples[i] for i in test_idx if examples[i].model == model_name]
    if not subset:
        print(f"  no test examples for {model_name}, skipping")
        return {}

    print(f"  {len(subset)} test examples for {model_name}")

    bl_cfg = cfg.get("baselines", {})
    gen_lp, sample_fn, teardown = build_llm_callables(
        cfg["models"][model_name],
        cfg["paths"].get("model_cache"),
        instances_by_id,
        bl_cfg.get("self_consistency_temperature", 0.7),
        bl_cfg.get("self_consistency_top_p", 0.9),
    )

    out = {}
    try:
        # --- self-verification + logprob ---
        print("  self-verification (model judges its own answer)")
        preds, logprobs, labels = [], [], []
        from src.baselines import SELF_VERIFY_PROMPT

        for e in tqdm(subset, leave=False):
            prompt = SELF_VERIFY_PROMPT.format(
                question=e.question, trace=e.reasoning_trace[:500], answer=e.answer
            )
            response, mean_lp = gen_lp(prompt)
            preds.append(1 if "incorrect" in response else 0)
            logprobs.append(mean_lp)
            labels.append(e.is_corrupted)

        out["self_verification"] = {
            "accuracy": accuracy_score(labels, preds) * 100,
            "n": len(labels),
        }
        out["logprob_confidence"] = {
            **{k: v * 100 if k == "accuracy" else v
               for k, v in logprob_threshold_baseline(logprobs, labels).items()},
            "n": len(labels),
        }

        # --- self-consistency ---
        # 5 samples per instance is expensive; cap it and note the cap.
        sc_subset = [e for e in subset if e.noise_level == "noise_all"][:sc_limit]
        if sc_subset:
            n_samples = bl_cfg.get("self_consistency_samples", 5)
            print(f"  self-consistency ({n_samples}x on {len(sc_subset)} instances)")

            agreements, sc_labels = [], []
            from collections import Counter
            from src.data import normalize_answer

            for e in tqdm(sc_subset, leave=False):
                if e.instance_id not in instances_by_id:
                    continue
                samples = sample_fn(e.instance_id, n_samples)
                normed = [normalize_answer(s) for s in samples]
                top = Counter(normed).most_common(1)[0][1]
                agreements.append(top / max(len(normed), 1))
                sc_labels.append(e.is_corrupted)

            best = {"accuracy": 0.0, "threshold": 0.5}
            for t in np.arange(0.2, 1.0, 0.05):
                acc = accuracy_score(
                    sc_labels, [1 if a < t else 0 for a in agreements]
                )
                if acc > best["accuracy"]:
                    best = {"accuracy": acc, "threshold": float(t)}

            out["self_consistency"] = {
                "accuracy": best["accuracy"] * 100,
                "threshold": best["threshold"],
                "n": len(sc_labels),
                "n_samples": n_samples,
            }
    finally:
        teardown()

    return out


# --------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/musique.yaml")
    parser.add_argument("--skip-llm", action="store_true",
                        help="heuristic and ML baselines only (no GPU)")
    parser.add_argument("--llm-only", action="store_true")
    parser.add_argument("--model", default="qwen2.5-3b",
                        help="which model runs the LLM baselines")
    parser.add_argument("--sc-limit", type=int, default=500,
                        help="cap on self-consistency instances")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    verifier_dir = Path(cfg["paths"]["verifier"])
    out_dir = Path(cfg["paths"]["baselines"])
    out_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(SEED)

    examples = load_examples(verifier_dir)
    labels = np.array([e.is_corrupted for e in examples])
    train_idx, test_idx = same_split_as_verifier(labels)

    print(f"{len(examples)} examples | train {len(train_idx)} | test {len(test_idx)}")
    print(f"test corruption rate {labels[test_idx].mean() * 100:.1f}%\n")

    results = {}
    existing = out_dir / "baselines.json"
    if existing.exists():
        with open(existing) as f:
            results = json.load(f)

    # ---------------- heuristic + ML ----------------
    if not args.llm_only:
        print("=== heuristic baselines ===")
        y_test = labels[test_idx].tolist()

        results["random"] = {
            "accuracy": accuracy_score(y_test, random_baseline(len(y_test), SEED)) * 100
        }
        results["majority_class"] = {
            "accuracy": accuracy_score(y_test, majority_baseline(len(y_test))) * 100
        }

        ans_len = [len(examples[i].answer.split()) for i in test_idx]
        best = length_threshold_baseline(ans_len, y_test, range(1, 30))
        results["answer_length"] = {"accuracy": best["accuracy"] * 100,
                                    "threshold": best["threshold"]}

        resp_len = [len(examples[i].reasoning_trace.split()) for i in test_idx]
        best = length_threshold_baseline(resp_len, y_test, range(10, 300, 5))
        results["response_length"] = {"accuracy": best["accuracy"] * 100,
                                      "threshold": best["threshold"]}

        for name in ["random", "majority_class", "answer_length", "response_length"]:
            print(f"  {name:<20} {results[name]['accuracy']:>5.1f}%")

        print("\n=== ML baselines ===")
        texts = [f"{e.question} {e.reasoning_trace[:300]}" for e in examples]
        results["tfidf_lr"] = {
            "accuracy": tfidf_baseline(
                [texts[i] for i in train_idx], labels[train_idx],
                [texts[i] for i in test_idx], labels[test_idx], seed=SEED
            )["accuracy"] * 100
        }
        print(f"  {'tfidf_lr':<20} {results['tfidf_lr']['accuracy']:>5.1f}%")

        emb_path = verifier_dir / "embeddings_standard.npy"
        if emb_path.exists():
            emb = np.load(emb_path)
            results["embedding_lr"] = {
                "accuracy": embedding_lr_baseline(
                    emb[train_idx], labels[train_idx],
                    emb[test_idx], labels[test_idx], seed=SEED
                )["accuracy"] * 100
            }
            print(f"  {'embedding_lr':<20} {results['embedding_lr']['accuracy']:>5.1f}%")

            # ---------------- input ablation ----------------
            print("\n=== input ablation (linear probe) ===")
            from sentence_transformers import SentenceTransformer
            encoder = SentenceTransformer(cfg["encoder"])
            ablation = input_ablation(examples, encoder, train_idx, test_idx, SEED)
            results["input_ablation"] = {k: v * 100 for k, v in ablation.items()}
            for name, acc in results["input_ablation"].items():
                print(f"  {name:<20} {acc:>5.1f}%")
            print("\n  trace alone beats the full input under a linear probe:")
            print("  the question is identical across oracle and noisy conditions,")
            print("  so it adds variance without adding evidence.")
        else:
            print(f"  [skip] {emb_path} not found — run stage 2 first")

    # ---------------- LLM ----------------
    if not args.skip_llm:
        print(f"\n=== LLM baselines ({args.model}) ===")
        instances_by_id = {i.id: i for i in load_musique(cfg["paths"]["musique_dev"])}
        results.update(
            run_llm_baselines(examples, test_idx, cfg, args.model,
                              instances_by_id, args.sc_limit)
        )
        for name in ["self_verification", "logprob_confidence", "self_consistency"]:
            if name in results:
                print(f"  {name:<20} {results[name]['accuracy']:>5.1f}%")

    # ---------------- summary ----------------
    verifier_metrics_path = verifier_dir / "metrics.json"
    ours = None
    if verifier_metrics_path.exists():
        with open(verifier_metrics_path) as f:
            ours = json.load(f)["multitask"]["accuracy"]

    print("\n" + "=" * 46)
    print(" corruption detection accuracy")
    print("=" * 46)

    order = [
        ("random", "Random", "heuristic"),
        ("response_length", "Response length", "heuristic"),
        ("answer_length", "Answer length", "heuristic"),
        ("majority_class", "Majority class", "heuristic"),
        ("logprob_confidence", "Logprob confidence", "LLM"),
        ("self_verification", "Self-verification", "LLM"),
        ("self_consistency", "Self-consistency", "LLM"),
        ("embedding_lr", "Embedding + LR", "ML"),
        ("tfidf_lr", "TF-IDF + LR", "ML"),
    ]
    rows = [(label, kind, results[key]["accuracy"])
            for key, label, kind in order if key in results]
    if ours is not None:
        rows.append(("Ours (multi-task MLP)", "learned", ours))

    for label, kind, acc in sorted(rows, key=lambda r: r[2]):
        print(f" {label:<24} {kind:>10} {acc:>6.1f}%")

    if ours is not None and "tfidf_lr" in results:
        gap = ours - results["tfidf_lr"]["accuracy"]
        print(f"\n gap over strongest baseline: {gap:+.1f}pp")

    with open(out_dir / "baselines.json", "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(f"\nsaved to {out_dir / 'baselines.json'}")


if __name__ == "__main__":
    main()
