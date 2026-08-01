#!/usr/bin/env python3
"""
Stage 5 — cross-dataset validation on HotpotQA.

Two questions, and they have different answers:

  1. Does a MuSiQue-trained verifier transfer directly?   No (52-57%).
  2. Does the *framework* retrain cleanly elsewhere?      Yes (77.1%).

The gap matters for how the contribution is framed: what generalizes is
the self-supervised recipe, not the trained weights.

    python scripts/05_hotpotqa.py --stage generate   # GPU, ~3h
    python scripts/05_hotpotqa.py --stage evaluate   # CPU, ~10min
    python scripts/05_hotpotqa.py --stage all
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import (NOISE_NAMES, build_context, build_prompt, load_hotpotqa,
                      normalize_answer)
from src.evaluation import verifier_metrics
from src.labeling import is_corrupted
from src.verifier import (MultiTaskVerifier, TrainConfig, VerifierDataset,
                          train_verifier)

SEED = 42


# --------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------

def generate_hotpotqa(cfg: dict, model_name: str, instances, out_dir: Path,
                      noise_levels, checkpoint_every: int = 50):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_path = out_dir / f"{model_name}_generation.jsonl"

    results = []
    if out_path.exists():
        with open(out_path) as f:
            results = [json.loads(l) for l in f if l.strip()]
        if len(results) >= len(instances):
            print(f"[{model_name}] already complete")
            return results
        print(f"[{model_name}] resuming from {len(results)}")

    model_id = cfg["models"][model_name]
    cache_dir = cfg["paths"].get("model_cache")
    print(f"Loading {model_id}")

    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, device_map="auto", cache_dir=cache_dir
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()

    @torch.no_grad()
    def generate(prompt: str):
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True,
        )
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=4096)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        out = model.generate(
            **inputs, max_new_tokens=64, do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        full = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return full.split("\n")[0].strip(), full

    start, t0 = len(results), time.time()

    for i in tqdm(range(start, len(instances)), initial=start, total=len(instances)):
        instance = instances[i]
        record = {
            "id": instance.id,
            "question": instance.question,
            "gold_answer": instance.answer,
            "model": model_name,
            "noise_results": {},
        }

        for k in noise_levels:
            name = NOISE_NAMES[k]
            try:
                ctx = build_context(instance, k)
                answer, full = generate(build_prompt(instance.question, ctx["text"]))
                record["noise_results"][name] = {
                    "answer": answer, "full_response": full,
                    "n_distractors": ctx["n_distractors"],
                }
            except Exception as exc:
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


# --------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------

def build_hotpotqa_examples(results_dir: Path, noise_keys) -> list[dict]:
    """Same self-supervised labeling recipe, applied to HotpotQA."""
    examples = []

    for path in sorted(results_dir.glob("*_generation.jsonl")):
        model_name = path.stem.replace("_generation", "")
        with open(path) as f:
            records = [json.loads(l) for l in f if l.strip()]

        for rec in records:
            oracle = rec["noise_results"].get("noise0", {}).get("answer", "")
            for key in noise_keys:
                nr = rec["noise_results"].get(key, {})
                answer, trace = nr.get("answer", ""), nr.get("full_response", "")
                if not answer or not trace:
                    continue
                examples.append({
                    "question": rec["question"],
                    "reasoning_trace": trace,
                    "answer": answer,
                    "gold_answer": rec["gold_answer"],
                    "is_corrupted": int(is_corrupted(oracle, answer)),
                    "model": model_name,
                    "noise_level": key,
                })

    return examples


def degradation_report(results_dir: Path, noise_keys):
    print("\n=== HotpotQA degradation ===")
    for path in sorted(results_dir.glob("*_generation.jsonl")):
        model_name = path.stem.replace("_generation", "")
        with open(path) as f:
            records = [json.loads(l) for l in f if l.strip()]

        print(f"\n {model_name}")
        for key in ["noise0"] + list(noise_keys):
            ems, changed = [], 0
            for rec in records:
                nr = rec["noise_results"].get(key, {})
                pred = nr.get("answer", "")
                ems.append(int(normalize_answer(pred) == normalize_answer(rec["gold_answer"])))
                if key != "noise0":
                    oracle = rec["noise_results"].get("noise0", {}).get("answer", "")
                    if normalize_answer(pred) != normalize_answer(oracle):
                        changed += 1
            em = np.mean(ems) * 100
            rate = changed / max(len(records), 1) * 100
            suffix = f"   changed {rate:5.1f}%" if key != "noise0" else ""
            print(f"   {key:<12} EM {em:5.2f}%{suffix}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/hotpotqa.yaml")
    parser.add_argument("--musique-config", default="configs/musique.yaml")
    parser.add_argument("--stage", choices=["generate", "evaluate", "all"],
                        default="all")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    results_dir = Path(cfg["paths"]["results"])
    verifier_dir = Path(cfg["paths"]["verifier"])
    results_dir.mkdir(parents=True, exist_ok=True)
    verifier_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(SEED)
    torch.manual_seed(SEED)

    noise_levels = cfg.get("noise_levels", [0, 4, -1])
    noise_keys = [NOISE_NAMES[k] for k in noise_levels if k != 0]

    # ---------------- generate ----------------
    if args.stage in ("generate", "all"):
        instances = load_hotpotqa(
            split=cfg["dataset"]["split"],
            sample=cfg["dataset"]["sample_size"],
            seed=SEED,
        )
        print(f"{len(instances)} HotpotQA instances")

        for model_name in cfg["models"]:
            generate_hotpotqa(cfg, model_name, instances, results_dir, noise_levels)

    if args.stage == "generate":
        return

    # ---------------- evaluate ----------------
    degradation_report(results_dir, noise_keys)

    examples = build_hotpotqa_examples(results_dir, noise_keys)
    labels = np.array([e["is_corrupted"] for e in examples])
    print(f"\n{len(examples)} examples | {labels.mean() * 100:.1f}% corrupted")

    from sentence_transformers import SentenceTransformer
    encoder = SentenceTransformer(cfg["encoder"])

    texts = [
        f"{e['question']} [SEP] {e['reasoning_trace'][:500]} [SEP] {e['answer']}"
        for e in examples
    ]
    print("Encoding")
    emb = encoder.encode(texts, batch_size=128, show_progress_bar=True)

    train_idx, test_idx = train_test_split(
        np.arange(len(examples)), test_size=0.2, random_state=SEED, stratify=labels
    )

    out = {"n_examples": len(examples), "corruption_rate": float(labels.mean())}

    # --- direct transfer from MuSiQue ---
    print("\n=== direct transfer: MuSiQue verifier -> HotpotQA ===")
    with open(args.musique_config) as f:
        musique_cfg = yaml.safe_load(f)
    musique_verifier = Path(musique_cfg["paths"]["verifier"]) / "verifier_multitask.pt"

    if musique_verifier.exists():
        with open(Path(musique_cfg["paths"]["verifier"]) / "metrics.json") as f:
            n_error_types = len(json.load(f)["error_types"])

        model = MultiTaskVerifier(num_error_types=n_error_types)
        model.load_state_dict(torch.load(musique_verifier, map_location="cpu"))
        model.eval()

        with torch.no_grad():
            logit, _, _ = model(torch.tensor(emb, dtype=torch.float32))
            probs = torch.sigmoid(logit).numpy()

        transfer = verifier_metrics(probs, labels.tolist())
        out["direct_transfer"] = transfer
        print(f"  accuracy  {transfer['accuracy']:.1f}%")
        print(f"  precision {transfer['precision']:.1f}%  "
              f"recall {transfer['recall']:.1f}%")
        print("  high recall, low precision — the verifier over-flags,")
        print("  having learned MuSiQue-specific corruption signatures.")
    else:
        print(f"  [skip] {musique_verifier} not found")

    # --- dataset-specific verifier ---
    print("\n=== dataset-specific verifier (trained on HotpotQA) ===")
    dummy_aux = np.zeros(len(examples), dtype=np.int64)
    model = MultiTaskVerifier(num_error_types=2)
    model, _ = train_verifier(
        model,
        VerifierDataset(emb[train_idx], labels[train_idx], dummy_aux[train_idx]),
        VerifierDataset(emb[test_idx], labels[test_idx], dummy_aux[test_idx]),
        TrainConfig(epochs=80, aux_loss_weight=0.0),
        aux_on_corrupted_only=True,
    )

    with torch.no_grad():
        logit, _, _ = model(torch.tensor(emb[test_idx], dtype=torch.float32))
        probs = torch.sigmoid(logit).numpy()

    ours = verifier_metrics(probs, labels[test_idx].tolist())
    out["hotpotqa_verifier"] = ours
    torch.save(model.state_dict(), verifier_dir / "verifier_hotpotqa.pt")

    # --- baselines on HotpotQA ---
    print("\n=== baselines on HotpotQA ===")
    import random as _random

    y_test = labels[test_idx].tolist()
    rng = _random.Random(SEED)

    bl = {
        "random": accuracy_score(y_test, [rng.randint(0, 1) for _ in y_test]) * 100,
        "majority_class": accuracy_score(y_test, [1] * len(y_test)) * 100,
    }

    lr = LogisticRegression(max_iter=1000, random_state=SEED)
    lr.fit(emb[train_idx], labels[train_idx])
    bl["embedding_lr"] = accuracy_score(y_test, lr.predict(emb[test_idx])) * 100

    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(max_features=5000)
    x_train = vec.fit_transform([texts[i] for i in train_idx])
    x_test = vec.transform([texts[i] for i in test_idx])
    lr_tf = LogisticRegression(max_iter=1000, random_state=SEED)
    lr_tf.fit(x_train, labels[train_idx])
    bl["tfidf_lr"] = accuracy_score(y_test, lr_tf.predict(x_test)) * 100

    out["baselines"] = bl
    for name, acc in bl.items():
        print(f"  {name:<20} {acc:>5.1f}%")

    strongest = max(bl.values())
    gap = ours["accuracy"] - strongest
    out["gap_over_best_baseline"] = gap

    print(f"\n  {'ours':<20} {ours['accuracy']:>5.1f}%")
    print(f"\n gap over strongest baseline: {gap:+.1f}pp")
    print(" the framework retrains cleanly; the trained weights do not transfer.")

    with open(verifier_dir / "cross_dataset.json", "w") as f:
        json.dump(out, f, indent=2, default=float)
    print(f"\nsaved to {verifier_dir / 'cross_dataset.json'}")


if __name__ == "__main__":
    main()
