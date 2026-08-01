#!/usr/bin/env python3
"""
Stage 2 — train the verifier.

Trains three things:
  1. multi-task verifier (corruption + error type)     -> 85.8%
  2. retrieval-aware verifier (corruption + hop)       -> 86.4%, 82.7% hop
  3. cross-model transfer, holding out one model at a time

CPU is fine. About 45 minutes end to end.

    python scripts/02_train_verifier.py --config configs/musique.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import load_musique
from src.evaluation import threshold_sweep, verifier_metrics
from src.labeling import (HOP_TO_IDX, build_training_set, hop_label,
                          label_summary)
from src.verifier import (MultiTaskVerifier, RetrievalAwareVerifier,
                          TrainConfig, VerifierDataset, encode_examples,
                          train_verifier)

SEED = 42


def load_generation_results(results_dir: Path) -> dict:
    out = {}
    for path in sorted(results_dir.glob("*_generation.jsonl")):
        name = path.stem.replace("_generation", "")
        with open(path) as f:
            out[name] = [json.loads(l) for l in f if l.strip()]
        print(f"  {name}: {len(out[name])} records")
    return out


@torch.no_grad()
def collect_probabilities(model, dataset) -> tuple[list, list]:
    from torch.utils.data import DataLoader

    model.eval()
    probs, labels = [], []
    for x, y, _ in DataLoader(dataset, batch_size=256):
        logit, _, _ = model(x)
        probs.extend(torch.sigmoid(logit).numpy())
        labels.extend(y.int().numpy())
    return probs, labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/musique.yaml")
    parser.add_argument("--skip-transfer", action="store_true")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    results_dir = Path(cfg["paths"]["results"])
    out_dir = Path(cfg["paths"]["verifier"])
    out_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(SEED)
    torch.manual_seed(SEED)

    # ---------------- data ----------------
    print("Loading generation results")
    generation = load_generation_results(results_dir)

    instances = {i.id: i for i in load_musique(cfg["paths"]["musique_dev"])}
    examples = build_training_set(generation, instances)

    summary = label_summary(examples)
    print(f"\n{summary['total']} examples, "
          f"{summary['corruption_rate'] * 100:.1f}% corrupted")
    print("corruption rate by noise level:")
    for k, v in summary["by_noise"].items():
        print(f"  {k:<12} {v * 100:5.1f}%")
    print("error types:", summary["error_types"])

    # ---------------- encode ----------------
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(cfg["encoder"])

    print("\nEncoding (standard)")
    emb_std, _ = encode_examples(examples, encoder, retrieval_aware=False)

    print("Encoding (retrieval-aware)")
    emb_ra, scaler = encode_examples(examples, encoder, retrieval_aware=True)

    labels = np.array([e.is_corrupted for e in examples])
    error_types = sorted({e.error_type for e in examples if e.is_corrupted})
    err_to_idx = {t: i for i, t in enumerate(error_types)}
    error_labels = np.array(
        [err_to_idx.get(e.error_type, 0) if e.is_corrupted else 0 for e in examples]
    )
    hop_labels = np.array(
        [HOP_TO_IDX[hop_label(e.failed_hop, e.hop_count, bool(e.is_corrupted))]
         for e in examples]
    )

    train_idx, test_idx = train_test_split(
        np.arange(len(examples)), test_size=0.2, random_state=SEED, stratify=labels
    )

    # ---------------- multi-task verifier ----------------
    print("\n=== multi-task verifier ===")
    model_mt = MultiTaskVerifier(num_error_types=len(error_types))
    model_mt, _ = train_verifier(
        model_mt,
        VerifierDataset(emb_std[train_idx], labels[train_idx], error_labels[train_idx]),
        VerifierDataset(emb_std[test_idx], labels[test_idx], error_labels[test_idx]),
        TrainConfig(epochs=80),
        aux_on_corrupted_only=True,
    )

    test_ds_std = VerifierDataset(
        emb_std[test_idx], labels[test_idx], error_labels[test_idx]
    )
    probs, true = collect_probabilities(model_mt, test_ds_std)
    metrics_mt = verifier_metrics(probs, true)

    print(f"\naccuracy {metrics_mt['accuracy']:.1f}%  "
          f"f1 {metrics_mt['f1']:.1f}  "
          f"roc-auc {metrics_mt.get('roc_auc', 0):.4f}")

    torch.save(model_mt.state_dict(), out_dir / "verifier_multitask.pt")

    # ---------------- retrieval-aware verifier ----------------
    print("\n=== retrieval-aware verifier ===")
    # aux_on_corrupted_only=False: "clean" is a real hop class here
    model_ra = RetrievalAwareVerifier(num_hop_classes=len(HOP_TO_IDX))
    model_ra, _ = train_verifier(
        model_ra,
        VerifierDataset(emb_ra[train_idx], labels[train_idx], hop_labels[train_idx]),
        VerifierDataset(emb_ra[test_idx], labels[test_idx], hop_labels[test_idx]),
        TrainConfig(epochs=100),
        aux_on_corrupted_only=False,
    )

    test_ds_ra = VerifierDataset(
        emb_ra[test_idx], labels[test_idx], hop_labels[test_idx]
    )
    probs_ra, true_ra = collect_probabilities(model_ra, test_ds_ra)
    metrics_ra = verifier_metrics(probs_ra, true_ra)

    print(f"\naccuracy {metrics_ra['accuracy']:.1f}%  "
          f"roc-auc {metrics_ra.get('roc_auc', 0):.4f}")

    torch.save(model_ra.state_dict(), out_dir / "verifier_hop.pt")
    torch.save(scaler, out_dir / "feature_scaler.pt")

    # ---------------- threshold sweep ----------------
    print("\n=== threshold sweep ===")
    sweep = threshold_sweep(probs, true)
    print(f"{'thresh':>7} {'acc':>7} {'prec':>7} {'rec':>7} {'f1':>7}")
    for row in sweep:
        marker = "  <-" if row["threshold"] == 0.5 else ""
        print(f"{row['threshold']:>7.1f} {row['accuracy']:>6.1f}% "
              f"{row['precision']:>6.1f}% {row['recall']:>6.1f}% "
              f"{row['f1']:>6.1f}%{marker}")

    # ---------------- cross-model transfer ----------------
    transfer = {}
    if not args.skip_transfer:
        print("\n=== cross-model transfer ===")
        for held_out in generation:
            mask = np.array([e.model != held_out for e in examples])
            tr, te = np.where(mask)[0], np.where(~mask)[0]
            if len(te) == 0:
                continue

            print(f"\nholding out {held_out}")
            m = MultiTaskVerifier(num_error_types=len(error_types))
            m, _ = train_verifier(
                m,
                VerifierDataset(emb_std[tr], labels[tr], error_labels[tr]),
                VerifierDataset(emb_std[te], labels[te], error_labels[te]),
                TrainConfig(epochs=80),
                aux_on_corrupted_only=True,
                verbose=False,
            )
            p, t = collect_probabilities(
                m, VerifierDataset(emb_std[te], labels[te], error_labels[te])
            )
            acc = verifier_metrics(p, t)["accuracy"]
            transfer[held_out] = acc
            print(f"  {acc:.2f}%")

        print(f"\naverage {np.mean(list(transfer.values())):.2f}%")

    # ---------------- save ----------------
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(
            {
                "label_summary": summary,
                "multitask": metrics_mt,
                "retrieval_aware": metrics_ra,
                "threshold_sweep": sweep,
                "cross_model_transfer": transfer,
                "error_types": error_types,
            },
            f,
            indent=2,
            default=float,
        )

    np.save(out_dir / "embeddings_standard.npy", emb_std)
    np.save(out_dir / "embeddings_retrieval_aware.npy", emb_ra)
    with open(out_dir / "examples.json", "w") as f:
        json.dump([e.__dict__ for e in examples], f)

    print(f"\nsaved to {out_dir}")


if __name__ == "__main__":
    main()
