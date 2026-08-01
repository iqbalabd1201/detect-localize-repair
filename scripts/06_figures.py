#!/usr/bin/env python3
"""
Stage 6 — paper figures.

Reads whatever artifacts exist and skips figures whose inputs are
missing, so this is safe to run mid-pipeline.

  fig1_degradation       EM across noise levels, all models
  fig2_perhop            oracle vs full noise, split by hop count
  fig3_baselines         corruption detection, every method
  fig4_error_transition  error type distribution as noise grows
  fig5_roc_pr            ROC and precision-recall curves
  fig6_hop_repair        repair versus generic regeneration

    python scripts/06_figures.py
    python scripts/06_figures.py --format pdf
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import normalize_answer
from src.evaluation import exact_match

matplotlib.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 100,
})

NOISE_KEYS = ["noise0", "noise2", "noise4", "noise8", "noise_all"]
NOISE_X = [0, 2, 4, 8, 17]
NOISE_LABELS = ["0", "2", "4", "8", "All"]

MODEL_ORDER = ["qwen2.5-7b", "qwen2.5-3b", "phi-3.5-mini", "llama-3.2-3b"]
MODEL_LABELS = {
    "qwen2.5-7b": "Qwen2.5-7B",
    "qwen2.5-3b": "Qwen2.5-3B",
    "phi-3.5-mini": "Phi-3.5-mini",
    "llama-3.2-3b": "Llama-3.2-3B",
}
MODEL_STYLE = {
    "qwen2.5-7b": ("#2563EB", "s"),
    "qwen2.5-3b": ("#DC2626", "^"),
    "phi-3.5-mini": ("#F59E0B", "D"),
    "llama-3.2-3b": ("#16A34A", "o"),
}


def save(fig, out_dir: Path, name: str, fmt: str):
    path = out_dir / f"{name}.{fmt}"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  {path}")


def load_generation(results_dir: Path) -> dict:
    out = {}
    for path in sorted(results_dir.glob("*_generation.jsonl")):
        name = path.stem.replace("_generation", "")
        with open(path) as f:
            out[name] = [json.loads(l) for l in f if l.strip()]
    return out


def em_at(records, noise_key: str, hop_count: int | None = None) -> float:
    subset = records if hop_count is None else [
        r for r in records if r.get("hop_count") == hop_count
    ]
    if not subset:
        return float("nan")
    scores = [
        exact_match(
            r["noise_results"].get(noise_key, {}).get("answer", ""),
            r["gold_answer"],
            r.get("answer_aliases", []),
        )
        for r in subset
    ]
    return float(np.mean(scores)) * 100


# --------------------------------------------------------------------

def fig_degradation(generation, out_dir, fmt):
    fig, ax = plt.subplots(figsize=(7, 4.5))

    for model in MODEL_ORDER:
        if model not in generation:
            continue
        color, marker = MODEL_STYLE[model]
        ems = [em_at(generation[model], k) for k in NOISE_KEYS]
        ax.plot(NOISE_X, ems, marker=marker, color=color, linewidth=2,
                markersize=7, label=MODEL_LABELS[model], zorder=3)

    ax.set_xlabel("Number of distractors")
    ax.set_ylabel("Exact match (%)")
    ax.set_xticks(NOISE_X)
    ax.set_xticklabels(NOISE_LABELS)
    ax.set_ylim(0, 45)
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(loc="upper right", fontsize=10)

    fig.tight_layout()
    save(fig, out_dir, "fig1_degradation", fmt)


def fig_perhop(generation, out_dir, fmt):
    models = [m for m in ["qwen2.5-7b", "qwen2.5-3b", "phi-3.5-mini"]
              if m in generation]
    if not models:
        return

    fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 4),
                             sharey=True)
    if len(models) == 1:
        axes = [axes]

    hops = [2, 3, 4]
    for ax, model in zip(axes, models):
        oracle = [em_at(generation[model], "noise0", h) for h in hops]
        noisy = [em_at(generation[model], "noise_all", h) for h in hops]

        x = np.arange(len(hops))
        ax.bar(x - 0.18, oracle, 0.36, label="Oracle", color="#3B82F6", alpha=0.85)
        ax.bar(x + 0.18, noisy, 0.36, label="Full noise", color="#EF4444", alpha=0.85)

        # relative drop is the actual finding — annotate it
        for i, (o, n) in enumerate(zip(oracle, noisy)):
            if o > 0:
                ax.annotate(f"-{(o - n) / o * 100:.0f}%",
                            xy=(i + 0.18, n), xytext=(0, -14),
                            textcoords="offset points", ha="center",
                            fontsize=8, color="#991B1B", fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels([f"{h}-hop" for h in hops])
        ax.set_title(MODEL_LABELS[model], fontweight="bold", fontsize=11)
        ax.grid(axis="y", alpha=0.3, linestyle="--")

    axes[0].set_ylabel("Exact match (%)")
    axes[0].legend(fontsize=9)

    fig.tight_layout()
    save(fig, out_dir, "fig2_perhop", fmt)


def fig_baselines(baselines_path, verifier_path, out_dir, fmt):
    if not baselines_path.exists():
        print("  [skip] fig3 — run stage 3 first")
        return

    with open(baselines_path) as f:
        bl = json.load(f)

    ours = None
    if verifier_path.exists():
        with open(verifier_path) as f:
            ours = json.load(f)["multitask"]["accuracy"]

    spec = [
        ("random", "Random", "#94A3B8"),
        ("response_length", "Response length", "#94A3B8"),
        ("answer_length", "Answer length", "#94A3B8"),
        ("majority_class", "Majority class", "#94A3B8"),
        ("logprob_confidence", "Logprob confidence", "#FB923C"),
        ("self_verification", "Self-verification", "#FB923C"),
        ("self_consistency", "Self-consistency", "#FB923C"),
        ("embedding_lr", "Embedding + LR", "#60A5FA"),
        ("tfidf_lr", "TF-IDF + LR", "#60A5FA"),
    ]
    rows = [(label, bl[key]["accuracy"], color)
            for key, label, color in spec if key in bl]
    if ours is not None:
        rows.append(("Our verifier", ours, "#DC2626"))

    rows.sort(key=lambda r: r[1])

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.barh(range(len(rows)), [r[1] for r in rows],
                   color=[r[2] for r in rows], alpha=0.9,
                   edgecolor="white", linewidth=0.5)
    if ours is not None:
        bars[-1].set_edgecolor("#991B1B")
        bars[-1].set_linewidth(2)

    for i, (label, acc, _) in enumerate(rows):
        weight = "bold" if label == "Our verifier" else "normal"
        ax.text(acc + 0.6, i, f"{acc:.1f}%", va="center",
                fontsize=9, fontweight=weight)

    ax.axvline(50, color="gray", linestyle=":", alpha=0.6, linewidth=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=10)
    ax.set_xlabel("Corruption detection accuracy (%)")
    ax.set_xlim(0, 95)
    ax.grid(axis="x", alpha=0.2, linestyle="--")

    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(facecolor="#94A3B8", label="Heuristic"),
        Patch(facecolor="#FB923C", label="LLM-based"),
        Patch(facecolor="#60A5FA", label="ML"),
        Patch(facecolor="#DC2626", label="Ours"),
    ], fontsize=9, loc="lower right")

    fig.tight_layout()
    save(fig, out_dir, "fig3_baselines", fmt)


def fig_error_transition(generation, musique_path, out_dir, fmt):
    if not Path(musique_path).exists():
        print("  [skip] fig4 — MuSiQue file not found")
        return

    from src.data import load_musique
    from src.labeling import classify_error, is_corrupted

    instances = {i.id: i for i in load_musique(musique_path)}
    models = [m for m in ["qwen2.5-7b", "qwen2.5-3b", "phi-3.5-mini"]
              if m in generation]
    if not models:
        return

    types = ["first_hop", "final_hop", "synthesis", "mid_hop"]
    labels = ["First-hop", "Final-hop", "Synthesis", "Mid-hop"]
    colors = ["#DC2626", "#2563EB", "#F59E0B", "#16A34A"]
    markers = ["s", "^", "D", "o"]
    keys = NOISE_KEYS[1:]
    x = NOISE_X[1:]

    fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 4),
                             sharey=True)
    if len(models) == 1:
        axes = [axes]

    for ax, model in zip(axes, models):
        records = generation[model]
        for etype, label, color, marker in zip(types, labels, colors, markers):
            pct = []
            for key in keys:
                count = 0
                for rec in records:
                    instance = instances.get(rec["id"])
                    if instance is None:
                        continue
                    nr = rec["noise_results"].get(key, {})
                    oracle = rec["noise_results"].get("noise0", {}).get("answer", "")
                    corrupted = is_corrupted(oracle, nr.get("answer", ""))
                    if not corrupted:
                        continue
                    if classify_error(instance, nr.get("full_response", ""),
                                      True).value == etype:
                        count += 1
                pct.append(count / max(len(records), 1) * 100)

            ax.plot(x, pct, marker=marker, color=color, linewidth=2,
                    markersize=6, label=label)

        ax.set_xlabel("Number of distractors")
        ax.set_xticks(x)
        ax.set_xticklabels(NOISE_LABELS[1:])
        ax.set_title(MODEL_LABELS[model], fontweight="bold", fontsize=11)
        ax.grid(alpha=0.3, linestyle="--")

    axes[0].set_ylabel("Proportion of instances (%)")
    axes[0].legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    save(fig, out_dir, "fig4_error_transition", fmt)


def fig_roc_pr(verifier_dir, out_dir, fmt):
    metrics_path = verifier_dir / "metrics.json"
    emb_path = verifier_dir / "embeddings_standard.npy"
    examples_path = verifier_dir / "examples.json"

    if not all(p.exists() for p in [metrics_path, emb_path, examples_path]):
        print("  [skip] fig5 — run stage 2 first")
        return

    import torch
    from sklearn.metrics import (auc, precision_recall_curve, roc_auc_score,
                                 roc_curve)
    from sklearn.model_selection import train_test_split

    from src.verifier import MultiTaskVerifier

    with open(metrics_path) as f:
        metrics = json.load(f)
    with open(examples_path) as f:
        examples = json.load(f)

    emb = np.load(emb_path)
    labels = np.array([e["is_corrupted"] for e in examples])
    _, test_idx = train_test_split(
        np.arange(len(labels)), test_size=0.2, random_state=42, stratify=labels
    )

    model = MultiTaskVerifier(num_error_types=len(metrics["error_types"]))
    model.load_state_dict(
        torch.load(verifier_dir / "verifier_multitask.pt", map_location="cpu")
    )
    model.eval()

    with torch.no_grad():
        logit, _, _ = model(torch.tensor(emb[test_idx], dtype=torch.float32))
        probs = torch.sigmoid(logit).numpy()

    y = labels[test_idx]
    fpr, tpr, _ = roc_curve(y, probs)
    prec, rec, _ = precision_recall_curve(y, probs)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))

    ax1.plot(fpr, tpr, color="#DC2626", linewidth=2,
             label=f"Ours (AUC = {roc_auc_score(y, probs):.3f})")
    ax1.plot([0, 1], [0, 1], "--", color="#94A3B8", linewidth=1, label="Random")
    ax1.set_xlabel("False positive rate")
    ax1.set_ylabel("True positive rate")
    ax1.set_title("ROC", fontweight="bold")
    ax1.legend(fontsize=10)
    ax1.grid(alpha=0.2, linestyle="--")

    ax2.plot(rec, prec, color="#2563EB", linewidth=2,
             label=f"Ours (AUC = {auc(rec, prec):.3f})")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title("Precision-Recall", fontweight="bold")
    ax2.legend(fontsize=10)
    ax2.grid(alpha=0.2, linestyle="--")

    fig.tight_layout()
    save(fig, out_dir, "fig5_roc_pr", fmt)


def fig_hop_repair(repair_dir, out_dir, fmt):
    files = sorted(repair_dir.glob("*_comparison.json"))
    if not files:
        print("  [skip] fig6 — run stage 4 first")
        return

    data = {}
    for path in files:
        model = path.stem.split("_")[0]
        with open(path) as f:
            data[model] = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    # left: overall
    models = list(data)
    methods = ["original", "generic_regen", "hop_repair"]
    labels = ["Original", "Generic regen", "Hop repair"]
    colors = ["#94A3B8", "#F59E0B", "#DC2626"]

    x = np.arange(len(models))
    width = 0.26
    for i, (method, label, color) in enumerate(zip(methods, labels, colors)):
        vals = [data[m]["overall"].get(method, {}).get("em", 0) for m in models]
        offset = (i - 1) * width
        bars = ax1.bar(x + offset, vals, width, label=label, color=color, alpha=0.9)
        for bar, val in zip(bars, vals):
            ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.25,
                     f"{val:.1f}", ha="center", fontsize=8)

    ax1.set_xticks(x)
    ax1.set_xticklabels([MODEL_LABELS.get(m, m) for m in models])
    ax1.set_ylabel("Exact match (%)")
    ax1.set_title("Overall", fontweight="bold")
    ax1.legend(fontsize=9)
    ax1.grid(axis="y", alpha=0.3, linestyle="--")

    # right: gain by hop count
    for model in models:
        by_hop = data[model].get("by_hop_count", {})
        hops = sorted(by_hop, key=int)
        if not hops:
            continue
        deltas = [
            by_hop[h].get("hop_repair", 0) - by_hop[h].get("original", 0)
            for h in hops
        ]
        color, marker = MODEL_STYLE.get(model, ("#666666", "o"))
        ax2.plot([int(h) for h in hops], deltas, marker=marker, color=color,
                 linewidth=2, markersize=7, label=MODEL_LABELS.get(model, model))

    ax2.axhline(0, color="#94A3B8", linewidth=1, linestyle="--")
    ax2.set_xlabel("Hop count")
    ax2.set_ylabel("EM gain from hop repair (pp)")
    ax2.set_title("Gain by reasoning depth", fontweight="bold")
    ax2.set_xticks([2, 3, 4])
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3, linestyle="--")

    fig.tight_layout()
    save(fig, out_dir, "fig6_hop_repair", fmt)


# --------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/musique.yaml")
    parser.add_argument("--format", default="png", choices=["png", "pdf"])
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    results_dir = Path(cfg["paths"]["results"])
    verifier_dir = Path(cfg["paths"]["verifier"])
    repair_dir = Path(cfg["paths"]["repair"])
    baselines_dir = Path(cfg["paths"]["baselines"])
    out_dir = Path(cfg["paths"]["figures"])
    out_dir.mkdir(parents=True, exist_ok=True)

    generation = load_generation(results_dir)
    print(f"{len(generation)} models loaded\n")
    print("Generating figures:")

    if generation:
        fig_degradation(generation, out_dir, args.format)
        fig_perhop(generation, out_dir, args.format)
        fig_error_transition(generation, cfg["paths"]["musique_dev"],
                             out_dir, args.format)
    else:
        print("  [skip] fig1, fig2, fig4 — run stage 1 first")

    fig_baselines(baselines_dir / "baselines.json",
                  verifier_dir / "metrics.json", out_dir, args.format)
    fig_roc_pr(verifier_dir, out_dir, args.format)
    fig_hop_repair(repair_dir, out_dir, args.format)

    print(f"\nsaved to {out_dir}")


if __name__ == "__main__":
    main()
