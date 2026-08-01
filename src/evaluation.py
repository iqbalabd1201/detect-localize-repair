"""Evaluation metrics for answers and verifiers."""

from __future__ import annotations

import collections
from typing import Dict, List, Optional, Sequence

import numpy as np

from .data import normalize_answer


# --------------------------------------------------------------------
# Answer quality
# --------------------------------------------------------------------

def exact_match(prediction: str, gold: str,
                aliases: Optional[Sequence[str]] = None) -> int:
    candidates = [gold] + list(aliases or [])
    return max(
        int(normalize_answer(prediction) == normalize_answer(c)) for c in candidates
    )


def token_f1(prediction: str, gold: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()

    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)

    common = collections.Counter(pred_tokens) & collections.Counter(gold_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def evaluate_answers(predictions: List[str], golds: List[str],
                     aliases: Optional[List[Sequence[str]]] = None) -> Dict:
    aliases = aliases or [[] for _ in golds]
    ems = [exact_match(p, g, a) for p, g, a in zip(predictions, golds, aliases)]
    f1s = [token_f1(p, g) for p, g in zip(predictions, golds)]
    return {
        "em": float(np.mean(ems)) * 100,
        "f1": float(np.mean(f1s)) * 100,
        "n": len(ems),
    }


# --------------------------------------------------------------------
# Verifier quality
# --------------------------------------------------------------------

def verifier_metrics(probs: Sequence[float], labels: Sequence[int],
                     threshold: float = 0.5) -> Dict:
    from sklearn.metrics import auc, precision_recall_curve, roc_auc_score

    preds = [1 if p > threshold else 0 for p in probs]

    tp = sum(1 for p, l in zip(preds, labels) if p == 1 and l == 1)
    fp = sum(1 for p, l in zip(preds, labels) if p == 1 and l == 0)
    fn = sum(1 for p, l in zip(preds, labels) if p == 0 and l == 1)
    tn = sum(1 for p, l in zip(preds, labels) if p == 0 and l == 0)

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)

    out = {
        "accuracy": (tp + tn) / max(len(labels), 1) * 100,
        "precision": precision * 100,
        "recall": recall * 100,
        "f1": 2 * precision * recall / max(precision + recall, 1e-8) * 100,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "flagged_rate": (tp + fp) / max(len(labels), 1) * 100,
    }

    if len(set(labels)) > 1:
        out["roc_auc"] = roc_auc_score(labels, probs)
        prec_curve, rec_curve, _ = precision_recall_curve(labels, probs)
        out["pr_auc"] = auc(rec_curve, prec_curve)

    return out


def threshold_sweep(probs: Sequence[float], labels: Sequence[int],
                    thresholds: Sequence[float] = (0.2, 0.3, 0.4, 0.5,
                                                   0.6, 0.7, 0.8, 0.9)) -> List[Dict]:
    """
    Precision/recall trade-off across thresholds.

    Worth reporting rather than just picking the best: in deployment the
    right operating point depends on whether a wasted regeneration or a
    missed corruption costs more.
    """
    rows = []
    for t in thresholds:
        m = verifier_metrics(probs, labels, threshold=t)
        m["threshold"] = t
        rows.append(m)
    return rows


# --------------------------------------------------------------------
# Repair comparison
# --------------------------------------------------------------------

def compare_repair_methods(results: List[Dict],
                           methods: Sequence[str] = ("original", "generic_regen",
                                                     "hop_repair")) -> Dict:
    """
    Overall, per-hop-count, and per-predicted-failure-hop breakdowns.

    The aggregate number hides the interesting part: generic
    regeneration and hop repair diverge most on exactly the error types
    the verifier localizes best.
    """
    overall = {m: [] for m in methods}
    by_hop_count = collections.defaultdict(lambda: {m: [] for m in methods})
    by_failed_hop = collections.defaultdict(lambda: {m: [] for m in methods})

    for r in results:
        gold = r["gold_answer"]
        aliases = r.get("aliases", [])

        for m in methods:
            answer = r["original_answer"] if m == "original" else r.get(m, r["original_answer"])
            em = exact_match(answer, gold, aliases)

            overall[m].append(em)
            by_hop_count[r["hop_count"]][m].append(em)
            if r.get("verifier_corrupted"):
                by_failed_hop[r.get("verifier_failed_hop", "unknown")][m].append(em)

    baseline = float(np.mean(overall["original"])) * 100

    return {
        "overall": {
            m: {
                "em": float(np.mean(v)) * 100,
                "delta": float(np.mean(v)) * 100 - baseline,
            }
            for m, v in overall.items()
        },
        "by_hop_count": {
            str(h): {m: float(np.mean(v)) * 100 for m, v in d.items() if v}
            for h, d in sorted(by_hop_count.items())
        },
        "by_failed_hop": {
            str(h): {
                **{m: float(np.mean(v)) * 100 for m, v in d.items() if v},
                "n": len(d["original"]),
            }
            for h, d in by_failed_hop.items()
        },
    }


def cross_model_transfer(results: Dict[str, float]) -> Dict:
    """Held-out-model accuracies plus their mean."""
    return {
        "per_model": results,
        "average": float(np.mean(list(results.values()))),
        "min": min(results.values()),
        "max": max(results.values()),
    }
