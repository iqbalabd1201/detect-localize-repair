"""
Self-supervised corruption labels and hop-level error classification.

The core idea: run the same model twice on the same question — once with
gold-only context, once with distractors added. If the answer changes,
the distractors corrupted the reasoning. No annotator required.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional

from .data import Instance, normalize_answer


class ErrorType(str, Enum):
    CLEAN = "clean"
    FIRST_HOP = "first_hop"
    MID_HOP = "mid_hop"
    FINAL_HOP = "final_hop"
    SYNTHESIS = "synthesis"
    UNKNOWN = "unknown"


# Verifier label space for the hop-localization head
HOP_CLASSES = ["clean", "hop1", "hop2", "hop3", "hop4", "synthesis"]
HOP_TO_IDX = {name: i for i, name in enumerate(HOP_CLASSES)}


@dataclass
class LabeledExample:
    question: str
    reasoning_trace: str
    answer: str
    gold_answer: str
    is_corrupted: int
    error_type: str
    failed_hop: int          # -1 when clean, len(hops) for synthesis errors
    hop_count: int
    model: str
    noise_level: str
    instance_id: str

    # retrieval-aware features
    doc_titles: str = ""
    gold_docs_in_trace: int = 0
    distractor_docs_in_trace: int = 0


def is_corrupted(oracle_answer: str, noisy_answer: str) -> bool:
    """The self-supervised signal: did the answer change under noise?"""
    return normalize_answer(oracle_answer) != normalize_answer(noisy_answer)


def locate_failed_hop(instance: Instance, trace: str) -> int:
    """
    Find the first hop whose gold answer is missing from the trace.

    Returns the 0-indexed hop, or len(sub_questions) when every hop
    answer is present but the final answer is still wrong — a synthesis
    failure rather than a retrieval failure.
    """
    if not instance.sub_questions:
        return -1

    trace_lower = trace.lower()
    for idx, sq in enumerate(instance.sub_questions):
        if sq.answer.lower() not in trace_lower:
            return idx

    return len(instance.sub_questions)


def classify_error(instance: Instance, trace: str, corrupted: bool) -> ErrorType:
    if not corrupted:
        return ErrorType.CLEAN

    failed = locate_failed_hop(instance, trace)
    n_hops = len(instance.sub_questions)

    if failed == -1:
        return ErrorType.UNKNOWN
    if failed >= n_hops:
        return ErrorType.SYNTHESIS
    if failed == 0:
        return ErrorType.FIRST_HOP
    if failed == n_hops - 1:
        return ErrorType.FINAL_HOP
    return ErrorType.MID_HOP


def hop_label(failed_hop: int, n_hops: int, corrupted: bool) -> str:
    """Map a hop index onto the verifier's label space."""
    if not corrupted or failed_hop == -1:
        return "clean"
    if failed_hop >= n_hops:
        return "synthesis"
    return f"hop{min(failed_hop + 1, 4)}"


def count_doc_mentions(instance: Instance, trace: str) -> tuple[int, int]:
    """How many gold vs distractor document titles surface in the trace."""
    lower = trace.lower()
    gold = sum(1 for d in instance.gold_docs if d.title.lower() in lower)
    dist = sum(1 for d in instance.distractor_docs if d.title.lower() in lower)
    return gold, dist


def build_training_set(
    generation_results: Dict[str, List[Dict]],
    instances_by_id: Dict[str, Instance],
    noise_keys: Optional[List[str]] = None,
) -> List[LabeledExample]:
    """
    Turn raw generation output into labeled training examples.

    `generation_results` maps model name to the per-instance records
    written by scripts/01_generate.py.
    """
    noise_keys = noise_keys or ["noise2", "noise4", "noise8", "noise_all"]
    examples: List[LabeledExample] = []

    for model_name, records in generation_results.items():
        for rec in records:
            instance = instances_by_id.get(rec["id"])
            if instance is None:
                continue

            oracle = rec["noise_results"].get("noise0", {}).get("answer", "")

            for noise_key in noise_keys:
                nr = rec["noise_results"].get(noise_key, {})
                answer = nr.get("answer", "")
                trace = nr.get("full_response", "")
                if not answer or not trace:
                    continue

                corrupted = is_corrupted(oracle, answer)
                failed = locate_failed_hop(instance, trace) if corrupted else -1
                err = classify_error(instance, trace, corrupted)
                gold_n, dist_n = count_doc_mentions(instance, trace)

                titles = " | ".join(
                    d.title for d in (instance.gold_docs + instance.distractor_docs)[:10]
                )

                examples.append(
                    LabeledExample(
                        question=instance.question,
                        reasoning_trace=trace,
                        answer=answer,
                        gold_answer=instance.answer,
                        is_corrupted=int(corrupted),
                        error_type=err.value,
                        failed_hop=failed,
                        hop_count=instance.hop_count,
                        model=model_name,
                        noise_level=noise_key,
                        instance_id=instance.id,
                        doc_titles=titles,
                        gold_docs_in_trace=gold_n,
                        distractor_docs_in_trace=dist_n,
                    )
                )

    return examples


def label_summary(examples: List[LabeledExample]) -> Dict:
    """Class balance and error distribution, for logging before training."""
    n = len(examples)
    n_corrupt = sum(e.is_corrupted for e in examples)

    return {
        "total": n,
        "corrupted": n_corrupt,
        "clean": n - n_corrupt,
        "corruption_rate": round(n_corrupt / max(n, 1), 4),
        "error_types": dict(Counter(e.error_type for e in examples).most_common()),
        "by_noise": {
            k: round(
                sum(e.is_corrupted for e in examples if e.noise_level == k)
                / max(sum(1 for e in examples if e.noise_level == k), 1),
                4,
            )
            for k in sorted({e.noise_level for e in examples})
        },
    }
