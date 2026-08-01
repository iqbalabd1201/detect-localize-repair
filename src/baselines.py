"""
Nine baselines for corruption detection.

Heuristic  random, majority, answer length, response length
LLM-based  self-verification, logprob confidence, self-consistency
ML         TF-IDF + LR, embedding + LR

The LLM-based group is the interesting one. All three underperform a
small trained classifier, and self-verification lands *below* random —
a corrupted model does not know it is corrupted.
"""

from __future__ import annotations

import random
from collections import Counter
from typing import Callable, Dict, List, Optional

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from .data import normalize_answer


# --------------------------------------------------------------------
# Heuristic
# --------------------------------------------------------------------

def random_baseline(n: int, seed: int = 42) -> List[int]:
    rng = random.Random(seed)
    return [rng.randint(0, 1) for _ in range(n)]


def majority_baseline(n: int, majority_class: int = 1) -> List[int]:
    return [majority_class] * n


def length_threshold_baseline(lengths: List[int], labels: List[int],
                              search_range=range(1, 300, 5)) -> Dict:
    """
    Sweep a length cutoff and keep the best.

    Deliberately optimistic — the threshold is tuned on the same data it
    is scored on. Even so it tops out around 65%, which is the point.
    """
    best = {"accuracy": 0.0, "threshold": 0}
    for t in search_range:
        preds = [1 if l > t else 0 for l in lengths]
        acc = accuracy_score(labels, preds)
        if acc > best["accuracy"]:
            best = {"accuracy": acc, "threshold": t}
    return best


# --------------------------------------------------------------------
# LLM-based
# --------------------------------------------------------------------

SELF_VERIFY_PROMPT = """Given a question, a reasoning trace, and an answer,
determine if the answer is likely correct or incorrect.
Reply with ONLY "correct" or "incorrect".

Question: {question}
Reasoning: {trace}
Answer: {answer}

Verdict:"""


def self_verification_baseline(examples, generate_with_logprobs: Callable) -> Dict:
    """
    Ask the model to judge its own answer.

    generate_with_logprobs(prompt) -> (text, mean_logprob)
    """
    preds, logprobs, labels = [], [], []

    for e in examples:
        prompt = SELF_VERIFY_PROMPT.format(
            question=e.question, trace=e.reasoning_trace[:500], answer=e.answer
        )
        response, mean_lp = generate_with_logprobs(prompt)
        preds.append(1 if "incorrect" in response.lower() else 0)
        logprobs.append(mean_lp)
        labels.append(e.is_corrupted)

    return {
        "self_verification": {
            "accuracy": accuracy_score(labels, preds),
            "predictions": preds,
        },
        "logprobs": logprobs,
        "labels": labels,
    }


def logprob_threshold_baseline(logprobs: List[float], labels: List[int]) -> Dict:
    """Low confidence should mean corrupted. It does not, in practice."""
    best = {"accuracy": 0.0, "threshold": 0.0}
    for t in np.arange(-5.0, 0.0, 0.1):
        preds = [1 if lp < t else 0 for lp in logprobs]
        acc = accuracy_score(labels, preds)
        if acc > best["accuracy"]:
            best = {"accuracy": acc, "threshold": float(t)}
    return best


def self_consistency_baseline(examples, sample_fn: Callable[[str, int], List[str]],
                              n_samples: int = 5,
                              agreement_thresholds=np.arange(0.2, 1.0, 0.05)) -> Dict:
    """
    Sample repeatedly and treat disagreement as a corruption signal.

    Retrieval noise is systematic, not stochastic — the model converges
    on the same wrong answer every time. That is exactly the failure
    mode self-consistency cannot see.
    """
    agreements, labels = [], []

    for e in examples:
        samples = sample_fn(e.question, n_samples)
        normed = [normalize_answer(s) for s in samples]
        top_count = Counter(normed).most_common(1)[0][1]
        agreements.append(top_count / max(len(normed), 1))
        labels.append(e.is_corrupted)

    best = {"accuracy": 0.0, "threshold": 0.5}
    for t in agreement_thresholds:
        preds = [1 if a < t else 0 for a in agreements]
        acc = accuracy_score(labels, preds)
        if acc > best["accuracy"]:
            best = {"accuracy": acc, "threshold": float(t)}

    best["agreements"] = agreements
    return best


# --------------------------------------------------------------------
# Classical ML
# --------------------------------------------------------------------

def tfidf_baseline(train_texts, train_labels, test_texts, test_labels,
                   max_features: int = 5000, seed: int = 42) -> Dict:
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(max_features=max_features)
    x_train = vec.fit_transform(train_texts)
    x_test = vec.transform(test_texts)

    clf = LogisticRegression(max_iter=1000, random_state=seed)
    clf.fit(x_train, train_labels)

    return {"accuracy": accuracy_score(test_labels, clf.predict(x_test))}


def embedding_lr_baseline(train_emb, train_labels, test_emb, test_labels,
                          seed: int = 42) -> Dict:
    clf = LogisticRegression(max_iter=1000, random_state=seed)
    clf.fit(train_emb, train_labels)
    return {"accuracy": accuracy_score(test_labels, clf.predict(test_emb))}


# --------------------------------------------------------------------
# Ablation
# --------------------------------------------------------------------

INPUT_CONFIGS = {
    "full":           lambda e: f"{e.question} [SEP] {e.reasoning_trace[:500]} [SEP] {e.answer}",
    "q_trace":        lambda e: f"{e.question} [SEP] {e.reasoning_trace[:500]}",
    "q_answer":       lambda e: f"{e.question} [SEP] {e.answer}",
    "trace_answer":   lambda e: f"{e.reasoning_trace[:500]} [SEP] {e.answer}",
    "trace_only":     lambda e: e.reasoning_trace[:500],
    "answer_only":    lambda e: e.answer,
    "question_only":  lambda e: e.question,
}


def input_ablation(examples, encoder, train_idx, test_idx, seed: int = 42) -> Dict:
    """
    Which input components actually carry the signal?

    Under a linear probe the trace alone (74.0%) beats the full input
    (71.8%) — the question is identical across oracle and noisy
    conditions, so it adds variance without adding evidence. The MLP
    reaches 85.8% on that same full input, meaning the gain comes from
    modeling interactions a linear model cannot express.
    """
    labels = np.array([e.is_corrupted for e in examples])
    results = {}

    for name, fn in INPUT_CONFIGS.items():
        texts = [fn(e) for e in examples]
        emb = encoder.encode(texts, batch_size=128, show_progress_bar=False)

        clf = LogisticRegression(max_iter=1000, random_state=seed)
        clf.fit(emb[train_idx], labels[train_idx])
        results[name] = accuracy_score(labels[test_idx], clf.predict(emb[test_idx]))

    return dict(sorted(results.items(), key=lambda kv: -kv[1]))
