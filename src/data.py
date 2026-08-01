"""Dataset loading and controlled noise injection."""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional

NOISE_LEVELS = [0, 2, 4, 8, -1]  # -1 means every available distractor
NOISE_NAMES = {0: "noise0", 2: "noise2", 4: "noise4", 8: "noise8", -1: "noise_all"}


# --------------------------------------------------------------------
# Types
# --------------------------------------------------------------------

@dataclass
class Document:
    title: str
    text: str
    is_gold: bool = False


@dataclass
class SubQuestion:
    """One hop of a gold decomposition."""
    id: int
    question: str
    answer: str
    support_idx: int = -1


@dataclass
class Instance:
    id: str
    question: str
    answer: str
    answer_aliases: List[str] = field(default_factory=list)
    gold_docs: List[Document] = field(default_factory=list)
    distractor_docs: List[Document] = field(default_factory=list)
    sub_questions: List[SubQuestion] = field(default_factory=list)

    @property
    def hop_count(self) -> int:
        return len(self.sub_questions)


# --------------------------------------------------------------------
# Answer normalization
# --------------------------------------------------------------------

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = re.compile(r"[^\w\s]")


def normalize_answer(s: str) -> str:
    """Lowercase, strip articles and punctuation, collapse whitespace."""
    s = _ARTICLES.sub(" ", s.lower().strip())
    s = _PUNCT.sub("", s)
    return " ".join(s.split())


# --------------------------------------------------------------------
# MuSiQue
# --------------------------------------------------------------------

def load_musique(path: str | Path, answerable_only: bool = True) -> List[Instance]:
    """Parse the MuSiQue jsonl release into Instance objects."""
    instances: List[Instance] = []

    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)

            if answerable_only and not raw.get("answerable", True):
                continue

            gold, distractors = [], []
            for p in raw["paragraphs"]:
                doc = Document(
                    title=p["title"],
                    text=p["paragraph_text"],
                    is_gold=p["is_supporting"],
                )
                (gold if p["is_supporting"] else distractors).append(doc)

            sub_qs = [
                SubQuestion(
                    id=step["id"],
                    question=step["question"],
                    answer=step["answer"],
                    support_idx=step.get("paragraph_support_idx", -1),
                )
                for step in raw.get("question_decomposition", [])
            ]

            instances.append(
                Instance(
                    id=raw["id"],
                    question=raw["question"],
                    answer=raw["answer"],
                    answer_aliases=raw.get("answer_aliases", []),
                    gold_docs=gold,
                    distractor_docs=distractors,
                    sub_questions=sub_qs,
                )
            )

    return instances


# --------------------------------------------------------------------
# HotpotQA
# --------------------------------------------------------------------

def load_hotpotqa(split: str = "validation", sample: Optional[int] = None,
                  seed: int = 42) -> List[Instance]:
    """Load the HotpotQA distractor setting via the datasets library."""
    from datasets import load_dataset

    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split=split)
    instances: List[Instance] = []

    for item in ds:
        item = dict(item)
        ctx = item["context"]

        if isinstance(ctx, dict):
            titles, sentences = ctx["title"], ctx["sentences"]
        else:
            titles = [c[0] for c in ctx]
            sentences = [c[1] for c in ctx]

        sf = item["supporting_facts"]
        gold_titles = set(sf["title"] if isinstance(sf, dict) else [s[0] for s in sf])

        gold, distractors = [], []
        for title, sents in zip(titles, sentences):
            doc = Document(title=title, text=" ".join(sents),
                           is_gold=title in gold_titles)
            (gold if doc.is_gold else distractors).append(doc)

        instances.append(
            Instance(
                id=item.get("_id", item.get("id", "")),
                question=item["question"],
                answer=item["answer"],
                gold_docs=gold,
                distractor_docs=distractors,
                sub_questions=[],  # HotpotQA has no gold decomposition
            )
        )

    if sample and sample < len(instances):
        instances = random.Random(seed).sample(instances, sample)

    return instances


# --------------------------------------------------------------------
# Noise injection
# --------------------------------------------------------------------

def _seed_for(instance_id: str) -> int:
    """Stable per-instance seed so document order is reproducible."""
    return int(hashlib.md5(instance_id.encode()).hexdigest()[:8], 16)


def build_context(instance: Instance, num_distractors: int) -> Dict:
    """
    Assemble gold documents plus `num_distractors` sampled distractors.

    Pass -1 to include every distractor. Ordering is shuffled with a
    per-instance seed so the same context is produced on every run —
    without this, retrieval position becomes an uncontrolled variable.
    """
    base = _seed_for(instance.id)

    if num_distractors == -1:
        selected = list(instance.distractor_docs)
    else:
        n = min(num_distractors, len(instance.distractor_docs))
        selected = random.Random(base + num_distractors).sample(
            instance.distractor_docs, n
        )

    docs = list(instance.gold_docs) + selected
    random.Random(base + num_distractors + 1).shuffle(docs)

    formatted = "\n\n".join(
        f"[Document {i + 1}] ({d.title})\n{d.text}" for i, d in enumerate(docs)
    )
    gold_titles = {d.title for d in instance.gold_docs}

    return {
        "text": formatted,
        "docs": docs,
        "n_docs": len(docs),
        "n_distractors": len(selected),
        "gold_positions": [i for i, d in enumerate(docs) if d.title in gold_titles],
    }


def iter_noise_conditions(instance: Instance) -> Iterator[tuple[str, Dict]]:
    """Yield (noise_name, context) for every configured noise level."""
    for k in NOISE_LEVELS:
        yield NOISE_NAMES[k], build_context(instance, k)


# --------------------------------------------------------------------
# Prompting
# --------------------------------------------------------------------

PROMPT_TEMPLATE = """Answer the following question based on the provided documents.
Give a short, concise answer (1-10 words).

Question: {question}

Documents:
{context}

Answer:"""


def build_prompt(question: str, context: str) -> str:
    return PROMPT_TEMPLATE.format(question=question, context=context)
