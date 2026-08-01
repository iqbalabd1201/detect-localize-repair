"""
Hop repair: fix the broken step, keep the rest.

Generic regeneration throws away the whole reasoning chain and starts
over against the same noisy context. On Phi-3.5-mini that makes things
worse (-0.91pp). Repairing only the hop the verifier flagged, while
preserving the hops that were already correct, gains +2.5pp instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

from .data import Instance

HOP_NAMES = ["clean", "hop1", "hop2", "hop3", "hop4", "synthesis"]


# --------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------

# The first hop is where most corruption happens (52-71% of errors under
# full noise), so its prompt spends its budget on entity disambiguation
# rather than on chain-of-thought scaffolding.
FIRST_HOP_PROMPT = """I need to answer a complex question step by step.
The first step is most important — I need to correctly identify the main entity.

Question: {question}

Here is the sub-question for the first step:
{sub_question}

Documents:
{context}

Answer the sub-question in 1-5 words. Be very careful to identify the correct entity.
Answer:"""

# Later hops get the verified prefix, which shrinks the search space.
LATER_HOP_PROMPT = """I am answering a complex question step by step.
I already know: {prev_answers}

Now I need to answer:
{sub_question}

Documents:
{context}

Answer in 1-5 words:"""

# Every intermediate fact was right; only the final combination failed.
# No need to re-read the documents.
SYNTHESIS_PROMPT = """I have found the following facts:
{prev_answers}

Based on these facts, answer the original question.
Question: {question}

Answer in 1-5 words:"""

FINAL_ANSWER_PROMPT = """I answered a complex question step by step.

Question: {question}

My step-by-step answers:
{all_steps}

What is the final answer to the original question?
Answer in 1-5 words:"""

GENERIC_REGEN_PROMPT = """Some documents may be irrelevant. Be extra careful.
Answer in 1-5 words only.

Question: {question}
Documents:
{context}

Answer:"""


# --------------------------------------------------------------------
# Sub-question resolution
# --------------------------------------------------------------------

def resolve_sub_questions(instance: Instance,
                          overrides: Optional[Dict[int, str]] = None) -> List[Dict]:
    """
    Expand MuSiQue's "#2" placeholders into concrete answers.

    `overrides` substitutes a repaired answer for a given hop so that
    downstream hops reason over the corrected value instead of the
    original gold one.
    """
    overrides = overrides or {}
    resolved: List[Dict] = []

    for i, sq in enumerate(instance.sub_questions):
        text = sq.question
        for j, prev in enumerate(instance.sub_questions[:i]):
            replacement = overrides.get(j, prev.answer)
            text = text.replace(f"#{prev.id}", replacement)

        resolved.append({
            "idx": i,
            "id": sq.id,
            "question": text,
            "answer": overrides.get(i, sq.answer),
        })

    return resolved


# --------------------------------------------------------------------
# Repair
# --------------------------------------------------------------------

@dataclass
class RepairResult:
    answer: str
    method: str                  # "hop_repair" | "synthesis" | "generic_fallback"
    repaired_hop: Optional[int] = None
    steps: List[str] = None
    n_llm_calls: int = 0


def hop_repair(instance: Instance, failed_hop_name: str, context: str,
               generate_fn: Callable[[str], str]) -> RepairResult:
    """
    Repair the flagged hop and rebuild the answer from there.

    generate_fn takes a prompt and returns the model's short answer.
    Falls back to generic regeneration whenever the hop label is
    unusable — no decomposition available, "clean", or out of range.
    """
    sub_qs = instance.sub_questions

    if not sub_qs or failed_hop_name in ("clean", None):
        return generic_regenerate(instance, context, generate_fn)

    if failed_hop_name == "synthesis":
        resolved = resolve_sub_questions(instance)
        prev = "\n".join(
            f"Step {s['idx'] + 1}: {s['question']} → {s['answer']}" for s in resolved
        )
        answer = generate_fn(
            SYNTHESIS_PROMPT.format(prev_answers=prev, question=instance.question)
        )
        return RepairResult(answer, "synthesis", None, [prev], 1)

    try:
        failed_idx = int(failed_hop_name.replace("hop", "")) - 1
    except ValueError:
        return generic_regenerate(instance, context, generate_fn)

    if not 0 <= failed_idx < len(sub_qs):
        return generic_regenerate(instance, context, generate_fn)

    resolved = resolve_sub_questions(instance)
    calls = 0

    # 1. Keep the hops before the failure
    steps = [
        f"Step {i + 1}: {resolved[i]['question']} → {resolved[i]['answer']}"
        for i in range(failed_idx)
    ]
    prev_str = "\n".join(steps) if steps else "None yet"

    # 2. Regenerate only the failed hop
    prompt_tpl = FIRST_HOP_PROMPT if failed_idx == 0 else LATER_HOP_PROMPT
    repaired = generate_fn(
        prompt_tpl.format(
            question=instance.question,
            sub_question=resolved[failed_idx]["question"],
            context=context,
            prev_answers=prev_str,
        )
    )
    calls += 1
    steps.append(f"Step {failed_idx + 1}: {resolved[failed_idx]['question']} → {repaired}")

    # 3. Propagate the repaired value through the remaining hops
    downstream = resolve_sub_questions(instance, overrides={failed_idx: repaired})
    for i in range(failed_idx + 1, len(sub_qs)):
        step_answer = generate_fn(
            LATER_HOP_PROMPT.format(
                question=instance.question,
                sub_question=downstream[i]["question"],
                context=context,
                prev_answers="\n".join(steps),
            )
        )
        calls += 1
        steps.append(f"Step {i + 1}: {downstream[i]['question']} → {step_answer}")

    # 4. Synthesize
    final = generate_fn(
        FINAL_ANSWER_PROMPT.format(
            question=instance.question, all_steps="\n".join(steps)
        )
    )
    calls += 1

    return RepairResult(final, "hop_repair", failed_idx, steps, calls)


def generic_regenerate(instance: Instance, context: str,
                       generate_fn: Callable[[str], str]) -> RepairResult:
    """Baseline: re-prompt over the same noisy context, nothing preserved."""
    answer = generate_fn(
        GENERIC_REGEN_PROMPT.format(question=instance.question, context=context)
    )
    return RepairResult(answer, "generic_fallback", None, [], 1)
