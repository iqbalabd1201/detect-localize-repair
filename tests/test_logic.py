"""
Logic tests that run without torch or a GPU.

    pytest tests/
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import (Document, Instance, SubQuestion, build_context,
                      normalize_answer)
from src.evaluation import compare_repair_methods, exact_match, token_f1
from src.labeling import classify_error, hop_label, is_corrupted, locate_failed_hop
from src.repair import resolve_sub_questions


def make_instance():
    return Instance(
        id="test_1",
        question="Who founded the company that made X?",
        answer="Alice",
        gold_docs=[Document(f"Gold{i}", f"gold text {i}", True) for i in range(2)],
        distractor_docs=[Document(f"Dist{i}", f"noise text {i}") for i in range(10)],
        sub_questions=[
            SubQuestion(1, "Who made X?", "AcmeCorp"),
            SubQuestion(2, "Who founded #1?", "Alice"),
        ],
    )


def test_normalize_answer():
    assert normalize_answer("The  Beatles!") == "beatles"
    assert normalize_answer("A Tale of Two Cities") == "tale of two cities"


def test_exact_match():
    assert exact_match("Paris", "paris") == 1
    assert exact_match("New York City", "NYC", ["New York City"]) == 1
    assert exact_match("London", "Paris") == 0


def test_token_f1():
    assert token_f1("New York City", "New York City") == 1.0
    assert token_f1("New York", "New York City") > 0.5
    assert token_f1("Paris", "London") == 0.0


def test_noise_injection_is_deterministic():
    """Reproducible ordering matters: otherwise retrieval position
    becomes an uncontrolled variable across runs."""
    inst = make_instance()
    assert build_context(inst, 4)["text"] == build_context(inst, 4)["text"]
    assert build_context(inst, 4)["n_distractors"] == 4
    assert build_context(inst, -1)["n_distractors"] == 10
    assert len(build_context(inst, 0)["gold_positions"]) == 2


def test_corruption_signal():
    assert is_corrupted("Alice", "Bob") is True
    assert is_corrupted("Alice", "alice") is False
    assert is_corrupted("The Beatles", "Beatles") is False


def test_locate_failed_hop():
    inst = make_instance()
    # all hop answers present -> synthesis failure (index == n_hops)
    assert locate_failed_hop(inst, "The company is AcmeCorp, founded by Alice") == 2
    assert locate_failed_hop(inst, "The company is AcmeCorp, founded by Bob") == 1
    assert locate_failed_hop(inst, "The company is Globex") == 0


def test_classify_error():
    inst = make_instance()
    assert classify_error(inst, "made by Globex", True).value == "first_hop"
    assert classify_error(inst, "AcmeCorp founded by Alice", True).value == "synthesis"
    assert classify_error(inst, "anything", False).value == "clean"


def test_hop_label():
    assert hop_label(0, 2, True) == "hop1"
    assert hop_label(2, 2, True) == "synthesis"
    assert hop_label(-1, 2, False) == "clean"


def test_sub_question_resolution():
    inst = make_instance()
    assert resolve_sub_questions(inst)[1]["question"] == "Who founded AcmeCorp?"


def test_override_propagates_downstream():
    """A repaired hop must flow into later sub-questions, or downstream
    hops keep reasoning over the value we just replaced."""
    inst = make_instance()
    r = resolve_sub_questions(inst, overrides={0: "Globex"})
    assert r[1]["question"] == "Who founded Globex?"


def test_compare_repair_methods():
    rows = [
        {"gold_answer": "Alice", "aliases": [], "hop_count": 2,
         "original_answer": "Bob", "generic_regen": "Bob", "hop_repair": "Alice",
         "verifier_corrupted": True, "verifier_failed_hop": "hop1"},
        {"gold_answer": "Paris", "aliases": [], "hop_count": 3,
         "original_answer": "Paris", "generic_regen": "Paris", "hop_repair": "Paris",
         "verifier_corrupted": False, "verifier_failed_hop": "clean"},
    ]
    out = compare_repair_methods(rows)
    assert out["overall"]["original"]["em"] == 50.0
    assert out["overall"]["hop_repair"]["em"] == 100.0
    assert out["overall"]["hop_repair"]["delta"] == 50.0
    assert out["by_failed_hop"]["hop1"]["n"] == 1
