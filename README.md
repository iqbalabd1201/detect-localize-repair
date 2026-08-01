# Detect, Localize, Repair

Self-supervised verification and hop-level correction for small language
models in multi-hop question answering.

> Paper under review at ACL Rolling Review (August 2026 cycle).

---

## What this is

Small language models (2–7B) lose most of their multi-hop QA accuracy
when retrieval returns distractor documents. This repository contains
the full pipeline for a three-stage response:

1. **Detect** — a self-supervised verifier flags corrupted reasoning
   without any human annotation
2. **Localize** — a retrieval-aware head predicts *which* reasoning hop
   failed
3. **Repair** — only the broken hop is regenerated; correct intermediate
   steps are preserved

The supervision signal is free: run the same model on gold-only context
and on gold+distractor context. If the answer changes, the noise
corrupted the reasoning.

---

## Headline results

MuSiQue dev, 2,417 instances, four models.

| Corruption detection | Accuracy |
|---|---|
| Random | 50.7 |
| Self-verification (LLM judges itself) | 48.1 |
| Self-consistency (5 samples) | 69.1 |
| TF-IDF + logistic regression | 77.4 |
| **Ours** | **85.8** |

ROC AUC 0.908 · F1 89.5 · hop localization 82.7%

| Repair under full noise | Qwen2.5-3B | Phi-3.5-mini |
|---|---|---|
| Original | 15.06 | 10.22 |
| Generic regeneration | 15.31 | **9.31** |
| **Hop repair** | **17.13** | **12.70** |

Generic regeneration *hurts* Phi-3.5-mini. Localized repair helps both.

Two findings worth flagging:

- **Small LLMs are anti-calibrated under noise.** Self-verification
  scores below random chance — a corrupted model is more likely to
  endorse its wrong answer than flag it.
- **Two-hop questions are more fragile than four-hop.** Not chain
  length but gold document density drives vulnerability: 2 gold docs
  among ~18 distractors versus 4 among ~16.

---

## Install

```bash
git clone https://github.com/<you>/detect-localize-repair.git
cd detect-localize-repair
pip install -r requirements.txt
```

Llama-3.2-3B is gated on HuggingFace:

```bash
huggingface-cli login
```

---

## Reproduce

Each stage checkpoints to disk and resumes on re-run, so a dropped
Colab session costs nothing.

```bash
# 1. Generate answers: 4 models x 5 noise levels x 2,417 instances
python scripts/01_generate.py --config configs/musique.yaml

# 2. Train the verifier + hop localization head
python scripts/02_train_verifier.py

# 3. Baselines: self-consistency, logprob, self-verification, TF-IDF
python scripts/03_baselines.py

# 4. Hop repair vs generic regeneration
python scripts/04_hop_repair.py --model qwen2.5-3b

# 5. Cross-dataset validation on HotpotQA
python scripts/05_hotpotqa.py --stage all

# 6. Paper figures
python scripts/06_figures.py
```

Stage 3 splits cleanly if you have no GPU handy:

```bash
python scripts/03_baselines.py --skip-llm   # heuristic + ML only, ~2 min
python scripts/03_baselines.py --llm-only   # the three LLM baselines
```

Compute: stage 1 needs ~25–35 GPU-hours on an L4. Stage 2 runs on CPU
in about 45 minutes. Stage 4 needs ~2 GPU-hours per model. Stage 5
needs ~3 GPU-hours for generation, then runs on CPU.

## Tests

```bash
pytest tests/
```

Covers answer normalization, deterministic noise injection, hop
localization, error classification, and downstream override
propagation — no GPU or model download required.

---

## Layout

```
src/
  data.py         MuSiQue / HotpotQA loading, noise injection
  labeling.py     self-supervised corruption labels, hop classification
  verifier.py     multi-task and retrieval-aware architectures
  repair.py       hop repair pipeline
  baselines.py    nine comparison methods
  evaluation.py   EM, F1, ROC, threshold sweep
scripts/          runnable stages
configs/          dataset and model settings
tests/            logic tests, no GPU needed
```

---

## Method

**Corruption labels.** For instance `i` under noise level `k`:

```
y_i = 1 if norm(â_i^{k=0}) ≠ norm(â_i^k) else 0
```

Corruption rates land between 43.7% and 93.8% depending on model and
noise level — balanced enough to train on directly.

**Hop labels.** MuSiQue ships gold sub-question decompositions. We
find the first hop whose gold answer no longer appears in the reasoning
trace. That gives `{clean, hop1..hop4, synthesis}`.

**Verifier.** A frozen MiniLM encoder feeds a shared MLP with two
heads. The retrieval-aware variant adds a document-title stream and a
bilinear cross-interaction between the trace and document
representations.

**Repair.** Keep gold answers for hops before the failure, regenerate
the failed hop with a focused sub-question prompt, propagate forward,
then synthesize.

---

## Limitations

Noise is injected by controlling the candidate pool rather than through
a live retriever. Corruption labels assume an answer change implies
corruption — occasionally noise flips a wrong answer to a right one.
Hop repair depends on gold decompositions; datasets without them need
automatic decomposition first. Cross-dataset transfer of a trained
verifier is weak (52–57%), though the framework itself retrains
cleanly on HotpotQA. Evaluation is English-only.

---

## Citation

```bibtex
@inproceedings{dlr2026,
  title     = {Detect, Localize, Repair: Self-Supervised Verification
               and Hop-Level Correction for Small Language Models in
               Multi-Hop Question Answering},
  author    = {Anonymous},
  booktitle = {Under review, ACL Rolling Review},
  year      = {2026}
}
```

## License

MIT. MuSiQue and HotpotQA carry their own licenses.
