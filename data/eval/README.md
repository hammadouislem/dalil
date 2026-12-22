# Evaluation results — Colab T4 run, 22 Dec 2026

Source: `notebooks/Dalil_1_build_train_eval.ipynb`, copied from Drive `MyDrive/DALIL/eval` and `adapter/`.
Summarised with interpretation in `DESIGN.md` §7.

| File | Content |
|---|---|
| `retrieval_results.json` | Retrieval ablation (6 variants), 130 answerable test questions, per language |
| `generation_results.json` | {base, LoRA} × {closed-book, RAG} on 168 test questions — **rescored** (see below) |
| `answers_*.jsonl` | Every generated answer with its per-question metrics |
| `log_history.json`, `loss_curve.png` | LoRA training / validation loss (82 steps, 2 epochs) |
| `original_run_scores/` | The same files exactly as the Colab run wrote them, before rescoring |

**Rescoring.** The original refusal detector missed Arabic/Darija refusals phrased differently
from our templates, under-reporting abstention (LoRA+RAG 0.58 → 0.89 after the fix). Only
`abstain_ok` was recomputed and `false_refusal` added, from the saved answers, with
`python -m dalil.eval.generation --rescore`; no answer was regenerated or edited.

**Judge coverage.** Faithfulness/correctness (Gemini 3.5 Flash Lite) cover the first ~50 test
questions per system (free-tier daily quota); all other metrics cover the full test set.
Finish later with `python -m dalil.eval.generation --judge-only` (resumable).
