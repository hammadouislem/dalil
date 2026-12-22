"""Generate the two Colab notebooks from source (keeps them reviewable in git).

  Dalil_1_build_train_eval.ipynb  index on GPU -> (SFT data) -> LoRA training -> evaluation
  Dalil_2_serve_demo.ipynb        FastAPI + React behind a Cloudflare quick tunnel (live demo)

Usage:  python notebooks/make_notebooks.py
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


def notebook(cells: list[dict]) -> dict:
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                         "kernelspec": {"name": "python3", "display_name": "Python 3"},
                         "language_info": {"name": "python"}}}


SETUP = [
    md("""
## 0 · Setup
Upload `dist/dalil_project.zip` (made by `python scripts/pack_for_colab.py`) to **Google Drive → MyDrive/DALIL/**.
Runtime → Change runtime type → **T4 GPU**.
"""),
    code("""
import os, subprocess, sys, json, time
from google.colab import drive
drive.mount('/content/drive')
DRIVE = '/content/drive/MyDrive/DALIL'
assert os.path.exists(f'{DRIVE}/dalil_project.zip'), 'Upload dalil_project.zip to MyDrive/DALIL first'
!rm -rf /content/DALIL && mkdir -p /content/DALIL && unzip -q -o {DRIVE}/dalil_project.zip -d /content/DALIL
%cd /content/DALIL
!nvidia-smi --query-gpu=name,memory.total --format=csv
"""),
    code("""
!pip install -q rank-bm25==0.2.2 "sentence-transformers>=3" "chromadb>=0.5" fastapi uvicorn peft datasets
import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__, 'cuda', torch.cuda.is_available())
"""),
    code("""
# Optional: Gemini key (only for SFT data generation, the LLM judge, or the Gemini fallback).
# Colab sidebar -> 🔑 Secrets -> add GEMINI_API_KEY and enable notebook access.
try:
    from google.colab import userdata
    os.environ['GEMINI_API_KEY'] = userdata.get('GEMINI_API_KEY')
    print('GEMINI_API_KEY loaded')
except Exception as e:
    print('No Gemini key (fine for serving with the local model):', type(e).__name__)
"""),
    md("### Knowledge base index (GPU: ~1-2 min). Cached in Drive so later sessions skip this."),
    code("""
INDEX_CACHE = f'{DRIVE}/index'
if os.path.exists(f'{INDEX_CACHE}/manifest.json'):
    !mkdir -p data/processed && cp -r {INDEX_CACHE} data/processed/index
    print(open('data/processed/index/manifest.json').read())
else:
    !python -m dalil.processing.build_corpus
    !python -m dalil.rag.build_index --device cuda --batch-size 128
    !cp -r data/processed/index {INDEX_CACHE}
"""),
]

NB1 = notebook([
    md("""
# Dalil · build, fine-tune, evaluate
1. Build the hybrid index on GPU.
2. Generate the synthetic grounded-QA dataset with Gemini (skipped if `data/sft/` is already in the zip).
3. LoRA fine-tune **Qwen2.5-1.5B-Instruct** (~40-60 min on a T4).
4. Evaluate retrieval (ablation ladder) and answers (base vs LoRA, closed-book vs RAG).

Seeds are fixed (data split 13, training 42); every config and metric is written to Drive.
"""),
    *SETUP,
    md("## 1 · Synthetic SFT data (Gemini teacher)"),
    md("""
Free-tier limits seen in AI Studio (Dec 2026): Gemini 3.8 Flash = 5 RPM / **20 RPD**; Gemini 3.5 Flash Lite =
15 RPM / **500 RPD**. ~300 teacher calls are needed, so the teacher is Flash Lite.
The teacher cache is on Drive: re-running this cell (same or next day) resumes where it stopped.
"""),
    code("""
from dalil.llm.backends import GeminiGenerator
if os.path.exists(f'{DRIVE}/sft/train.jsonl'):           # finished in an earlier session
    !mkdir -p data/sft && cp {DRIVE}/sft/*.jsonl data/sft/
if not os.path.exists('data/sft/train.jsonl'):
    assert os.environ.get('GEMINI_API_KEY'), 'Set the GEMINI_API_KEY secret first'
    lite = [m for m in GeminiGenerator(model='probe').list_models() if 'flash-lite' in m]
    os.environ['GEMINI_MODEL'] = next((m for m in lite if m.startswith('gemini-3.5-flash-lite')), lite[0])
    print('teacher:', os.environ['GEMINI_MODEL'])
    # 3 parallel calls under the 15 RPM cap.
    !python -m dalil.sft.generate --n 1500 --per-call 5 --rpm 12 --workers 3 --cache {DRIVE}/sft/teacher_raw.jsonl
    !mkdir -p {DRIVE}/sft && cp data/sft/*.jsonl {DRIVE}/sft/
!wc -l data/sft/*.jsonl
"""),
    code("""
ex = json.loads(open('data/sft/train.jsonl').readline())
print(ex['lang'], ex['answerable']); print(ex['messages'][-1]['content'][-400:]); print('TARGET:', ex['target'])
"""),
    md("## 2 · LoRA fine-tuning"),
    code("""
ADAPTER = f'{DRIVE}/adapter'
if os.path.exists(f'{ADAPTER}/adapter_config.json'):
    print('adapter already trained:', ADAPTER, '(delete the folder to retrain)')
else:
    !python -m dalil.sft.train --out {ADAPTER} --epochs 2 --lr 2e-4 --r 16
"""),
    code("""
import matplotlib.pyplot as plt
hist = json.load(open(f'{ADAPTER}/log_history.json'))
tr = [(h['step'], h['loss']) for h in hist if 'loss' in h]
ev = [(h['step'], h['eval_loss']) for h in hist if 'eval_loss' in h]
plt.plot(*zip(*tr), label='train'); plt.plot(*zip(*ev), 'o-', label='val')
plt.xlabel('step'); plt.ylabel('loss'); plt.title('LoRA SFT — Qwen2.5-1.5B'); plt.legend(); plt.grid(alpha=.3)
plt.savefig(f'{DRIVE}/loss_curve.png', dpi=150, bbox_inches='tight'); plt.show()
"""),
    md("## 3 · Evaluation"),
    code("""
!python -m dalil.eval.retrieval --device cuda
print(json.dumps({k: v['all'] for k, v in json.load(open('data/eval/retrieval_results.json')).items()}, indent=1))
"""),
    code("""
# Answers + automatic metrics (citation, abstention, language). No API calls.
!python -m dalil.eval.generation --adapter {ADAPTER} --limit 200 --no-judge
res = json.load(open('data/eval/generation_results.json'))
import pandas as pd
display(pd.DataFrame({k: v['all'] for k, v in res.items()}).T)
!mkdir -p {DRIVE}/eval && cp data/eval/* {DRIVE}/eval/
"""),
    md("""
### LLM-as-judge pass (run on a day with free Gemini quota)
Scores the saved answers for faithfulness / correctness. `--max-calls` keeps it within the daily quota;
re-running continues where it stopped (already-judged answers are skipped).
"""),
    code("""
!mkdir -p data/eval && cp {DRIVE}/eval/* data/eval/ 2>/dev/null; true
lite = [m for m in GeminiGenerator(model='probe').list_models() if 'flash-lite' in m]
os.environ['GEMINI_MODEL'] = next((m for m in lite if m.startswith('gemini-3.5-flash-lite')), lite[0])
!python -m dalil.eval.generation --judge-only --max-calls 450 --rpm 12
res = json.load(open('data/eval/generation_results.json'))
display(pd.DataFrame({k: v['all'] for k, v in res.items()}).T)
!cp data/eval/* {DRIVE}/eval/
"""),
])

NB2 = notebook([
    md("""
# Dalil · live demo server
FastAPI (retrieval + fine-tuned Qwen) and the React app on **one public URL** through a Cloudflare quick tunnel.
Run all cells, then open the printed `https://….trycloudflare.com` link.
"""),
    *SETUP,
    md("## Start the API"),
    code("""
ADAPTER = f'{DRIVE}/adapter'
env = dict(os.environ,
           DALIL_LLM='hf',
           DALIL_ADAPTER=ADAPTER if os.path.exists(f'{ADAPTER}/adapter_config.json') else '',
           DALIL_REWRITER='same',      # condense follow-ups with the same model ('gemini' if a key is set, 'none' = rules)
           DALIL_DEVICE='cuda', DALIL_RERANK='1', PYTHONUNBUFFERED='1')
print('adapter:', env['DALIL_ADAPTER'] or '(none: base model)')
server = subprocess.Popen([sys.executable, '-m', 'uvicorn', 'backend.app:app', '--host', '0.0.0.0', '--port', '8000'],
                          stdout=open('/content/api.log', 'w'), stderr=subprocess.STDOUT, env=env)
import requests
for _ in range(120):
    try:
        if requests.get('http://localhost:8000/api/health', timeout=2).ok: break
    except Exception: pass
    time.sleep(3)
print(requests.get('http://localhost:8000/api/health').json())
"""),
    code("""
# Smoke test through the API.
r = requests.post('http://localhost:8000/api/chat', json={'message': 'wach afdal blasa f bejaia lel b7ar ?'}, stream=True)
for line in r.iter_lines(decode_unicode=True):
    if line.startswith('data: '):
        ev = json.loads(line[6:])
        if ev['type'] == 'done': print(ev['answer']); print(ev['timings_ms'])
"""),
    md("## Public URL (Cloudflare quick tunnel, no account needed)"),
    code("""
!wget -q -nc https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /content/cloudflared && chmod +x /content/cloudflared
import re
tunnel = subprocess.Popen(['/content/cloudflared', 'tunnel', '--url', 'http://localhost:8000', '--no-autoupdate'],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in tunnel.stdout:
    m = re.search(r'https://[a-z0-9-]+\\.trycloudflare\\.com', line)
    if m:
        print('\\n🌍  Dalil is live at:', m.group(0)); break
"""),
    code("!tail -n 30 /content/api.log"),
])


if __name__ == "__main__":
    for name, nb in (("Dalil_1_build_train_eval.ipynb", NB1), ("Dalil_2_serve_demo.ipynb", NB2)):
        (HERE / name).write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
        print("wrote", name, len(nb["cells"]), "cells")
