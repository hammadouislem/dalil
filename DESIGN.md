# Dalil (دليل) — design and implementation notes

## 1. Problem

Travel information about Algeria is scattered (Wikipedia in three languages, a
thin Wikivoyage, official open data, the Ministry of Culture heritage map) and
most Algerians ask questions in **Darija**, often written in Latin letters with
digits for Arabic sounds ("wach afdal blasa f bejaia lel b7ar ?"). Generic
chatbots answer fluently but invent opening hours, prices and places.

Dalil's goals, in priority order:
1. **Grounded**: every fact comes from a retrieved passage and is cited `[n]`; when the
   knowledge base has no answer, it says so.
2. **Multilingual**: Darija (Arabizi), French, Arabic, English, answered in the user's language.
3. **Useful for travel**: place cards with map pins, live weather, multi-day itineraries.

## 2. Architecture

```
question ─► language ID ─► query rewrite ─► hybrid retrieval ─────────► abstain? ─► LLM (Qwen2.5-1.5B + LoRA) ─► SSE ─► React
            (fr/en/ar/     (Darija glossary   BM25 ∪ dense (e5)          (reranker        grounded prompt, cites [n]
             darija)        + LLM condense,    → RRF → wilaya prior       score < τ)
                            intent, days)      → cross-encoder rerank
                                         │
                                         ├─ intent = weather   → Open-Meteo forecast as a citable passage
                                         └─ intent = itinerary → deterministic planner (KB places, NN + 2-opt tour)
```

Code map: `dalil/ingest` (data collection) · `dalil/processing` (cards, chunking, corpus) ·
`dalil/rag` (text normalisation, retriever, rewrite) · `dalil/llm` (prompts, backends, language ID) ·
`dalil/tools` (weather, itinerary) · `dalil/chat.py` (orchestration) · `dalil/sft` (data + LoRA) ·
`dalil/eval` (metrics) · `backend/` (FastAPI) · `frontend/` (React) · `notebooks/` (Colab).

## 3. Knowledge base

| Source | How | Why |
|---|---|---|
| data-dz open-data API | 14 files: 4,258 tourism POIs, 1,081 cultural sites, 23 UNESCO entries, 587 beaches, 36 airports + routes, rail stations, wilaya polygons, monthly climate 1981-2025 | official, structured, geolocated |
| Wikivoyage fr/en | category crawl (64 pages) | travel-guide prose: get in, see, eat |
| Wikipedia fr/en/ar | **joined through Wikidata QIDs** carried by data-dz POIs (286 QIDs → 608 articles) + 41 seed overview articles | exact entity linking, no fuzzy name matching |
| Ministry of Culture heritage map | 690 pages, robots.txt crawl-delay (10 s) respected | the only description of many small sites (mostly Arabic) |

Excluded on purpose: data-dz's intercity-bus dataset is flagged *not redistributable*.

**Verbalised cards.** Tables are invisible to a text retriever, so structured rows are turned
into short French sentences by templates that only render existing fields (no generation, so
no hallucination): one card per named sight, one per wilaya for long lists (hotels, beaches,
hot springs), one per airport with its routes, and one overview per wilaya. The overview
includes 1991–2020 monthly climate normals (WMO normal period) and a derived "best time to
visit" (months with mean max between 18 and 30 °C). Each sight card also gives the nearest
airport and railway station (haversine distance).

**Chunking.** Section-aware: split on MediaWiki headings, drop boilerplate sections, pack
paragraphs into ≤ 220 words with 40 words of overlap, and prefix every chunk with
`Title › Section (Wilaya)` so it stays self-contained out of context.

**Geotagging.** Point-in-polygon (ray casting) against the 69 wilaya boundaries, then
inheritance through Wikidata QIDs for pages without coordinates. This raised wilaya coverage
from 90% to 97% of chunks.

Final corpus: **3,897 documents → 9,792 chunks** (6,554 fr / 2,146 ar / 1,092 en), all 69 wilayas.

## 4. Retrieval

* **BM25** (Robertson & Zaragoza, 2009) over normalised tokens: accents folded; Arabic
  diacritics, tatweel and alef/ta-marbuta variants unified (light normalisation in the spirit
  of Larkey et al.); no stemming, so proper nouns survive.
* **Dense**: `intfloat/multilingual-e5-base` (Wang et al., 2024) with `query:`/`passage:`
  prefixes, in a persistent **Chroma** collection (cosine, HNSW). It gives cross-lingual
  recall: an Arabic or English question can reach a French passage.
* **Reciprocal Rank Fusion** (Cormack et al., 2009), k = 60: rank-based, so no score calibration.
* **Wilaya prior**: a soft bonus (about one first-place RRF vote) for chunks in a wilaya named
  in the question. It is not a hard filter, because sites straddle borders.
* **Cross-encoder rerank**: `BAAI/bge-reranker-v2-m3` (Chen et al., 2024; Nogueira & Cho, 2019)
  on the fused top 20.
* **Abstention**: if the best rerank probability is below τ (0.10, to be tuned on the
  validation split), Dalil returns a fixed refusal in the user's language **without calling
  the LLM**, so a low-evidence answer cannot be hallucinated.

**Observed during development** (qualitative; the quantitative ablation is in §7):
* The reranker fixed precision, e.g. "Quand visiter Djanet ?" moved the *Djanet › Tourisme*
  section to rank 1 (score 0.95), ahead of POI cards.
* Darija in Arabizi was the failure case: "wach afdal blasa f bejaia lel b7ar ?" retrieved
  generic Béjaïa pages (max rerank score 0.02), while the French paraphrase found the beach
  card at 0.99. Fix: a **Darija→French travel glossary** expansion ("b7ar" → "mer plage")
  that is always on. The beach card is now rank 1.

## 5. Query understanding

Two layers, so the system degrades gracefully:
1. Rules (always on): glossary expansion, regex intent (itinerary / weather / qa) with day
   count, and follow-up inheritance for short questions.
2. LLM condense step (optional, the same model): rewrites the last turn into a standalone
   French query and returns JSON with intent and days. Any parse failure falls back to rules.
   Tested with base Qwen2.5-0.5B: "w l hotels lhih ?" after a Timgad turn became "Timgad hotels".

Language ID is a transparent heuristic, because generic LID models have no Darija/Arabizi
label: Arabic-script ratio, Arabizi digit-letters (3/7/9) and frequent Darija words, then
French and English stop-word votes.

## 6. Generation and fine-tuning

**Why fine-tune if we have RAG?** RAG supplies the *facts*; the fine-tune teaches the
*behaviour*: cite the right passage number, answer in the user's language (including
Darija), and refuse when the passages don't contain the answer. Base small models fail at
this. With base Qwen2.5-0.5B on our prompt, a French question got correct facts but **no
citations**, and a Darija question was answered **in French with the wrong facts**. The
course's NovaBot example fine-tuned *facts* into the weights and then hallucinated
unseen facts. Dalil keeps facts out of the weights.

**Data** (`dalil/sft/generate.py`): Gemini as teacher writes, per gold chunk, a question in an
assigned language (fr/darija/ar/en round-robin), a grounded answer citing [1], and a refusal.
Examples are then assembled with the *exact inference prompt*:
* 80% answerable: gold + 4 BM25 hard-negative distractors from other documents, shuffled,
  with the citation remapped to the gold's position;
* 20% unanswerable: distractors only, and the target is the refusal.

**What actually ran.**
* **Teacher choice.** The Gemini free tier (December 2026, read from AI Studio) allows 20
  requests/day for Gemini 3.8 Flash but 500/day for Gemini 3.5 Flash Lite, so the teacher is
  **Gemini 3.5 Flash Lite**.
* **Throughput.** 5 passages per request, 3 parallel requests under the 15 requests/minute cap,
  and outputs cached on Drive so runs are resumable.
* **Yield.** 1,500 sampled gold chunks → **1,050 accepted items**. Batches with malformed JSON
  were skipped (since fixed with JSON response mode), and items without the `[1]` citation
  were dropped.
* **Split.** The 1,050 items became **751 train / 131 val / 168 test** examples.
* **Length filter.** 105 training examples exceed the 2,048-token limit (long Arabic contexts) and
  are dropped rather than truncated, leaving 646 for training.

**Split by document** (70/15/15, seed 13), and distractors are drawn from the same split, so
no test passage is ever seen in training. The test split doubles as the RAG evaluation set.

**Training** (`dalil/sft/train.py`): LoRA (Hu et al., 2021) on Qwen2.5-1.5B-Instruct
(Qwen Team, 2024), r = 16, α = 32, dropout 0.05, all attention and MLP projections; lr 2e-4,
cosine schedule, 3% warmup, 2 epochs, effective batch 16, fp16 with fp32 adapters (a T4 has
no bf16), gradient checkpointing. **The loss is on assistant tokens only** (prompt labelled
−100); this was verified on the real tokenizer: 22 of 244 tokens trained, and the prompt is
an exact token prefix. The best checkpoint is chosen by validation loss.

## 7. Evaluation

All numbers below come from the Colab T4 run of 22 Dec 2026 (`data/eval/*.json`). The test set
is the held-out document split: **168 questions** (130 answerable, 38 unanswerable;
50 fr / 48 en / 38 ar / 32 Darija). Brackets are 95% bootstrap intervals (2,000 resamples).

### 7.1 Training

Training loss fell from 1.72 to 0.85, and validation loss from 1.19 (half an epoch) to 1.05,
0.99, then 0.98 (2 epochs). Validation loss was still slowly falling and never rose, so there is
no sign of overfitting at 2 epochs. The gain from more epochs would be small. 82 steps took
about 30 min on the T4.

### 7.2 Retrieval ablation (130 answerable questions, gold = the teacher's source chunk)

| Retrieval | Hit@1 | Hit@5 | MRR@10 | Doc Hit@5 | Latency |
|---|---|---|---|---|---|
| BM25 | 0.354 | 0.562 | 0.443 | 0.615 | 29 ms |
| Dense (e5-base) | 0.354 | 0.538 | 0.431 | 0.577 | 196 ms |
| Hybrid (RRF) | 0.392 | 0.569 | 0.467 | 0.608 | 42 ms |
| + wilaya prior | 0.392 | 0.585 | 0.473 | 0.615 | 53 ms |
| **+ rerank (bge-m3)** | **0.538** | 0.685 | **0.608** | 0.746 | 1,546 ms |
| + Darija glossary rewrite | 0.531 | **0.692** | 0.605 | **0.754** | 1,327 ms |

* **The cross-encoder is the largest single gain**: +14.6 points Hit@1 and +0.135 MRR over the
  fused list, and it lifts every language (en Hit@1 0.25 → 0.44, Darija 0.31 → 0.54). Its cost
  is about 1.5 s per query on a T4.
* **Hybrid beats either retriever alone**, but only modestly. The two are complementary by
  language: dense is better for English (Hit@5 0.47 vs 0.33 for BM25) and much worse for Darija
  (0.35 vs 0.65). e5 has seen little Arabizi, while BM25 still matches the place names.
* **The wilaya prior** gives a small Hit@5 gain (+1.5 points) at no cost.
* **The rule-based Darija rewrite does not help overall.** It raises English and leaves Hit@5
  unchanged, but lowers Darija Hit@1 (0.54 → 0.46) once the reranker is on. The glossary
  expansion seems to add noise the reranker already handled. The rewrite stays in the serving
  path because it resolves follow-up questions (conversation memory), which this single-turn
  test set doesn't measure.
* **English and Arabic are the weak spots** (Hit@5 0.58 and 0.52 after reranking vs 0.88 for
  French). The corpus is 67% French, so many en/ar questions must retrieve across languages.

### 7.3 Answer quality: {base, LoRA} × {closed-book, RAG}

| System | Citation acc. (n=130) | Abstention acc. (n=38) | False refusal (n=130) ↓ | Language match (n=168) | Faithfulness* | Correctness* |
|---|---|---|---|---|---|---|
| Base, closed-book | n/a | 0.37 [0.21–0.53] | 0.34 | 0.83 | 3.84 | 1.48 |
| LoRA, closed-book | n/a | 0.89 [0.79–0.97] | 0.79 | **0.97** | 4.67 | 1.90 |
| Base + RAG | 0.01 [0.00–0.02] | 0.18 [0.08–0.32] | **0.00** | 0.85 | 3.28 [2.76–3.78] | 2.88 [2.35–3.39] |
| **LoRA + RAG** | **0.79** [0.72–0.85] | **0.89** [0.79–0.97] | 0.13 [0.07–0.19] | 0.92 | **4.10** [3.67–4.51] | **3.61** [3.14–4.08] |

\*LLM judge (Gemini 3.5 Flash Lite, strict rubric, blind to the system) on the **first ~50
test questions per system**, the share the free-tier daily quota allowed. Treat these two
columns as indicative. The other columns cover the full test set.

What the results show:

* **The fine-tune teaches citing.** Base Qwen2.5-1.5B almost never cites the passage numbers
  even when told to (1%). After LoRA it cites the gold passage 79% of the time (93% fr, 83% en,
  74% ar, 54% Darija).
* **The fine-tune teaches refusing.** On unanswerable questions, base + RAG answers anyway from
  the distractor passages 82% of the time, e.g. inventing a founding date for a museum. LoRA + RAG
  refuses correctly 89% of the time.
* **The cost is over-refusal.** LoRA + RAG refuses 13% of answerable questions, and 27% for
  Darija, against 0% for the base model. This is the precision/recall trade-off of a model
  trained with 20% refusals. Lowering the refusal share in the SFT data, or adding
  answerable-but-hard examples, would move this point.
* **RAG supplies the facts.** Closed-book correctness is 1.5–1.9/5 for both models, and RAG
  roughly doubles it (base 2.88, LoRA 3.61).
* **Faithfulness alone is misleading.** LoRA closed-book scores the *highest* faithfulness
  (4.67) only because it refuses 79% of questions, and a refusal is trivially faithful. Its
  correctness (1.90) exposes this, which is why both scores are reported.
* **Language match.** LoRA improves it overall (0.85 → 0.92 with RAG), and most for Darija
  (0.50 → 0.78). The base model typically answers Darija questions in French or English.
* **Darija is still the weakest language.** Some 1.5B Darija outputs degrade into repetition
  ("3awed soual soual…"), and Darija has the most over-refusals. 646 training examples, a
  quarter of them Darija, is little data for a language the base model barely knows.

**A measurement fix, reported honestly.** The first refusal detector only recognised the
wording of our own refusal templates. It scored correct Arabic refusals ("لا تتوفر هذه
المعلومات…") and Darija refusals ("Samahli… ma fihomch") as failures, which reported LoRA + RAG
abstention as 0.58. The detector was broadened with generic "not available / sorry" markers in
each language; a random sample of 6 detections per system contained no false positives. The
saved answers were then re-scored without re-generating anything (`python -m
dalil.eval.generation --rescore`). The same change added the false-refusal column, so the
abstention gain is reported together with its cost.

## 8. Tools

* **Weather**: Open-Meteo (keyless). The forecast is injected as a citable passage, so it
  goes through the same grounding and citation path as any other source.
* **Itinerary planner**: the *structure* is deterministic and the LLM only describes it,
  which prevents invented stops and impossible routes.
  * Candidate places with coordinates in the region are scored by type prior, notability
    (log #chunks) and relevance.
  * Sub-sites within 3 km, or with the same name (e.g. Timgad's forum, theatre and baths),
    are merged into one stop.
  * City/region overview pages, intangible heritage (a ritual is not a stop) and placeholder
    names are excluded, as are places more than 250 km from the start.
  * Stops are ordered with a nearest-neighbour tour improved by 2-opt (Croes, 1958), then cut
    into days.
  * Distances are great-circle, and the plan says so.

## 9. Interface and serving

React + Leaflet, with an "Alger la Blanche" palette (whitewash, Mediterranean indigo, Tassili
ochre) and a Kufic wordmark (Reem Kufi) next to IBM Plex Sans Arabic for mixed-script text.
* **Signature interaction**: hovering a citation `[n]` makes its pin pulse on the map;
  itineraries draw colour-coded day routes.
* A "how this answer was built" panel shows the detected language, intent, rewritten query,
  per-stage ranks (BM25 / dense / fused), rerank score and timings.
* Bidirectional text is handled with `dir="auto"` and `<bdi>`.

FastAPI streams typed server-sent events and also serves the built React app. On Colab, a
single Cloudflare quick tunnel therefore exposes the whole demo. A mock backend allows UI
development and API tests without a GPU, and `DALIL_LLM=gemini` is a fallback for demo day.

## 10. Engineering notes from the Colab runs

Problems hit while running on free Colab and the free Gemini tier, and how each was fixed:

* **Retired model name.** A hard-coded model id returned 404 once the model was retired. The
  client now lists the models the key can use, and the teacher model is pinned explicitly.
* **Truncated JSON.** Newer Gemini models spend output tokens on "thinking", which cut the JSON
  short. The request now adds token headroom and uses JSON response mode, and a salvage parser
  keeps the valid items from a malformed reply.
* **Rate limits and overload.** 429 and 503 responses are retried with exponential backoff.
  Errors that cannot succeed on retry (400/401/403/404) stop the run immediately.
* **Library version change.** transformers 5.x removed `warmup_ratio` and `group_by_length`.
  Training arguments are now built against the installed version's signature, and the training
  and evaluation paths are smoke-tested on CPU with Qwen2.5-0.5B before using GPU time.
* **Uninterruptible processes.** Colab's stop button does not kill `!python` subprocesses, so
  every long step is resumable from Drive and a session restart is the safe way to stop.

## 11. Limitations and next steps

* Distances are great-circle; road data is not in the corpus.
* Lodging data (OpenStreetMap) has no prices or availability, and Dalil is told never to invent them.
* Darija coverage relies on a glossary plus the LLM rewrite; a Darija retrieval model would help.
* Wikivoyage coverage of Algeria is thin (64 pages), so Wikipedia dominates the prose.
* The LLM judge is a single model and covered only ~50 questions per system (free-tier quota);
  a small human-annotated subset would calibrate it.
* The test questions are written by the same teacher model as the training data, so they share
  its style; real user questions are likely harder.
* Over-refusal (13%, Darija 27%) is the main behaviour to fix next: rebalance the SFT refusal
  share and add hard answerable examples.
* Retrieval for English/Arabic questions over the French-dominated corpus is weak; translating
  the query to French before BM25 is the obvious next ablation.

## References

* Chen, J. et al. (2024). *BGE M3-Embedding: Multi-Lingual, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation.* arXiv:2402.03216.
* Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). *Reciprocal rank fusion outperforms Condorcet and individual rank learning methods.* SIGIR.
* Croes, G. A. (1958). *A method for solving traveling-salesman problems.* Operations Research 6(6).
* Hu, E. J. et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models.* arXiv:2106.09685 (ICLR 2022).
* Larkey, L. S., Ballesteros, L., & Connell, M. E. (2002). *Improving stemming for Arabic information retrieval: light stemming and co-occurrence analysis.* SIGIR.
* Lewis, P. et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS.
* Nogueira, R., & Cho, K. (2019). *Passage Re-ranking with BERT.* arXiv:1901.04085.
* Qwen Team (2024). *Qwen2.5 Technical Report.* arXiv:2412.15115.
* Robertson, S., & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond.* Foundations and Trends in IR.
* Wang, L. et al. (2024). *Multilingual E5 Text Embeddings: A Technical Report.* arXiv:2402.05672.
* Zheng, L. et al. (2023). *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* NeurIPS Datasets and Benchmarks.
