# Email Copilot — AI Email Suggested-Response System

## 📸 Project Preview

### 🌐 Web Application

![Web Light]<img width="1527" height="862" alt="image" src="https://github.com/user-attachments/assets/a85171dc-e52c-4279-8032-5c52c6e55bb2" />


![Web Dark]<img width="1578" height="887" alt="image" src="https://github.com/user-attachments/assets/3974f722-65f3-4ba8-a655-dbc4f81146e6" />


### 🧩 Chrome Extension

![Extension Image 1]<img width="1918" height="1018" alt="image" src="https://github.com/user-attachments/assets/2844387e-89cf-4cb0-ac31-dcfe66311a16" />


![Extension Image 2]<img width="1918" height="1017" alt="image" src="https://github.com/user-attachments/assets/ba46ac7b-348f-48a9-a3fd-d10a729db88d" />


Given an incoming email, this system drafts a suggested reply with an LLM
(Google Gemini 2.5 Flash), grounds that draft in a dataset of past
email/reply pairs via retrieval, and then **scores the draft** on a
multi-dimensional accuracy rubric — with a per-response explanation and an
aggregate system-level report — rather than trusting a single opaque number.

It ships three ways to use it:

- A **web dashboard** (`frontend/`) — paste an email, get a reply, see why it
  scored the way it did, and browse the full offline evaluation report.
- A **Chrome extension** (`extension/`) — the same generate-and-score flow
  from a popup, for working directly next to your inbox.
- A **FastAPI backend** (`api/`) that both of the above call, and that you
  can hit directly.

This repo was substantially reworked from an earlier hackathon-style version
(see [`AI tool usage`](#ai-tool-usage) below) to close two real gaps: the
original generator never looked at the dataset at inference time (pure
zero-shot prompting), and the evaluation pipeline was a set of arbitrarily
weighted metrics with a hardcoded, never-actually-computed "grammar" score
and no check that a reply answered what was asked.

---

## Table of contents

1. [Dataset](#1-dataset)
2. [Generation: retrieval-grounded prompting](#2-generation-retrieval-grounded-prompting)
3. [Accuracy / evaluation system](#3-accuracy--evaluation-system)
4. [Architecture & repo layout](#4-architecture--repo-layout)
5. [API reference](#5-api-reference)
6. [How to run everything](#6-how-to-run-everything)
7. [Results](#7-results)
8. [Known limitations & honest caveats](#8-known-limitations--honest-caveats)
9. [AI tool usage](#ai-tool-usage)

---

## 1. Dataset

`dataset/emails.json` (100 rows) + `dataset/emails.csv` (same data). Each row:

```json
{
  "id": 1,
  "subject": "Query Regarding Health Insurance Deductible",
  "sender_name": "Liam Parker",
  "incoming_email": "Dear HR Team, ...",
  "ideal_reply": "Dear Liam, ...",
  "intent": "Information gathering",
  "sentiment": "Neutral",
  "urgency": "Low",
  "tone": "Confident",
  "category": "HR Query",
  "difficulty": "Hard"
}
```

**Provenance**: fully synthetic. `dataset/generate_dataset.py` prompts Gemini
2.5 Flash to write batches of realistic business email/reply pairs across a
rotating list of categories, tones, and difficulty levels, de-duplicates by
exact incoming-email text, and writes incrementally so the run is resumable.
No real email data (no PII, no scraped corpus) is involved anywhere.

**Honest distribution** — this is the actual realized spread in the 100
rows shipped, not the larger category/tone list the generation prompt draws
from:

| Category | Count |
|---|---|
| HR Query | 20 |
| Feature Request | 20 |
| Customer Complaint | 20 |
| Subscription Cancellation | 10 |
| Meeting Scheduling | 10 |
| Refund Request | 10 |
| Product Feedback | 10 |

Tone is more skewed: **Empathetic** (30), **Professional** (21),
**Confident** (20), and **Friendly** (20) make up 91 of the 100 rows; the
remaining 9 are one-off long-tail labels (Formal, Direct, Polite,
Formal-Urgent, etc.) that appeared once each. Difficulty: Hard 50 / Easy 30
/ Medium 20.

**Why this is still representative enough to build on**: every category
that exists has a double-digit sample count, which is enough for the
TF-IDF retriever (§2) to find a same-category example most of the time, and
real business-email traffic is itself category- and tone-skewed (most
inboxes see far more routine complaints/requests than exotic edge cases).

**Where it's honestly weak, and what I'd fix with more time**: the tone
label set is long-tailed rather than the clean 5-tone spread implied by an
earlier draft of this README, and 100 rows across 7 categories means some
categories have as few as 10 examples — thin enough that retrieval quality
for those categories is more brittle. A production version of this system
would either constrain generation to a fixed, enforced tone/category
taxonomy up front, or run enough batches to guarantee a minimum count per
cell of the category×tone grid. I chose not to spend a long rate-limited
regeneration run patching this after the fact, and documented the gap here
instead of overstating the dataset.

---

## 2. Generation: retrieval-grounded prompting

`generation/generator.py` → `generate_reply(email, tone, length,
additional_instruction, api_key, use_retrieval=True, k=3)`.

**Retrieval** (`generation/retrieval.py`): a `TfidfVectorizer` (scikit-learn)
fit once over all 100 dataset rows, on a composite text field
`incoming_email + category*3 + tone*2` — repeating the category/tone tokens
is a crude term-weighting trick that biases matches toward the same
category and tone without needing a second model. At generation time, the
new email is vectorized against the same fitted vocabulary and the top-`k`
(default 3) rows by cosine similarity are pulled as few-shot examples. If
the best match is below a similarity floor (0.05, checked empirically
against real queries — see below), the system **falls back to zero-shot**
generation instead of injecting a misleading example.

```
>>> retriever.retrieve("Hi, I wanted to ask about my refund status for order 12345, could you check?", k=3)
id=65  Refund Request  Professional  similarity=0.178
id=62  Refund Request  Professional  similarity=0.145
id=61  Refund Request  Professional  similarity=0.137

>>> retriever.retrieve("asdlkj qwoiue zxcvb", k=3)
[]   # correctly falls back to zero-shot — nothing clears the 0.05 floor
```

**Why TF-IDF instead of embeddings**: I considered Gemini's embedding API
and a local sentence-transformer. Both were rejected for this dataset size:
a Gemini embedding call adds a second network round-trip and a second
failure mode on top of an already free-tier-throttled key; a local
sentence-transformer pulls in `torch`, adding several hundred MB and real
cold-start latency to a Render free-tier deploy. For 100 short business
emails where category and tone already give strong lexical signal, TF-IDF
is free, deterministic, adds no latency or API cost per request, and is
easy for a reviewer to reason about. A larger, more topically diverse
corpus would likely justify switching to embeddings for better semantic
recall — this is a deliberate, size-appropriate trade-off, not an oversight.

**Why prompting/RAG instead of fine-tuning**: fine-tuning Gemini needs a
much larger, cleaner dataset than 100 synthetic rows to avoid overfitting
to this dataset's specific phrasing, costs real money and time per
iteration, and produces a model that's opaque about *why* it drafted what
it drafted. Retrieval-augmented prompting gets grounding from the same
dataset, is inspectable (the retrieved examples are returned in the API
response, so the UI can show exactly what informed a reply), and costs
nothing beyond the generation call itself.

**Prompt construction** (`generation/prompts.py`): retrieved examples are
framed explicitly as *style/structure guidance only*, with an instruction
not to reuse specific facts from them unless they also appear in the new
email — this directly targets the hallucination risk that few-shot
grounding itself introduces (a model copying a dollar figure or date from
an exemplar into an unrelated new reply).

**Leave-one-out**: when batch-generating a reply for a dataset row during
benchmarking, retrieval excludes that row's own id (`generation/
batch_generate.py`). Without this, a row could retrieve its own
`ideal_reply` as a "past example" and trivially inflate its own downstream
evaluation score.

---

## 3. Accuracy / evaluation system

This is the part of the system this challenge weighs heaviest, so here is
the actual reasoning, not just the formula.

### 3.1 What "accurate" means for a reply

Exact-match against a reference reply is the wrong bar — there are many
legitimate ways to phrase a good reply, so **BLEU was dropped entirely**:
it's an n-gram precision metric built for translation, and it actively
penalizes legitimate wording diversity. Four dimensions replace the
original five-metric, arbitrarily-weighted blend:

| Dimension | Status | Why |
|---|---|---|
| **Coverage** — did the reply address every question/request in the incoming email? | **New** | The most legible, requirement-driven notion of "accurate" for a reply. Didn't exist in the original pipeline at all. |
| **LLM-judge qualitative** — professionalism, tone match, grammar, conciseness (1–10 each) | Kept, trimmed | Dropped the original's vague `completeness`/`helpfulness` sub-scores since Coverage now does that job concretely and measurably. |
| **Non-hallucination** — does the reply state a fact/number/date/commitment not present in or inferable from the incoming email? | **New** | Directly targets "don't invent facts," a stated system requirement. |
| **BERTScore** vs. the dataset's `ideal_reply` | Kept, **offline-only** | Genuine semantic-similarity signal, but needs a reference reply that only exists for the 100 dataset rows — architecturally can't run for a brand-new live email. |
| ROUGE-L, length-vs-reference ratio | Demoted to diagnostic columns | Still computed and reported in `results/local_scores.csv`, just not weighted into the score — same "many valid phrasings" problem as BLEU, milder. |
| Hardcoded `Grammar = 1.0` | **Deleted** | It was never actually computed in the original pipeline. The judge's own `grammar` sub-score replaces it honestly. |

### 3.2 Coverage + hallucination check (`evaluation/coverage.py`)

One Gemini call does three things at once for a given (incoming email,
reply) pair — extraction, classification, and a hallucination scan — rather
than three separate calls, since splitting them would double latency/cost
for no accuracy benefit:

1. List the sender's distinct asks (questions/requests), ignoring
   pleasantries.
2. Classify each as `answered` / `partial` / `missed`.
3. Flag any fact/number/date/commitment in the reply not present in or
   inferable from the incoming email.

```
coverage_score = (answered + 0.5 * partial) / max(1, n_asks)
```
Defined as `1.0` when there are zero asks (a pure thank-you/FYI email has
nothing to miss). `hallucination_score` is a coarse penalty — `1.0` / `0.5`
/ `0.0` for 0 / 1 / 2+ flagged items — deliberately not fine-grained, since
in practice hallucination is closer to a rare, near-binary failure than a
smooth spectrum.

### 3.3 Combined scoring (`evaluation/scoring.py`)

Two variants, because the two situations have access to different signals:

**Real-time** (`POST /evaluate`, no reference reply available — a brand-new
user email has nothing to compare against):
```
AccuracyScore = coverage*0.40 + (judge_avg/10)*0.35 + hallucination*0.15 + length_fit*0.10
```

**Offline batch** (the 100 dataset rows, which do have `ideal_reply`):
```
OfflineFinalScore = coverage*0.35 + (judge_avg/10)*0.30 + hallucination*0.10 + bertscore_f1*0.25
```

**Why these weights, explicitly**: Coverage gets the largest weight in both
because it's the most legible, objective signal directly tied to what
"accurate" should mean for a reply. The qualitative judge average is next
because it's still LLM-based/softer than a structured yes/no coverage
check. Hallucination gets a small weight because it's typically a rare,
near-binary penalty rather than a fine differentiator across most business
replies — but it has to be present at all, since "don't invent facts" is an
explicit system requirement. BERTScore is offline-only at 0.25 because it
needs a reference and functions as a benchmarking/regression signal, not a
real-time UX signal. **These weights are a deliberate design choice, stated
plainly as such — not an empirically-tuned optimum.** That's exactly why
§3.4 exists: to check the formula behaves sensibly rather than just
asserting it does.

### 3.4 Validating the metric — and being honest about what that does and doesn't prove

`evaluation/validate_metrics.py` runs an **automated perturbation / sanity-check
suite. This is explicitly not human evaluation**, and the report says so:

- No human raters are involved anywhere in this pipeline.
- The degraded variants below are synthetic constructions, not real
  low-quality replies collected from the wild.
- The LLM-judge and the generator share the same model family (Gemini),
  which risks self-consistency bias — the judge may systematically favor
  Gemini-style phrasing over, say, a different model's phrasing.

What it *does* show: for a sample of dataset rows, the scorer is asked to
rank the real `ideal_reply`, the actual `generated_reply`, and four
deliberately degraded variants —

- **off-topic**: swap in another item's generated reply
- **truncated**: cut the ideal reply to its first ~25% of words
- **non-answer**: a generic "we'll get back to you soon" template
- **wrong-tone**: a flippant, dismissive rewrite

— and asserts `score(ideal) >= score(generated) > score(degraded)` for each
comparison. The result is reported as a **pass/fail count**
("N/M sanity checks passed", with any failing cases listed), never as a
fabricated "evaluator accuracy %". A secondary, independent cross-check
computes the Spearman correlation between the judge's `coverage_score` and
`BERTScore` across all 100 dataset rows — reported as a directional sanity
signal only, since both could plausibly share the same blind spots (e.g.
both rewarding verbosity).

### 3.5 Reporting

- `results/local_scores.csv` — id, category, BERTScore, ROUGE-L (diagnostic), length ratio (diagnostic).
- `results/judge_scores.csv` — id, professionalism, tone_match, grammar, conciseness, coverage_score, hallucination_score, asks (JSON), hallucinations (JSON), free-text feedback.
- `results/final_scores.csv` — the two merged, plus `OfflineFinalScore` and a `Rating` bucket (Excellent / Very Good / Good / Fair / Needs Improvement — thresholds at 90/80/70/60).
- `results/summary.json` — overall mean/median/stdev, breakdowns by category/tone/difficulty, best-5 and worst-5 examples with one-line reasons, the scoring weights, and the embedded validation report. This is what the dashboard's Evaluation Report page renders.
- `results/validation_report.json` — the §3.4 sanity-check output.

Every generated reply and evaluation you get from the API also carries its
own `feedback`/reasoning string and sub-scores — the point is that "why" is
never thrown away, at either the single-response or system level.

---

## 4. Architecture & repo layout

```
dataset/
  emails.json, emails.csv       the 100-row dataset
  generate_dataset.py           regenerate/extend it (needs GEMINI_API_KEY)

generation/
  config.py                     single GEMINI_API_KEY env var, model name, paths
  retrieval.py                  TF-IDF Retriever (§2)
  prompts.py                    prompt construction, few-shot splicing
  generator.py                  generate_reply(...)
  batch_generate.py             resumable CLI: fills generation/generated/generated_replies.json

evaluation/
  llm_client.py                 shared Gemini-call + JSON-parsing helper
  coverage.py                   ask-extraction + coverage + hallucination check (§3.2)
  scoring.py                    real_time_score / offline_final_score formulas (§3.3)
  realtime.py                   evaluate_reply() used by the API
  evaluate_local.py             BERTScore + diagnostics -> results/local_scores.csv
  llm_judge.py                  qualitative judge + coverage -> results/judge_scores.csv
  merge_scores.py               merges the two -> results/final_scores.csv + summary.json
  validate_metrics.py           perturbation sanity suite (§3.4) -> results/validation_report.json

api/
  app.py                        FastAPI app: /generate, /evaluate, /results-summary,
                                 /api/health, plus serves frontend/ as static files

frontend/
  index.html, app.js             "Try it" compose + result + eval panel
  report.html, report.js         Evaluation Report page (charts, best/worst, methodology)
  charts.js                      the two report charts (score distribution, category breakdown)
  styles.css, shared.js          shared design tokens, theme toggle, toast, fetch helpers

extension/
  manifest.json, popup.html/css/js   Chrome extension, same generate+score flow

results/                         evaluation output (committed — it's the evidence
                                  the evaluation work actually ran)
```

---

## 5. API reference

### `GET /api/health`
```json
{"status": "running", "project": "Gen-AI Email Suggested Response System"}
```

### `POST /generate`
Generates a reply **and** evaluates it in one call (the frontend and
extension both only make one request; the two underlying Gemini calls —
generation, then judge+coverage — are unavoidable for real scoring
regardless of how many HTTP requests wrap them).

```json
// request
{
  "email": "Hi, when can I expect my refund for order 12345?",
  "tone": "Professional",
  "length": "medium",
  "additional_instruction": "",
  "api_key": "",
  "use_retrieval": true
}
// response
{
  "success": true,
  "reply": "Dear ...",
  "model": "gemini-2.5-flash",
  "grounded": true,
  "retrieved_examples": [
    {"id": 65, "category": "Refund Request", "tone": "Professional", "similarity": 0.178, "subject": "..."}
  ],
  "evaluation": {
    "success": true,
    "accuracy_score": 78.4,
    "tier": "Good",
    "sub_scores": {
      "coverage": 0.83, "professionalism": 8, "tone_match": 7,
      "grammar": 9, "conciseness": 8, "hallucination_score": 1.0
    },
    "asks": [{"ask": "confirm the refund timeline", "status": "answered"}],
    "hallucinations": [],
    "feedback": "Confirms the refund is processing but doesn't give a specific date."
  }
}
```
If generation succeeds but evaluation fails, `evaluation` is `null` and the
reply is still returned — a scoring hiccup never blocks the reply itself.

### `POST /evaluate`
Standalone scoring of any (incoming email, reply) pair — reused internally
by `/generate`, and useful for scoring a reply you wrote yourself.
```json
// request
{"incoming_email": "...", "reply": "...", "requested_tone": "Professional", "requested_length": "medium", "api_key": ""}
// response: same `evaluation` shape as above, at the top level
```

### `GET /results-summary`
Serves `results/summary.json` for the dashboard's report page.
```json
{"success": false, "error": "No evaluation report yet. Run the offline batch pipeline ..."}
```
if the batch pipeline hasn't been run yet — a clear message, not a crash.

---

## 6. How to run everything

### 6.1 Setup

```bash
pip install -r requirements.txt
```

Create a `.env` in the repo root:
```
GEMINI_API_KEY=your-key-here
```
Get a free key at https://aistudio.google.com/apikey. This is the **only**
env var the whole repo uses now (the original had three different names for
it — consolidated here).

### 6.2 Backend + web dashboard

```bash
uvicorn api.app:app --reload
```
Open `http://127.0.0.1:8000/` for the compose page, or
`http://127.0.0.1:8000/report.html` for the evaluation report (empty until
you run the batch pipeline below).

### 6.3 Offline batch pipeline (dataset -> generated replies -> scores -> report)

Run in order:
```bash
python -m generation.batch_generate      # fills generation/generated/generated_replies.json (resumable)
python -m evaluation.evaluate_local      # -> results/local_scores.csv
python -m evaluation.llm_judge           # -> results/judge_scores.csv
python -m evaluation.merge_scores        # -> results/final_scores.csv + results/summary.json
python -m evaluation.validate_metrics    # -> results/validation_report.json (re-run after any scoring change)
```
All four generation/judging scripts are resumable — safe to re-run if a
free-tier rate limit interrupts a batch.

### 6.4 Chrome extension

1. `chrome://extensions` → enable Developer Mode → **Load unpacked** → select `extension/`.
2. Open the popup, pick **Local (127.0.0.1:8000)** or **Deployed (Render)** as the backend, paste a Gemini API key, paste an email, generate.

### 6.5 Deploying the backend (Render)

`render.yaml` is already set up for Render's free tier
(`uvicorn api.app:app --host 0.0.0.0 --port $PORT`). Set the `GEMINI_API_KEY`
env var in the Render dashboard — if you're redeploying an older version of
this repo, note the var was previously named `GEMINI_API_KEY1_reply` and
needs renaming.

---

## 7. Results

Run `python -m evaluation.merge_scores` and `python -m
evaluation.validate_metrics`, then read the numbers straight out of
`results/summary.json` and `results/validation_report.json` — they're
committed to this repo so you can inspect the actual output of a real run
rather than a description of one.

---

## 8. Known limitations & honest caveats

- The dataset's tone/category distribution is uneven (§1) — retrieval
  quality is more brittle for the thinner categories (10 rows) than the
  bigger ones (20 rows).
- TF-IDF retrieval is lexical, not semantic — it can miss a same-topic
  email that happens to be phrased very differently, and would need
  upgrading to embeddings on a larger, more diverse corpus.
- The LLM-judge and the generator share a model family (Gemini), which is
  a real self-consistency risk called out explicitly in §3.4 — this system
  has not been validated against human judgment, only against constructed
  sanity checks.
- Real-time evaluation costs one extra Gemini call (judge+coverage) beyond
  the generation call itself, so `/generate` is roughly 2x the latency/quota
  cost of generation alone — an explicit, documented trade-off for getting
  a real score back immediately instead of only in an offline batch report.

---
