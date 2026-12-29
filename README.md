# PLE Harness

Competition submission for the Physical-Engineering's Last Exam (PLE) harness track.

---

## Architecture

### Turn-0 Vault

On the first turn the harness pre-fetches and indexes every attachment
(PDF, DOCX, XLSX, images) into an in-memory vault so that all subsequent
reasoning operates on already-parsed, already-chunked content.
No network round-trips happen during the answer phase.

### 3-Layer QA

1. **Retrieval layer** — BM25 sparse search over chunked document text
   (`rank-bm25`) narrows the search space quickly.
2. **Re-rank layer** — The model scores the top-k passages for relevance
   before composing the answer.
3. **Verification layer** — A lightweight self-consistency check compares
   the first-pass answer against a re-derivation from raw source citations;
   mismatches trigger a second model call.

---

## Model

**gemini-4-neon** (`google-cloud/gemini-4-neon`)

Selected for its long context window (useful for large engineering
specifications) and strong numerical / STEM reasoning.

---

## Key Insight

> Deliverable discipline beats raw reasoning.

Drawn from the execgraph paper: agents that commit to an explicit output
contract (units, precision, format) before solving outperform agents that
reason freely and format last.
This harness enforces an answer schema at Turn-0 and validates every
response against it before returning.

---

## Dev Score

TBD — will be updated after the first dev-set evaluation run.

---

## Dev Instructions

### Setup

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"
```

### Run locally

```bash
PORT=8080 python src/serve.py
```

### Evaluate on dev set

```bash
python scripts/eval.py --split dev --out artifacts/dev_results.json
```

Results land in `artifacts/` which is tracked by git so scores are
reproducible across machines.

### Submission

Edit `submission.yaml` if you change the model or entry point, then push.
The harness CI will pick up `submission.yaml` automatically.
