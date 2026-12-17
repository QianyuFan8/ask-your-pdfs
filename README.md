# Ask Your PDFs

Upload one or more PDFs, ask questions about them, and receive grounded answers with citations.

A Python backend built with FastAPI and Mistral AI. Retrieval is implemented in this repository:
a keyword index (BM25), exact vector search in NumPy, rank fusion, re-ranking, evidence gates and
claim verification. **No third-party RAG library, search library or vector database is used.**

- Ingests several PDFs at once, with chunking that follows each document's sections and tables.
- Recognizes small talk without searching, and rewrites follow-up questions into standalone ones.
- Combines keyword and semantic search, and re-ranks the results with a Mistral model.
- Shapes answers as prose, a list, a table or a summary, and cites the file, section and page.
- Removes unsupported statements, and replies **"insufficient evidence"** when the documents do
  not support an answer.
- Applies refusal policies for personal data and for legal, medical and investment advice.

<!-- DEMO VIDEO: replace this comment with the video link GitHub generates on upload. -->

![Comparison answer across two documents, rendered as a table with a citation per row](docs/screenshots/ui-compare-answer.png)

More detail on every component, the evaluation and performance measurements is in
[docs/design-notes.md](docs/design-notes.md).

## 1. Requirements covered

| Requirement | Implementation |
|---|---|
| PDF ingestion (one or more files) | `POST /ingest` |
| Querying | `POST /query`, with conversation history |
| Text extraction | pdfplumber: text, fonts and tables |
| Chunking | Structure-aware: sections from headings, sentence packing, tables as separate chunks |
| Intent detection | Rule for small talk (no search), then one Mistral call in JSON mode |
| Query transformation | Standalone rewrite of follow-ups, plus keywords for BM25 |
| Keyword search | Okapi BM25, written in this repository |
| Semantic search | Mistral embeddings, exact cosine similarity in NumPy |
| Combining results | Reciprocal Rank Fusion (RRF) |
| Re-ranking | Mistral model grades each candidate 0-3 |
| Generation | Mistral chat model with one prompt template per answer format |
| UI | Streamlit chat with sources and retrieval details |
| Storage | SQLite with in-memory indexes; **no vector database** |
| Citations and evidence threshold | Per-claim citations; "insufficient evidence" below a similarity threshold |
| Answer shaping | Prose, list, table or summary, chosen by the intent step |
| Hallucination filter | Figure check and claim-level evidence check; unsupported claims are removed |
| Refusal policies | Personal-data refusal and redaction; fixed legal, medical and investment disclaimers |

## 2. Quick start

**Prerequisites:** a Mistral API key ([console.mistral.ai](https://console.mistral.ai)), and
either Docker Compose or Python 3.11+ with [uv](https://docs.astral.sh/uv/).

```bash
cp .env.example .env        # then set MISTRAL_API_KEY in .env
```

**Docker**

```bash
docker compose up --build
```

UI at <http://localhost:8501>, API at <http://localhost:8000>, interactive API docs at
<http://localhost:8000/docs>. The knowledge base is kept in the Docker volume `rag-data`;
`docker compose down -v` empties it.

**Local**

```bash
uv sync --all-groups
uv run uvicorn app.main:app --port 8000      # terminal 1
uv run streamlit run ui/streamlit_app.py     # terminal 2
```

**Tests** (no API key or network needed)

```bash
uv run pytest
uv run ruff check .
```

**Configuration.** `.env` is git-ignored and the key is never logged. The main settings:

| Variable | Default | Purpose |
|---|---|---|
| `MISTRAL_API_KEY` | (required) | Mistral API key |
| `DATA_DIR` | `data` | Location of the SQLite knowledge base |
| `SIMILARITY_THRESHOLD` | `0.78` | Evidence gate on the best cosine similarity |
| `CHAT_MODEL` / `EMBED_MODEL` | `mistral-small-latest` / `mistral-embed` | Models used |
| `RERANK_ENABLED` / `LLM_VERIFY_ENABLED` | `true` / `true` | Turn off to trade quality for latency |

All settings are in [app/config.py](app/config.py).

## 3. System architecture

![System architecture: ingestion fills a SQLite knowledge base with in-memory NumPy and BM25 indexes; a query passes an input guard and intent detection, then BM25 and dense search, RRF fusion, re-ranking and evidence gates, then generation, claim verification and an answer with citations](docs/architecture.svg)

**Ingestion**

```text
Upload → Validate → Extract text and tables → Remove headers and footers → Chunk → Embed
       → Store in SQLite → Update in-memory indexes
```

**Query**

```text
Question → Redact personal data → Intent detection and rewrite → BM25 + semantic search
         → RRF fusion → Re-ranking → Evidence gates → Generation → Claim verification
         → Answer with citations
```

A knowledge question costs five model calls: intent and rewrite, query embedding, re-ranking,
generation and verification. Small talk matched by the rule costs none. Every response reports the
time spent per stage and the number of model calls.

**Key design decisions**

| Concern | Decision | Why |
|---|---|---|
| Chunking | Sections from headings; tables as their own chunks | One topic per chunk; table rows stay with their headers and units |
| Search | BM25 plus exact cosine similarity | Exact terms and figures, plus paraphrases |
| Fusion | RRF | Combines rankings without calibrating incompatible score scales |
| Re-ranking | Mistral model | No second model stack; the grade doubles as an evidence gate |
| Hallucination control | Figure check, then model claim check | Similarity does not measure factual consistency |

## 4. Data ingestion and chunking

Code: [app/ingestion/](app/ingestion/).

**Validation**

- Only `.pdf` files with a `%PDF-` header are accepted; encrypted or corrupt files are rejected.
- Limits: 30 MB per file, 10 files per request, 400 pages per document.
- Parsing runs in worker processes with a timeout; a parse that exceeds it is terminated. A file
  that fails is reported on its own, and the rest of the upload carries on.
- The document ID is the SHA-256 hash of the file, so an identical re-upload is a duplicate.
- Uploaded files are not stored; only the extracted text and vectors are.
- Scanned PDFs without a text layer are rejected; OCR is out of scope.

**Extraction**

- pdfplumber reads each page. Tables are detected first, converted to Markdown, and kept with the
  lines just above them, which usually hold the unit ("in millions") and the table's title.
- Table areas are removed from the body text so they are not indexed twice.
- Running headers, footers and page numbers that repeat across pages are removed; words
  hyphenated across lines are rejoined.
- Each chunk keeps its file, section, pages and kind (text or table).

**Chunking considerations**

| Strategy | Decision |
|---|---|
| Fixed-size chunks | Not used: they split sentences and table rows |
| Section-aware chunks | Used: bold or numbered headings (`Item 7`, `Note 12`) open sections and sub-sections |
| Sentence-aware packing | Used inside sections; a chunk never crosses a section boundary |
| Tables as separate chunks | Used; tables over 40 rows are split with the header repeated |
| Overlap | One sentence between neighbouring chunks |
| Size | About 300 tokens, at most 500 (`CHUNK_TARGET_TOKENS`) |
| Semantic chunking, parent-child | Not used: extra embedding calls or longer prompts |

Small chunks match precisely but lack context; large chunks dilute similarity and cost more prompt
tokens. Structure-aware splitting with sentence packing inside sections keeps one topic per chunk
at a moderate size. Both indexes receive `"<file> > <section>"` followed by the chunk text, so a
chunk such as "revenue increased 2%" is found together with its context.

## 5. Query processing and retrieval

Code: [app/query/](app/query/), [app/retrieval/](app/retrieval/).

**Intent detection.** An exact match of the whole message against small-talk phrases ("hello",
"thanks") returns a fixed reply with no model call and no search. Otherwise one Mistral call in
JSON mode returns the intent (`knowledge_query`, `chitchat` or `pii_request`), the answer format,
the sensitive domain, a standalone query and keywords. If the response cannot be parsed, the
question is treated as a knowledge query.

**Query transformation.** Follow-up questions are rewritten into a standalone query using the
conversation ("and the year before?"). The model also proposes 3-8 keywords, including close
synonyms and expanded abbreviations, which are added to the BM25 query. The user's original
wording is searched together with the rewrite, so a rewrite that drifts cannot hide what the user
asked for.

**Keyword search.** Okapi BM25 (k1 = 1.5, b = 0.75) over an inverted index, with stopword removal,
light stemming and number normalization ("391,035" matches `391035`).

**Semantic search.** Mistral embeddings, L2-normalized, compared by exact cosine similarity in
NumPy: one matrix product per query. No approximate index (such as HNSW) is used; exact search
over 100,000 chunks takes about 6 ms, and an approximate index becomes worthwhile beyond a few
hundred thousand chunks.

**Hybrid search**

```text
BM25 top 30 + semantic top 30 → RRF → near-duplicate removal → top 15 → Mistral re-ranking → top 5
```

RRF scores each chunk as `sum(1 / (60 + rank))` over the two rankings. BM25 scores and cosine
similarities have different ranges, so RRF fuses ranks, not raw scores. The top three results of
each retriever always reach re-ranking, so a chunk found by only one retriever is not lost. When a
question names several documents, candidates are drawn from each document.

**Re-ranking.** One Mistral call grades each candidate from 0 (unrelated) to 3 (answers the
question). The top five are kept (eight for summaries). If the call fails, the fusion order is
used.

## 6. Generation, citations and safety

Code: [app/generation/](app/generation/), templates in [prompts.py](app/generation/prompts.py).

**Generation.** The model receives the standalone question and the selected passages, numbered and
labelled with file, section and page. The prompt template depends on the answer format, and the
output is always JSON in which every sentence, list item or table row lists its source IDs. The
backend writes the citation markers `[n]` after verification, so the model cannot print an
unchecked citation. If the sources answer only part of the question, the missing part is returned
in `not_covered`.

**Evidence gates.** No answer is generated if either check fails:

1. **Similarity:** the best cosine similarity among the top passages is below
   `SIMILARITY_THRESHOLD` (0.78). The gate checks the best passage, not every passage.
2. **Relevance:** no passage receives a re-ranking grade of 2 or more.

The response is then `"insufficient evidence"` with `refused: true`. The threshold was chosen on a
separate calibration set of labelled questions.

**Verification.** Each claim passes three checks; a claim that fails any of them is removed.

1. **Citation check:** it cites at least one existing source.
2. **Figure check** (deterministic): every number appears in its cited sources, allowing for
   rounding and units ("$391.0 billion" matches 391,035 in a table "in millions").
3. **Evidence check:** one Mistral call labels each claim as supported, unsupported or
   contradicted.

Removed claims are returned with the reason. If no claim is left, the answer is "insufficient
evidence".

**Safety**

| Area | Measure |
|---|---|
| Personal data | Emails, phone numbers, SSNs and card numbers are redacted from the question and history before any model call; requests for someone's personal data are refused; SSNs and card numbers are redacted from output |
| Legal, medical, investment | Fixed disclaimers added by the backend; no buy or sell recommendations |
| Prompt injection | Document text is placed in a delimited block marked as untrusted data; the model has no tools, and every claim is verified |
| Uploads | Type, size, count, page and parsing-time limits; files are not written to disk |
| Secrets | API key only from the environment or a git-ignored `.env`; never logged |
| HTTP | Per-client rate limit; CORS limited to the UI; retrieval details can be disabled (`ALLOW_DEBUG=false`) |

This is a single-user deployment: all clients share one knowledge base.

## 7. API reference

**`POST /ingest`**: one or more PDFs as multipart form data (repeatable field `files`).

```bash
curl -X POST http://localhost:8000/ingest \
  -F "files=@report-a.pdf" \
  -F "files=@report-b.pdf"
```

```json
{"results": [
  {"filename": "report-a.pdf", "status": "ingested", "doc_id": "4f1c…", "pages": 121,
   "chunks": 412, "tables": 38, "reason": null, "warnings": []},
  {"filename": "scan.pdf", "status": "rejected",
   "reason": "no extractable text (scanned PDF? OCR is not supported)"}
]}
```

Each file gets its own `status`: `ingested`, `duplicate`, `rejected` (invalid file) or `failed`
(processing error; the upload can be retried).

**`POST /query`**

```json
{"question": "What were total net sales?", "history": [], "debug": false}
```

`history` holds earlier turns as `{"role": "user" | "assistant", "content": "…"}`.

```json
{"answer": "Total net sales were $391,035 million in 2024. [1]",
 "intent": "knowledge_query", "answer_format": "text", "searched": true,
 "refused": false, "refusal_reason": null, "not_covered": null,
 "citations": [{"n": 1, "chunk_id": 87, "filename": "report-a.pdf",
                "section": "Financial Statements", "pages": "28", "kind": "table",
                "snippet": "…"}],
 "disclaimer": null, "removed_claims": [], "verification": "on",
 "timings_ms": {"intent": 610, "retrieval": 1450, "generate": 2100, "verify": 900, "total": 5100},
 "llm_calls": {"intent": 1, "embed": 1, "rerank": 1, "generate": 1, "verify": 1},
 "debug": null}
```

| Field | Meaning |
|---|---|
| `refusal_reason` | `personal_information`, `investment_advice`, or `insufficient_evidence:<empty \| similarity \| relevance \| model \| verification>` |
| `removed_claims` | Claims removed by verification, with the reason |
| `verification` | Model claim check: `on`, `failed` (citation and figure checks still applied), `off` or `skipped` |
| `debug` | With `"debug": true`: rewritten query, candidate lists with scores, gates and stage timings |

**Other endpoints:** `GET /health`, `GET /documents`, `DELETE /documents/{doc_id}`, and the
interactive documentation at `/docs`. Errors: 413 or 422 for invalid input, 429 when rate-limited,
502 when the Mistral API fails, 503 when no API key is configured.

## 8. UI

A Streamlit app ([ui/streamlit_app.py](ui/streamlit_app.py)) at <http://localhost:8501>:

- Upload and index several PDFs from the sidebar; indexed documents are listed and can be deleted.
- Chat with follow-up questions; suggested questions appear before the first one.
- Answers render as prose, lists, tables or summaries, with numbered citations and a **Sources**
  panel showing file, section, page and text.
- Refusals say why: not enough evidence, or declined by policy.
- **Show retrieval details** (in Settings) displays the intent, rewritten query, candidate counts
  per stage, gate scores against their thresholds, final passages and stage latencies.

The start page before any document is indexed (the comparison answer is shown at the top of this
README):

![Get started view: the Knowledge Base panel on the left and the three steps to upload, index and ask](docs/screenshots/ui-get-started.png)

## 9. Project structure

```text
app/
  main.py              FastAPI app: endpoints, rate limit, CORS
  pipeline.py          the query pipeline end to end
  config.py            settings from environment variables and .env
  mistral_client.py    Mistral SDK wrapper: batching, retries, call counting
  store.py             SQLite persistence and in-memory indexes
  ingestion/           validation, PDF extraction, chunking, ingestion service
  query/               personal-data guard, small talk, intent detection and rewrite
  retrieval/           BM25, dense search, RRF fusion, re-ranking, evidence gates
  generation/          prompt templates, generation, verification
ui/streamlit_app.py    web UI
tests/                 unit and API tests with a fake Mistral client and generated PDFs
eval/                  evaluation harness, labelled questions and results
docs/                  architecture diagram, screenshots, design notes
```

## 10. Testing and evaluation

**Tests.** `uv run pytest` runs without an API key or network: Mistral is replaced by a
deterministic fake and test PDFs are generated on the fly. The tests cover ingestion and
validation, chunking, BM25 and fusion, the API endpoints, personal-data handling, refusal
policies, verification, and prompt injection.

**Evaluation.** [eval/run_eval.py](eval/run_eval.py) runs a hand-labelled question set over three
public annual reports (Apple, Alphabet and Amazon Form 10-K; 314 pages, 1,452 chunks;
[sources](docs/design-notes.md#7-evaluation-notes)). The set is
split into calibration questions, used to choose the similarity threshold, and 29 test questions:
figures, table lookups, cross-document comparisons, lists, summaries, unanswerable questions, small
talk, personal-data requests and advice questions.

The evaluation calls the Mistral API and assumes the three demo PDFs have been downloaded and
ingested into `DATA_DIR`; the PDFs are not included in this repository.

```bash
uv run python eval/run_eval.py --split test
```

| Retrieval (17 answerable questions) | Recall@5 | MRR@5 |
|---|---|---|
| BM25 only | 0.82 | 0.60 |
| Semantic only | 0.76 | 0.72 |
| Hybrid (RRF) | 1.00 | 0.69 |
| Hybrid + re-ranking | **1.00** | **0.88** |

| End to end | Result |
|---|---|
| Intent routing / answer format accuracy | 1.00 / 1.00 |
| Answers containing the expected figures | 1.00 |
| Citation precision | 1.00 |
| Refusal precision / recall | 1.00 / 1.00 |
| Correct disclaimers (legal, medical, advice) | 1.00 |
| Latency, median / 90th percentile | 3.9 s / 7.2 s |

Each retriever misses questions the other finds, and fusion recovers both; re-ranking puts the
right passage first. The set is small and results vary between runs; all runs, the threshold
sweep and the changes between runs are in
[eval/results.md](eval/results.md) and [docs/design-notes.md](docs/design-notes.md#7-evaluation-notes).

## 11. Scalability

The current design serves tens of thousands of chunks on one machine: vectors take about 4 KB per
chunk, exact search over 100,000 chunks takes about 6 ms, and query latency is dominated by model
calls. Files of one upload, PDF parsing and embedding batches already run in parallel. Next steps
would be a job queue for ingestion, shared storage (PostgreSQL) behind stateless API replicas, and
an approximate nearest-neighbour index beyond a few hundred thousand chunks. See
[docs/design-notes.md](docs/design-notes.md#9-scalability-roadmap).

## 12. Libraries and limitations

| Library | Purpose | Link |
|---|---|---|
| FastAPI, Uvicorn | API server | <https://fastapi.tiangolo.com>, <https://www.uvicorn.org> |
| Mistral AI SDK | Embeddings and chat | <https://docs.mistral.ai>, <https://github.com/mistralai/client-python> |
| pdfplumber | PDF text, fonts and tables | <https://github.com/jsvine/pdfplumber> |
| NumPy | Vector similarity | <https://numpy.org> |
| SQLite (`sqlite3`) | Persistence | <https://docs.python.org/3/library/sqlite3.html> |
| pydantic-settings | Configuration | <https://docs.pydantic.dev/latest/concepts/pydantic_settings/> |
| Streamlit, HTTPX | UI and its API client | <https://streamlit.io>, <https://www.python-httpx.org> |
| pytest, fpdf2, Ruff | Tests, test PDFs, linting | <https://pytest.org>, <https://py-pdf.github.io/fpdf2/>, <https://docs.astral.sh/ruff/> |
| uv, Docker Compose | Packaging and runtime | <https://docs.astral.sh/uv/>, <https://docs.docker.com/compose/> |

**Limitations**

- Text-based PDFs only: scanned documents need OCR, which is out of scope, and PDFs with
  non-standard font encodings may extract as unreadable text.
- Single-user: all clients share one knowledge base, with no authentication.
- The similarity threshold depends on the corpus and should be recalibrated for a new one
  (`eval/run_eval.py --split calib --calibrate`).
- Up to five model calls per question add latency (about 4-7 s) and cost; answers are verified
  before they are shown, so they are not streamed.
- Model output varies between runs; the evidence gates and verification limit, but do not remove,
  its effect.
- Comparisons across documents whose latest periods differ sometimes leave one document out.
