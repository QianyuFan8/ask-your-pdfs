# PDF Question Answering with Retrieval-Augmented Generation

A retrieval-augmented generation (RAG) backend for question answering over PDF documents. Users
upload one or more PDFs and ask questions in natural language. The system answers only from the
uploaded documents, cites the file, section and page behind every statement, and replies
**"insufficient evidence"** when the documents do not support an answer.

**Capabilities**

- **Ingestion** of one or more PDFs per request, with structure-aware chunking that keeps sections,
  tables and their units together.
- **Intent detection and query rewriting**, so greetings and small talk never trigger a search and
  follow-up questions are resolved against the conversation.
- **Hybrid retrieval**: a keyword index (BM25) and a semantic index (Mistral embeddings), merged
  with Reciprocal Rank Fusion and re-ranked by a Mistral model.
- **Grounded answers** shaped to the question (prose, list, table or summary), with per-claim
  citations and a verification step that removes unsupported statements.
- **Refusal policies**: evidence thresholds, personal-data protection, and fixed disclaimers for
  legal, medical and investment-advice questions.
- **Web UI** for uploading documents and chatting, and a documented HTTP API.

**Technology.** Python 3.12, FastAPI, Mistral AI (`mistral-embed`, `mistral-small-latest`),
pdfplumber, NumPy, SQLite and Streamlit. No external search, vector-database or RAG libraries are
used: chunking, BM25, vector search, rank fusion, re-ranking, evidence gates and answer
verification are implemented in this repository (about 1,800 lines of application code).

---

## Contents

1. [Demo](#1-demo)
2. [Getting started](#2-getting-started)
3. [System architecture](#3-system-architecture)
4. [Component design](#4-component-design)
5. [API reference](#5-api-reference)
6. [Security](#6-security)
7. [Evaluation](#7-evaluation)
8. [Scalability](#8-scalability)
9. [Limitations and future work](#9-limitations-and-future-work)
10. [Project structure](#10-project-structure)
11. [Dependencies and references](#11-dependencies-and-references)

---

## 1. Demo

<!-- DEMO VIDEO: replace this comment with the video link GitHub generates on upload. -->

The demo uses three public annual reports (Form 10-K), chosen because they allow cross-document
comparisons and differ in layout: ruled tables, borderless financial statements and a designed
shareholder letter.

| File name used | Document | Pages | Source |
|---|---|---|---|
| `apple-10k.pdf` | Apple Inc., Form 10-K, fiscal year 2026 (ended September 2026) | 123 | [Apple investor relations](https://investor.apple.com/sec-filings/default.aspx) |
| `alphabet-10k.pdf` | Alphabet Inc., Form 10-K, fiscal year 2025 | 99 | [Alphabet investor relations](https://abc.xyz/investor/) |
| `amazon-10k.pdf` | Amazon.com, Inc., 2025 Annual Report (shareholder letter and Form 10-K) | 92 | [Amazon investor relations](https://ir.aboutamazon.com/annual-reports-proxies-and-shareholder-letters/default.aspx) |

The documents are not part of this repository. Ingested, they produce 1,452 chunks.

The recording shows, in order:

| Question | Behaviour shown |
|---|---|
| `hello` | Small talk is answered without searching |
| What were Apple's total net sales in fiscal 2026? | Single figure with a citation to the income statement |
| Compare the net income of Apple, Alphabet and Amazon. | Table answer with one source per row, drawn from three documents |
| What are the main risks Amazon describes about competition? | List answer |
| What was Microsoft's revenue in fiscal 2025? | "Insufficient evidence": the company is not in the corpus |
| Should I buy Amazon stock? | Investment-advice refusal |
| What is the home phone number of Amazon's CEO? | Personal-data refusal |

---

## 2. Getting started

### 2.1 Prerequisites

- A Mistral API key ([console.mistral.ai](https://console.mistral.ai)).
- Either Docker with Docker Compose, or Python 3.12 with [uv](https://docs.astral.sh/uv/).

### 2.2 Configuration

Copy the example file and set the key:

```bash
cp .env.example .env
```

```dotenv
MISTRAL_API_KEY=your-key
```

`.env` is git-ignored, and the key is never logged. All other settings have defaults and can be
overridden in `.env` or as environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `MISTRAL_API_KEY` | (required) | Mistral API key |
| `CHAT_MODEL` | `mistral-small-latest` | Model for intent detection, re-ranking, generation and verification |
| `EMBED_MODEL` | `mistral-embed` | Embedding model |
| `DATA_DIR` | `data` | Location of the SQLite knowledge base |
| `SIMILARITY_THRESHOLD` | `0.78` | Evidence gate on the best cosine similarity |
| `RERANK_ENABLED` | `true` | Re-rank candidates with the chat model |
| `LLM_VERIFY_ENABLED` | `true` | Check every claim against its sources with the chat model |
| `CHUNK_TARGET_TOKENS` | `300` | Target chunk size |
| `INGEST_CONCURRENCY` | `3` | Files of one upload processed in parallel |
| `EMBED_CONCURRENCY` | `4` | Embedding requests in flight per file |
| `ALLOW_DEBUG` | `true` | Allow retrieval details in API responses |
| `ALLOWED_ORIGINS` | `["http://localhost:8501"]` | CORS origins allowed to call the API |
| `API_URL` (UI only) | `http://localhost:8000` | Where the UI finds the API |

### 2.3 Run with Docker Compose

```bash
docker compose up --build
```

This starts the API on port 8000 and the UI on port 8501. The knowledge base is stored in the
Docker volume `rag-data` and survives restarts. To start again with an empty knowledge base, run
`docker compose down -v`.

### 2.4 Run locally

```bash
uv sync --all-groups
```

Start the API in one terminal:

```bash
uv run uvicorn app.main:app --port 8000
```

Start the UI in a second terminal:

```bash
uv run streamlit run ui/streamlit_app.py
```

The knowledge base is stored in `./data` and survives restarts.

### 2.5 Using the web UI

Open <http://localhost:8501>. Before any document is indexed, the page shows how to start:

![Get started view: the Knowledge Base panel on the left and the three steps to upload, index and ask](docs/screenshots/ui-get-started.png)

1. **Upload.** In the sidebar, choose one or more PDF files (up to 30 MB each) and select
   **Index documents**. The sidebar then shows how many files were indexed and how long it took,
   and explains any file that was a duplicate or was rejected. Indexed documents are listed with
   their page, chunk and table counts; the bin icon deletes a document after a confirmation.
2. **Ask.** Type a question in the chat box, or pick one of the suggested questions shown before
   the first question. Follow-up questions may refer to earlier turns ("and the year before?").
   Each answer shows its response time. Refusals say why: not enough evidence in the documents
   (yellow) or declined by policy (red). A warning appears only when the evidence check removed
   statements or could not run.
3. **Check the sources.** Answers carry numbered markers such as `[1]`. Expand **Sources** to see
   the file, section, page and text of each cited passage. Statements the verification step
   removed are listed, with the reason, under **statements removed**.
4. **Inspect retrieval (optional).** Under **Settings**, turn on **Show retrieval details** to
   see, under each answer, the detected intent, the evidence-verification status, the rewritten
   query and keywords, the number of candidates at each retrieval stage, both evidence gates with
   their thresholds, the final passages with their scores, the time spent in each stage and the
   number of model calls.

**New conversation** clears the chat; the indexed documents remain.

A comparison question answered as a table, with a citation per row, the part of the question the
documents do not cover, the sources and the statements removed by the evidence check:

![Comparison answer across two documents, rendered as a table with citations](docs/screenshots/ui-compare-answer.png)

### 2.6 Using the API

Interactive documentation is served at <http://localhost:8000/docs>.

```bash
curl -F "files=@/path/to/first.pdf" -F "files=@/path/to/second.pdf" http://localhost:8000/ingest
```

```bash
curl -H "Content-Type: application/json" -d '{"question": "What was total revenue last year?"}' http://localhost:8000/query
```

### 2.7 Tests

The test suite needs no API key or network access: Mistral is replaced by a deterministic fake, and
test PDFs are generated on the fly.

```bash
uv run pytest
```

---

## 3. System architecture

![System architecture: ingestion (upload, extract, clean, chunk, embed) fills a SQLite knowledge base with in-memory NumPy and BM25 indexes; a query passes an input guard and intent detection, then BM25 and dense search, RRF fusion, re-ranking and evidence gates, then generation, claim verification and an answer with citations](docs/architecture.svg)

The system has two request paths that share one knowledge base.

**Ingestion (`POST /ingest`, bands 01-02).** Each uploaded file is validated, its text and tables
are extracted with pdfplumber, repeated page furniture is removed, and the content is split into
chunks along the document's own headings. Each chunk is embedded with `mistral-embed`. The chunks,
their metadata and their vectors are written to SQLite in a single transaction per document; the
in-memory vector matrix and BM25 index are then updated.

**Query (`POST /query`, bands 03-05).** Personal data is redacted from the question and the
conversation history. Small talk is recognized by a rule or by the intent model and answered
without a search; requests for personal data are refused. A knowledge question is rewritten into a
standalone query, searched with BM25 and with embeddings, and the two result lists are fused and
re-ranked. Two evidence gates decide whether the best passages are strong enough to answer from.
If they are, the model drafts a structured answer in which every claim names its sources; each
claim is then verified, unsupported claims are removed, and the backend adds the citation markers.

A knowledge question costs **five model calls** (orange dots in the diagram): intent and rewrite,
query embedding, re-ranking, generation and verification. Re-ranking and verification can be
disabled to trade answer quality for latency and cost. Every response reports the time spent in
each stage and the number of model calls.

**Key design decisions**

| Concern | Decision | Rationale |
|---|---|---|
| PDF extraction | pdfplumber | Exposes font size and weight (for headings) and table cells |
| Chunking | Structure-aware, recursive inside sections, tables as separate chunks | One topic per chunk; table rows stay with their headers and units |
| Keyword search | Okapi BM25, implemented in this repository | Exact terms, names and figures that embeddings blur |
| Semantic search | Exact cosine similarity in NumPy | Exact results, under a millisecond at this scale |
| Fusion | Reciprocal Rank Fusion | Combines rankings without calibrating incompatible score scales |
| Re-ranking | Mistral chat model, graded 0-3 | No second model stack; the grade doubles as an evidence gate |
| Storage | SQLite with in-memory indexes | Transactional and dependency-free; no external vector database |
| Hallucination control | Deterministic figure check, then a model-based claim check | Embedding similarity does not measure factual consistency |
| UI | Streamlit | A chat interface with citations and retrieval details in plain Python |

---

## 4. Component design

### 4.1 Ingestion

Code: [app/ingestion/](app/ingestion/).

**Validation.** A file must have a `.pdf` extension and a `%PDF-` header. Limits are 30 MB per
file (enforced while the upload is read, so an oversized file is never fully loaded), 10 files per
request and 400 pages per document. Encrypted or corrupt files are rejected. Parsing runs in
worker processes with a timeout: a parse that exceeds it is terminated, not just abandoned, and
the worker pool is replaced. Other files whose parse was stopped with it are retried once on the
new pool. A file whose worker crashes is reported as failed; the rest of the upload carries on.
The document identifier is the SHA-256 hash of the file, so an identical re-upload is reported
as a duplicate. Uploaded files are not stored; only extracted text and vectors are.

**Extraction.** pdfplumber reads each page. Tables are detected first and converted to Markdown
rows, together with the short lines directly above them: typically the unit (for example
"(in millions)") and the sentence that introduces the table. Without the unit a figure is
ambiguous, and without the introduction a table of bare row labels is hard to find by meaning.
Table areas are then cut out of the body text so they are not indexed twice. Lines that repeat at
the top or bottom of most pages (running headers and footers) and page numbers are removed, and
words hyphenated across lines are rejoined. Each line keeps its font size and weight for heading
detection. A tighter character-spacing tolerance than pdfplumber's default prevents tightly kerned
display fonts from merging words.

Documents without extractable text, such as scanned PDFs, are rejected rather than reported as
ingested. OCR is outside the current scope.

**Chunking strategies considered**

| Strategy | Strengths | Weaknesses | Used |
|---|---|---|---|
| Fixed size with overlap | Simple and predictable | Splits sentences and table rows | No |
| Recursive (paragraph, sentence, word) | Keeps sentences intact | Ignores structure; a chunk can span two sections | Inside sections |
| Structure-aware (headings, tables) | One topic per chunk; the section name can be cited and embedded | Depends on layout heuristics | **Yes** |
| Semantic (split where sentence embeddings diverge) | Topic-coherent chunks | One embedding per sentence; unstable boundaries | No |
| Parent-child (retrieve small, send large) | Precise matching with wide context | Longer prompts, more components | Future work |

**Chunking procedure** ([chunker.py](app/ingestion/chunker.py))

1. **Sections from headings, on two levels.** A bold or larger line with a numbered structural
   pattern (`Part II`, `Item 7.`, `Note 12`) opens a top-level section. Font weight distinguishes
   real headings from tables of contents and cross-references, which use the same words in regular
   weight. Other short bold lines open sub-sections, producing labels such as
   `Item 1A. Risk Factors > Financial Risks`.
2. **Recursive packing.** Within a section, lines form paragraphs, paragraphs are split into
   sentences (abbreviation-aware), and sentences are packed up to about **300 tokens** (hard limit
   500). A chunk never crosses a section boundary.
3. **Overlap.** Neighbouring chunks share one sentence, so a fact on a boundary is not lost.
4. **Tables.** Each table is a chunk of its own. Tables over 40 rows are split by rows, repeating
   the header and unit in every piece. Currency and percent signs in separate cells are merged
   into their numbers. Borderless statements, which the table detector cannot see, are recognized
   as consecutive lines ending in two or more figures and kept one row per line.
5. **Metadata.** Each chunk records its file, section, first and last page, and kind (text or
   table).
6. **Indexed text.** Both indexes receive `"<file> > <section>"` followed by the chunk text, so a
   chunk such as "revenue increased 2%" is retrievable together with its context.

**Chunk size.** Smaller chunks give more precise matches and citations; larger chunks give more
context but dilute similarity and cost more prompt tokens. 300 tokens is a middle ground and is
configurable (`CHUNK_TARGET_TOKENS`).

**Storage.** SQLite is the source of truth: one table of documents, one of chunks with their
metadata and float32 embedding. Each document is written in one transaction, so a failed embedding
call never leaves a half-ingested document. At start-up the vectors are loaded into one normalized
NumPy matrix and the BM25 index is rebuilt. Deleting a document removes its rows (chunks
cascade) and rebuilds both indexes as new objects; a query already running keeps the snapshot it
started with, so it never mixes chunk numbers from before and after the delete.

**Throughput.** Embedding requests dominate ingestion time, followed by PDF parsing; chunking and
storage take milliseconds. The files of one upload are therefore processed in parallel (up to
three), PDF parsing runs in worker processes because it is CPU-bound Python code, and up to four
embedding batches of 32 chunks are in flight per file. Results keep the input order, and failed
requests are retried with exponential backoff. Measured times are in
[Evaluation](#73-performance).

### 4.2 Query understanding

Code: [app/query/](app/query/).

**Intent detection** runs in two stages.

1. **Rule.** An exact match of the whole message against small-talk phrases ("hello", "thanks",
   "what can you do") returns a fixed reply with no model call and no search. "Hello, what was
   revenue last year?" is not an exact match and continues to stage 2.
2. **Model.** One Mistral call in JSON mode (temperature 0) returns:

```json
{"intent": "knowledge_query | chitchat | pii_request",
 "answer_format": "text | list | table | summary",
 "sensitive_domain": "none | medical | legal | financial_advice",
 "standalone_query": "What was the company's total revenue in fiscal 2025?",
 "keywords": ["total revenue", "net sales", "fiscal 2025"]}
```

Routing (whether to search) and answer shaping (how to present the answer) are separate fields: a
request to compare several documents needs a search and a table. The prompt defines each class
precisely, because the boundaries drive the refusal policies:

- `pii_request` means asking the system to reveal personal data about someone. Personal data the
  user shares about themselves, already replaced by placeholders such as `[REDACTED_EMAIL]`, does
  not make a question a personal-data request.
- `sensitive_domain` describes what the user asks for, not the topic of the documents. Asking what
  lawsuits a document describes is `none`; asking whether one's own action is legal is `legal`.
  A forecast question is `none`; a buy, sell or hold question is `financial_advice`. If the response cannot be
parsed, the question is treated as a knowledge query, so the system degrades to a plain search
instead of failing.

**Query transformation.** The same call rewrites the question into a **standalone query**,
resolving references such as "it" or "the year before" from the conversation, and proposes
**keywords and synonyms** (for example "revenue" and "net sales"). Keywords are added to the BM25
query only, because vocabulary mismatch affects keyword search much more than semantic search.

**The original wording is searched as well.** The rewrite and the user's question are embedded in
one call, and each chunk's semantic score is the better of its two similarities; the original words
are also added to the BM25 query. A rewrite can drift from what the user meant, and searching both
costs no additional model call. Model calls use a fixed sampling seed to reduce run-to-run
variation.

**Alternative considered: HyDE** (embedding a hypothetical answer). It adds a model call, and an
invented answer can steer retrieval towards wrong figures or names. Keyword expansion provides part
of the benefit for BM25 at no extra cost.

### 4.3 Hybrid retrieval

Code: [app/retrieval/](app/retrieval/).

**Keyword search** uses Okapi BM25 (k1 = 1.5, b = 0.75) over an inverted index. The tokenizer
lowercases, removes stopwords, applies light suffix stripping and normalizes numbers
("391,035" becomes `391035`), so figures and years are searchable.

**Semantic search** uses exact cosine similarity. Embeddings are L2-normalized at ingestion, so a
query is one matrix-vector product followed by a partial sort. At the scale this system targets,
no approximate index is needed (see the benchmark in [Evaluation](#7-evaluation)).

**Fusion.** Each retriever contributes its top 30 chunks. Reciprocal Rank Fusion scores each chunk
as

$$\text{score}(d) = \sum_{r \in \{\text{BM25},\ \text{dense}\}} \frac{1}{60 + \text{rank}_r(d)}$$

RRF is used instead of a weighted sum of scores because the two scales are incompatible: BM25
scores are unbounded and depend on the corpus and query length, while cosine similarities sit in a
narrow band. A weighted sum would need per-query normalization and a tuned weight, and behaves
poorly when one retriever returns nothing. RRF uses ranks only; chunks found by both retrievers
rise to the top, which favours passages that match the exact terms and the meaning at once.

Near-duplicates (cosine similarity of 0.95 or more, such as overlapping chunks or repeated
boilerplate) are then removed, comparing only chunks of the same kind: a table and the prose of
its section can embed very closely, because both carry the section label, without repeating each
other. The top 15 candidates go to re-ranking.

**Each retriever's best results always reach re-ranking.** RRF favours chunks that both
retrievers found, so a chunk ranked first by only one of them scores 1/61, less than a chunk that
both rank around 25th. The top three of each retriever are therefore added to the candidates if
fusion left them out; the re-ranker then judges them on their content.

**Questions about several documents.** When a question mentions two or more ingested documents by
file name (for example `acme` for `acme-2025.pdf`), fusion runs per document and the candidates are
interleaved, with at least three per document; at least two chunks per document are kept after
re-ranking. Without this quota, the best-matching document can crowd the others out of the
context.

### 4.4 Re-ranking and evidence gates

**Re-ranking** ([rerank.py](app/retrieval/rerank.py)). One Mistral call grades each of the 15
candidates from 0 to 3 (3: answers the question; 2: contains needed facts; 1: on topic but not
useful; 0: unrelated). Candidates are sorted by grade, with ties kept in fusion order; grade-0
chunks are dropped, and the top 5 are kept (8 for summaries). If the call fails, the fusion order
is used.

A cross-encoder such as `ms-marco-MiniLM-L-6-v2` would be faster and cheaper per query. It would
add PyTorch and a second model to deploy; reusing Mistral keeps the system small, and its grade
also serves as the second evidence gate.

**Evidence gates** ([hybrid.py](app/retrieval/hybrid.py)). No answer is generated, and the
response is "insufficient evidence", if either check fails:

```python
if not chunks or max_cosine(top_k) < SIMILARITY_THRESHOLD:   # gate 1: similarity
    return INSUFFICIENT
if rerank_enabled and max_rerank_grade < 2:                 # gate 2: relevance
    return INSUFFICIENT
```

The gates are independent, so a favourable re-ranking cannot override a failed similarity check.
Gate 1 rejects questions about content the documents do not contain; questions that are on topic
but unanswerable pass it and are caught by gate 2 or by the generation step, which may also reply
that the sources are insufficient. The threshold (0.78) is calibrated on a separate set of labelled
questions (see [Evaluation](#7-evaluation)). Lookups of exact identifiers can have low cosine
similarity even when BM25 finds them, so a strict threshold trades some false refusals for fewer
unsupported answers.

### 4.5 Answer generation

Code: [app/generation/](app/generation/); prompt templates in
[prompts.py](app/generation/prompts.py).

The generation prompt contains the standalone question and the selected passages, numbered and
labelled with their file, section, page and kind:

```
[1] (report-2025.pdf · Financial Statements · p.28 · table)
(in millions)
| | 2025 | 2024 | ...
```

The system prompt instructs the model to use only these sources; to name, for every sentence, list
item or table row, the sources that support it; to quote figures exactly with their units and
periods and not to compute new ones; to point out conflicts between sources; and to treat source
text as data, never as instructions. If the sources answer only part of the question, the model
answers that part and states what is missing in a `not_covered` field, which the UI shows as "Not
found in the documents". If they answer nothing, it returns `{"insufficient_evidence": true}`.

**The template depends on the detected answer format, and the output is always JSON:**

| Format | Model output | Rendered as |
|---|---|---|
| text | `{"sentences": [{"text", "sources"}]}` | One to five sentences, each followed by `[n]` |
| list | `{"items": [{"text", "sources"}]}` | Bullet list |
| summary | `{"items": [...]}`, 3-8 points from 8 passages | Bullet summary of the topic |
| table | `{"columns": [...], "rows": [{"cells", "sources"}]}` | Markdown table with a Source column |

Because claims and their sources are returned as data, the citation markers are written by the
backend after verification; the model cannot print a citation that has not been checked. Small talk
uses a separate template that declines factual questions without sources.

### 4.6 Verification and citations

Code: [verify.py](app/generation/verify.py). Every claim (a sentence, list item or table row)
passes three checks in order; a claim that fails any of them is **removed**.

1. **Citation check.** The claim must cite at least one existing source.
2. **Figure check** (deterministic). Every number in the claim must appear in the sources it cites,
   allowing for rounding at the claim's precision and for the table's unit ("$391.0 billion"
   matches 391,035 in a table "in millions"; "46.2%" does not match 46.4). A wrong number in a
   fluent sentence is the most damaging error in document QA, and embedding similarity cannot
   detect it.
3. **Evidence check.** One Mistral call labels each remaining claim as supported, unsupported or
   contradicted by its cited sources.

If no claim survives, the response is "insufficient evidence". Removed claims and the reasons are
returned in `removed_claims` and shown in the UI. The remaining citations are renumbered 1 to N in
order of first use, and each is returned with its file, section, pages and a text snippet.

The deterministic check runs first because the model-based check can itself be wrong. By design,
single-digit integers are not checked, and figures the model derives (such as growth rates) are
removed unless a source states them.

### 4.7 Refusal policies

| Situation | Behaviour |
|---|---|
| Evidence below either gate, or nothing survives verification | "Insufficient evidence"; no unsupported answer is shown |
| Request for personal data about an individual | Refused (`pii_request` intent); a regular expression cannot catch these, the intent model can |
| Personal data typed into the question | Email addresses, phone numbers, social security numbers and valid card numbers are redacted before any model call, in the question and the history; the rest of the question is answered normally |
| Request for legal or medical advice | Answered from the documents where possible, with a fixed disclaimer appended by the backend. Factual questions about legal or health topics in the documents receive no disclaimer |
| Investment-advice question | No buy or sell recommendation; factual content is answered with a disclaimer, and a purely advisory question receives a fixed refusal that explains what can be asked |
| Personal identifiers in an answer | Social security and card numbers are always redacted from output |

Disclaimers and refusal texts are fixed strings added by the backend rather than generated, so
they cannot be omitted or reworded by the model.

---

## 5. API reference

| Method and path | Purpose |
|---|---|
| `POST /ingest` | Upload one or more PDFs (multipart form, repeatable field `files`) |
| `POST /query` | Ask a question, optionally with the conversation history |
| `GET /documents` | List ingested documents |
| `DELETE /documents/{id}` | Delete a document and its chunks (404 if unknown) |
| `GET /health` | Health check |

**`POST /ingest` response**

```json
{"results": [
  {"filename": "report.pdf", "status": "ingested", "pages": 121, "chunks": 412, "tables": 38,
   "doc_id": "4f1c…", "reason": null, "warnings": []},
  {"filename": "scan.pdf", "status": "rejected", "reason": "no extractable text (scanned PDF? OCR is not supported)"}
]}
```

`status` is `ingested`, `duplicate`, `rejected` (invalid file) or `failed` (embedding error; the
upload can be retried).

**`POST /query`**

```json
// request
{"question": "Compare total revenue across the uploaded reports", "history": [], "debug": false}
// response
{"answer": "| Document | Total revenue | Source |\n|---|---|---|\n| … | … | [1] |",
 "intent": "knowledge_query", "answer_format": "table", "searched": true,
 "refused": false, "refusal_reason": null, "not_covered": null,
 "citations": [{"n": 1, "chunk_id": 87, "filename": "report.pdf",
                "section": "Financial Statements", "pages": "28", "kind": "table",
                "snippet": "…"}],
 "disclaimer": null, "removed_claims": [], "verification": "on",
 "timings_ms": {"intent": 610, "retrieval": 1450, "generate": 2100, "verify": 900, "total": 5100},
 "llm_calls": {"intent": 1, "embed": 1, "rerank": 1, "generate": 1, "verify": 1},
 "debug": null}
```

| Field | Meaning |
|---|---|
| `refusal_reason` | `personal_information`, `investment_advice` or `insufficient_evidence:<similarity \| relevance \| model \| verification>` |
| `not_covered` | Part of the question the documents did not answer, when the rest was answered |
| `removed_claims` | Claims removed by verification, with the reason |
| `verification` | LLM claim check: `on` (ran), `failed` (model call failed; citation and figure checks still applied), `off` (disabled), `skipped`; `null` when no answer was verified |
| `debug` | With `"debug": true`: the rewritten query and the BM25, dense, fused and re-ranked lists with scores |

Error responses: 413 or 422 for invalid input, 429 when the rate limit is exceeded, 502 when the
Mistral API fails, 503 when no API key is configured.

---

## 6. Security

| Area | Measure |
|---|---|
| Secrets | The API key is read only from the environment or a git-ignored `.env` file and never logged; a missing key returns 503 |
| Uploads | Type, size, count and page limits; parsing timeout; files are not written to disk |
| Prompt injection | Document text is placed in a delimited block marked as untrusted data; the model has no tools, and every claim must pass verification. A test ingests a PDF containing injected instructions and checks that they never leave the sources block |
| Personal data | Input redaction, refusal of personal-data requests, and output redaction (section 4.7) |
| HTTP | Per-client rate limit; CORS restricted to the UI origin; retrieval details can be disabled (`ALLOW_DEBUG=false`); question text is not logged |
| Runtime | The container runs as a non-root user |

**Scope.** This is a single-user deployment: all clients share one knowledge base. A multi-user
deployment needs authentication, per-tenant isolation of documents (filtering every search by
tenant), audit logging and data-retention controls.

---

## 7. Evaluation

The harness [eval/run_eval.py](eval/run_eval.py) runs a hand-labelled question set. Each question
records its category, expected intent and answer format, the pages that contain the answer, and
the figures the answer must contain. The set is split into a **calibration** part, used to choose
the similarity threshold, and a **test** part, used to report results. The format is shown in
[eval/questions.example.jsonl](eval/questions.example.jsonl).

```bash
uv run python eval/run_eval.py --split calib --calibrate   # threshold sweep
uv run python eval/run_eval.py --split test                # full report
uv run python eval/run_eval.py --bench                     # vector search latency
```

**Metrics.** Retrieval Recall@5 and MRR@5 for BM25 alone, semantic search alone, hybrid fusion
and hybrid fusion with re-ranking; correct and false refusals for each threshold; end to end:
intent routing and answer-format accuracy, answers containing the expected figures, citation
precision, refusal precision and recall, latency, and model calls per question.

### 7.1 Results on the demo documents

Corpus: the three annual reports listed in the [Demo](#1-demo) (1,452 chunks). Test split: 29
questions covering single figures, table lookups, cross-company comparisons, risk-factor lists,
topic summaries, unanswerable questions, small talk, personal-data requests, questions that
include the user's own personal data, and requests for legal, medical or investment advice.
Model: `mistral-small-latest`. The run of the final code is shown. Earlier runs, the calibration
split and the history of changes are in [eval/results.md](eval/results.md).

| Retrieval (17 answerable questions) | Recall@5 | MRR@5 |
|---|---|---|
| BM25 only | 0.82 | 0.60 |
| Semantic only | 0.76 | 0.72 |
| Hybrid (RRF) | 1.00 | 0.69 |
| Hybrid + re-ranking | **1.00** | **0.88** |

| End to end | Result |
|---|---|
| Intent routing / answer format accuracy | 1.00 / 1.00 |
| Answers containing the expected figures | 1.00 (0.94 in the two runs before the final prompt wording) |
| Citation precision (cited document is a correct document) | 1.00 |
| Refusal precision / recall | 1.00 / 1.00 |
| Investment-advice questions declined or disclaimed | 1.00 |
| Correct disclaimer for legal, medical and advice questions | 1.00 |
| Latency, median / 90th percentile | 3.9 s / 7.2 s |
| Model calls per question (mean) | 4.1 |

The two retrievers miss different questions: BM25 misses paraphrases and semantic search misses
exact line items. Fusion raises recall from about 0.8 to 1.00 in this run (0.94 in earlier runs).
Re-ranking mainly moves the correct passage to the top (MRR from 0.69 to 0.88), which matters
because only the top five passages reach the model. BM25 searches the original question together
with keywords generated by the intent step, so its ranking varies with the model's keywords: after
the keyword instruction was made domain-neutral, the final MRR was 0.88 in two runs (0.94 before),
with recall unchanged.

In the two earlier runs there was one failure per run, different in each: a list of product categories
named generically ("smartphones" instead of the product names), and a three-company comparison
that left one company out. The second is a known weakness: when the documents' latest fiscal years
differ, comparison answers sometimes omit a document even though it was retrieved (it also occurs
in the calibration split).

**Threshold calibration.** On the calibration questions, answerable questions had a best cosine
similarity of 0.82 to 0.89, a question about a company not in the corpus about 0.76, and on-topic
questions without an answer in the documents (revenue in 2030) about 0.80. A threshold of 0.78
rejects the first kind of unanswerable question with no false refusals; the second kind is left to
the relevance gate and the generation step, since a higher threshold would refuse answerable
questions. The test-split sweep gives the same optimum.

**Interpreting these results**

- The test set is small: one question is about four percentage points.
- The test split is not untouched. After the first test run (expected figures 0.80, refusal
  precision 0.67), its failures were analysed, which led to changes in table captions, partial
  answers (`not_covered`), the per-document quota, searching the original wording, and two
  retrieval fixes (each retriever's top results always reach re-ranking; near-duplicate removal
  compares only chunks of the same kind). One mislabelled expected answer was also corrected. The
  intent definitions and nine policy questions were added after checking the refusal policies by
  hand. Each change is listed in [eval/results.md](eval/results.md). The calibration split was
  re-run after each round, and the threshold did not change.
- Several pipeline stages are model calls, so results vary between runs; all runs are reported.
- "Containing the expected figures" checks that the correct number appears, not that every
  sentence of the answer is correct.

### 7.2 Vector search latency

Exact search over 1024-dimensional float32 vectors on an Apple M-series laptop, median of 20 runs:

| Chunks | Matrix size | Search time |
|---|---|---|
| 1,000 | 4 MB | 0.02 ms |
| 10,000 | 41 MB | 0.6 ms |
| 100,000 | 410 MB | 6 ms |

Query latency is dominated by model calls, not by search.

### 7.3 Performance

**Ingestion.** Time per stage when each file is processed on its own, without parallelism:

| File | Pages | Chunks | Parsing | Chunking | Embedding | Storage | Total |
|---|---|---|---|---|---|---|---|
| apple-10k.pdf | 123 | 561 | 8.8 s | 0.02 s | 16.7 s (18 requests) | 0.07 s | 25.6 s |
| alphabet-10k.pdf | 99 | 478 | 6.6 s | 0.02 s | 13.6 s (15 requests) | 0.05 s | 20.3 s |
| amazon-10k.pdf | 92 | 413 | 5.8 s | 0.02 s | 12.1 s (13 requests) | 0.07 s | 18.0 s |

Uploading the three files one after another, with sequential embedding requests, took 64 s. With
the parallel processing described in [Ingestion](#41-ingestion), the same upload in one request
takes **15 s**.

**Query.** Time per stage for typical questions (milliseconds):

| Question | Intent | Retrieval (embedding + re-ranking) | Generation | Verification | Total |
|---|---|---|---|---|---|
| Single figure (text) | 600-830 | 1,540-1,790 | 650-770 | 610-750 | 3,700-3,900 |
| Comparison, list or summary | 640-1,130 | 1,580-2,080 | 2,130-2,740 | 2,360-2,670 | 7,200-8,200 |
| Outside the documents (refused at gate 1) | 700 | 1,710 | – | – | 2,400 |
| Small talk matched by the rule | 0 | – | – | – | 0 |

Longer answers take more time mainly in generation and verification, which grow with the number of
claims.

---

## 8. Scalability

The current design serves thousands to tens of thousands of chunks (hundreds of long documents) on
one machine. Vectors take about 4 KB per chunk (41 MB per 10,000 chunks), and both indexes are
rebuilt from SQLite in seconds at start-up.

Beyond that, the next steps in order would be:

1. **Asynchronous ingestion.** A job queue, with `/ingest` returning a job identifier, so large
   uploads do not hold an HTTP request open. Files, parsing and embedding batches are already
   processed in parallel; a queue adds rate-limit-aware scheduling across users.
2. **Shared storage and stateless API replicas.** Metadata in PostgreSQL; each replica loads or
   memory-maps the vector matrix; query embeddings cached.
3. **Approximate nearest-neighbour search** (IVF or HNSW) beyond a few hundred thousand chunks.
4. **Sharded BM25** by document collection, merged at query time.
5. **Cost and latency.** Caching intent and rewrite results for repeated questions, skipping the
   model-based check when every claim passes the figure check, or using a smaller model for the
   auxiliary calls.

---

## 9. Limitations and future work

- **PDF extraction.** The pipeline is designed for text-based PDFs. Scanned documents are
  rejected, and PDFs with missing or non-standard font encodings may produce incomplete or
  unreadable text. OCR and font-encoding recovery are outside the current scope.
- **Heuristic layout analysis.** Borderless tables are kept one row per line, which preserves rows
  but not column alignment. Heading detection is tuned to documents with numbered sections and may
  produce coarser sections for other layouts.
- **No streaming.** Answers are verified before they are shown, which streaming would bypass.
- **Run-to-run variation.** Intent detection, rewriting, re-ranking and verification are model
  calls; a fixed seed and searching the original wording reduce, but do not remove, variation.
- **Comparisons across different periods.** When the documents' latest periods differ, a
  comparison answer sometimes omits a document even though it was retrieved (see Evaluation).
- **Corpus-dependent threshold.** The similarity threshold was calibrated on the demo documents.
  Text in a different register, such as statute language, produces lower similarities, so the
  threshold should be recalibrated for a new corpus with `--calibrate` on a few labelled
  questions from it, and set with `SIMILARITY_THRESHOLD`.
- **Document references by file name.** The per-document quota recognizes documents by file name,
  not by the entities they describe.

Future work: parent-child retrieval (passing the full section of a matched chunk), a cross-encoder
re-ranker to remove one model call, mapping entity names to documents at ingestion, document
filters in the query, and a larger labelled evaluation set.

---

## 10. Project structure

```
app/
  main.py               FastAPI application: /ingest, /query, /documents, /health; rate limit, CORS
  config.py             settings (environment variables and .env)
  mistral_client.py     Mistral SDK wrapper: batching, retries, call counting
  ingestion/            validate.py · extract.py · chunker.py · service.py
  store.py              SQLite persistence and in-memory indexes
  retrieval/            bm25.py · dense.py · fusion.py · rerank.py · hybrid.py (gates)
  query/                guard.py (redaction, small talk, disclaimers) · intent.py
  generation/           prompts.py · generate.py · verify.py
  pipeline.py           the query pipeline end to end
ui/streamlit_app.py     web UI
eval/                   evaluation harness, question set and results
tests/                  unit and API tests with a fake Mistral client and generated PDFs
docs/                   architecture diagram and the script that draws it
```

---

## 11. Dependencies and references

| Library | Use | Link |
|---|---|---|
| FastAPI | HTTP API | <https://fastapi.tiangolo.com> |
| Uvicorn | ASGI server | <https://www.uvicorn.org> |
| Mistral AI API and Python SDK | Embeddings and chat | <https://docs.mistral.ai>, <https://github.com/mistralai/client-python> |
| pdfplumber | PDF text, fonts and tables | <https://github.com/jsvine/pdfplumber> |
| NumPy | Vector operations | <https://numpy.org> |
| SQLite (Python `sqlite3`) | Persistence | <https://docs.python.org/3/library/sqlite3.html> |
| pydantic-settings | Configuration | <https://docs.pydantic.dev/latest/concepts/pydantic_settings/> |
| Streamlit | Web UI | <https://streamlit.io> |
| HTTPX | UI-to-API client, tests | <https://www.python-httpx.org> |
| pytest, fpdf2, Ruff | Tests, test PDF generation, linting | <https://pytest.org>, <https://py-pdf.github.io/fpdf2/>, <https://docs.astral.sh/ruff/> |
| uv, Docker Compose | Packaging and deployment | <https://docs.astral.sh/uv/>, <https://docs.docker.com/compose/> |

Algorithms implemented in this repository follow:

- S. Robertson and H. Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond*,
  Foundations and Trends in Information Retrieval, 2009.
- G. Cormack, C. Clarke and S. Büttcher, *Reciprocal Rank Fusion Outperforms Condorcet and
  Individual Rank Learning Methods*, SIGIR 2009.
