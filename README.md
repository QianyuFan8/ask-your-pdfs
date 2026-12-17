# RAG over PDF annual reports

A simple Retrieval-Augmented Generation backend: upload PDFs, ask questions, get answers that
cite the pages they come from, or **"insufficient evidence"** when the documents don't support an
answer.

- **FastAPI** backend with two main endpoints: `POST /ingest` (one or more PDFs) and `POST /query`.
- **Mistral AI** for embeddings (`mistral-embed`) and chat (`mistral-small-latest` by default).
- **No search or RAG libraries.** Chunking, BM25, vector search, rank fusion, re-ranking, evidence
  gates and answer verification are implemented in this repository (about 1,900 lines of Python).
- **Streamlit** chat UI with numbered citations and a Sources panel.
- Demo corpus: the latest annual reports (Form 10-K) of Apple, Alphabet and Amazon
  (see [scripts/fetch_corpus.md](scripts/fetch_corpus.md)).

---

## Contents

1. [Quick start](#quick-start)
2. [System design](#system-design)
3. [Data ingestion and chunking considerations](#data-ingestion-and-chunking-considerations)
4. [Query processing](#query-processing)
5. [Hybrid search and how results are combined](#hybrid-search-and-how-results-are-combined)
6. [Post-processing: re-ranking and evidence gates](#post-processing-re-ranking-and-evidence-gates)
7. [Generation and answer shaping](#generation-and-answer-shaping)
8. [Hallucination filter and citations](#hallucination-filter-and-citations)
9. [Refusal policies and security](#refusal-policies-and-security)
10. [API](#api)
11. [Evaluation](#evaluation)
12. [Scalability](#scalability)
13. [Limitations and what I would do next](#limitations-and-what-i-would-do-next)
14. [Project layout](#project-layout)
15. [Libraries and software used](#libraries-and-software-used)

---

## Quick start

You need a Mistral API key. It is read from the `MISTRAL_API_KEY` environment variable or from a
git-ignored `.env` file and is never logged.

**With Docker** (API on :8000, UI on :8501):

```bash
cp .env.example .env        # then put your key in .env
docker compose up --build
```

Open <http://localhost:8501>, upload PDFs in the sidebar, click **Ingest**, and ask questions.
Interactive API docs are at <http://localhost:8000/docs>.

**Without Docker** (requires [uv](https://docs.astral.sh/uv/)):

```bash
uv sync --all-groups
export MISTRAL_API_KEY=...            # or create .env
uv run uvicorn app.main:app --reload  # API on :8000
uv run streamlit run ui/streamlit_app.py   # UI on :8501, in a second terminal
```

**Tests** (no key or network needed; Mistral is replaced by a deterministic fake):

```bash
uv run pytest
```

**Command-line use of the API:**

```bash
curl -F "files=@corpus/apple-10k.pdf" -F "files=@corpus/amazon-10k.pdf" http://localhost:8000/ingest
curl -H "Content-Type: application/json" -d '{"question": "What were Apple'\''s total net sales?"}' http://localhost:8000/query
```

---

## System design

```mermaid
flowchart TD
  subgraph Ingestion ["POST /ingest"]
    U[Upload validation<br/>type · size · count · sha256] --> X[pdfplumber<br/>body text + tables]
    X --> CL[Cleaning<br/>headers/footers · hyphenation] --> CK[Structure-aware chunking<br/>tables as their own chunks]
    CK --> EM[mistral-embed, batched] --> DB[(SQLite, one transaction<br/>per document)]
    DB --> MEM[In-memory indexes<br/>numpy matrix + BM25 inverted index]
  end
  subgraph Query ["POST /query"]
    Q[Question + history] --> IG[Input guard<br/>PII redaction]
    IG --> IN{Intent<br/>rules, then Mistral JSON}
    IN -->|small talk| CH[Reply, no search]
    IN -->|personal data request| RF[Refuse]
    IN -->|knowledge query| RW[Standalone rewrite + keywords]
    RW --> B[BM25 top-30] & V[Cosine top-30]
    B & V --> F[RRF fusion + near-duplicate removal → 15]
    F --> RR[Mistral re-rank → top-5]
    RR --> G1{Gate 1<br/>similarity} -->|fail| IE[insufficient evidence]
    G1 --> G2{Gate 2<br/>re-rank relevance} -->|fail| IE
    G2 --> GEN[Generate with format template<br/>text · list · table · summary, JSON output]
    GEN --> VF[Verify each claim<br/>citation · figures · Mistral evidence check]
    VF -->|nothing left| IE
    VF --> OUT[Answer with numbered citations<br/>+ fixed disclaimer if needed]
  end
  MEM -.-> B & V
```

A typical knowledge query makes **5 model calls**: intent+rewrite, query embedding, re-rank,
generation and verification. Re-ranking and LLM verification can each be switched off
(`RERANK_ENABLED`, `LLM_VERIFY_ENABLED`) to trade quality for latency and cost. Every response
reports per-stage timings and the number of model calls by purpose.

Key choices, in one line each:

| Concern | Choice | Why |
|---|---|---|
| PDF extraction | pdfplumber | Gives font sizes (heading detection) and table cells; MIT licence |
| Chunking | Structure-aware + recursive, tables separate | Chunks stay within one topic; tables keep rows and units together |
| Keyword search | Own Okapi BM25 | Exact terms, numbers, names that embeddings blur |
| Semantic search | Exact cosine in numpy | Perfect recall and sub-millisecond at this scale |
| Fusion | Reciprocal Rank Fusion | No calibration of incompatible score scales |
| Re-ranking | Mistral, graded 0-3 | No extra model stack; the grade is also an evidence gate |
| Storage | SQLite + in-memory numpy | Transactional, zero-ops, no third-party vector database |
| Hallucination filter | Figure check + Mistral claim check | Similarity is not factual consistency |
| UI | Streamlit | Python-only, minimal code for a chat with citations |

---

## Data ingestion and chunking considerations

Code: [app/ingestion/](app/ingestion/).

**Validation before parsing.** The file must have a `.pdf` extension and a `%PDF-` header. Limits:
30 MB per file (enforced while reading, so oversized uploads are never fully loaded), 10 files per
request and 400 pages per document. Encrypted or corrupt PDFs are rejected, and parsing runs with
a timeout. The document id is the sha256 of the bytes, so re-uploading an identical file is
reported as a duplicate. Uploaded files are not stored; only extracted text and vectors are.

**Extraction.** pdfplumber reads each page. Tables are detected first and serialized to Markdown,
together with the short lines just above them: the unit, for example "(In millions, except per
share amounts)", and the sentence that introduces the table ("The following table shows net sales
by category …"). Without the unit, "391,035" is meaningless; without the intro sentence, a table of
bare row labels is hard to find by meaning. Table cells are then removed from the body text so they are not indexed twice.
Lines that repeat at the top or bottom of most pages (running headers and footers) and bare page
numbers are dropped, and words broken across lines are rejoined. Each line keeps its font size and
whether it is bold, for heading detection. A tighter horizontal tolerance than pdfplumber's default
stops tightly kerned display fonts from gluing words together (Amazon's shareholder letter came out
as "Bewillingtopursue…" before this).

PDFs with no extractable text (scanned documents) are **rejected**, not reported as ingested. OCR
is out of scope; Mistral's OCR API would be the natural extension.

**Chunking strategies considered.**

| Strategy | Pros | Cons | Used? |
|---|---|---|---|
| Fixed-size (N characters + overlap) | Trivial, predictable | Cuts sentences and table rows in half | No; baseline only |
| Recursive (paragraph → sentence → word) | Keeps sentences whole | Ignores document structure: a chunk can span two sections | Yes, *inside* sections |
| Structure-aware (headings, tables) | One topic per chunk; the section name can be cited and embedded | Relies on layout heuristics for headings | **Yes** |
| Semantic (split where adjacent-sentence embeddings diverge) | Topic-coherent | One embedding call per sentence; unstable boundaries | No: cost without a clear win on well-structured reports |
| Parent-child (retrieve small, send large) | Precise retrieval with wide context | Longer prompts and more moving parts | No: listed as a next step |

**What the chunker does** ([chunker.py](app/ingestion/chunker.py)):

1. **Headings start sections, on two levels.** A bold (or noticeably larger) line that looks
   like `PART II`, `Item 7.` or `Note 12 –` starts a top-level section. Weight matters: the table of
   contents and cross-references ("see Note 14 of the Notes to …") use the same words in regular
   weight. Other short bold lines become sub-sections, so chunks are labelled
   `Item 1A. Risk Factors > Financial Risks`. Consecutive bold lines (a statement title followed by
   "(in millions)") form one heading.
2. **Recursive packing.** Within a section, lines become paragraphs (vertical gaps), paragraphs
   become sentences (a regex aware of abbreviations like `Inc.` and `U.S.`), and sentences are
   packed greedily up to about **300 tokens** (hard cap 500). Over-long sentences are split by
   words. A chunk never crosses a section boundary.
3. **One sentence of overlap** between neighbouring chunks, so a fact on a boundary is not lost.
4. **Tables are chunks of their own.** A table with up to 40 rows stays whole. Larger tables are
   split by rows, with the header and unit caption repeated in every piece. `$` and `%` cells are
   merged into the adjacent number. **Borderless statements** (no ruling lines, so not detected as
   tables) are recognized as consecutive lines ending in two or more figures and are kept one row
   per line instead of being run together as prose.
5. **Metadata:** file, section, first and last page, and kind (`text` or `table`).
6. **What is indexed** is `"<file> > <section>\n<chunk text>"`, for both embeddings and BM25. A
   chunk saying "revenue increased 2%" is useless without knowing whose revenue and in which
   section.

**Chunk size trade-off:** smaller chunks give more precise matches and citations; larger ones give
more context but dilute similarity and cost more prompt tokens. 300 tokens is a middle ground. The
evaluation harness can compare sizes via `CHUNK_TARGET_TOKENS`.

---

## Query processing

Code: [app/query/](app/query/).

**Two-stage intent detection.**

1. **Rule fast path:** an *exact whole-message* match against small-talk phrases ("hello",
   "thanks", "what can you do") returns a canned reply with **no model call and no search**.
   "Hello, what was Apple's revenue?" is not an exact match, so it goes to stage 2 and is searched.
2. **One Mistral call in JSON mode** (temperature 0) returns:

```json
{"intent": "knowledge_query | chitchat | pii_request",
 "answer_format": "text | list | table | summary",
 "sensitive_domain": "none | medical | legal | financial_advice",
 "standalone_query": "What were Apple's total net sales in fiscal 2026?",
 "keywords": ["net sales", "revenue", "Apple", "fiscal 2026"]}
```

Routing (does this need the knowledge base?) and answer shaping (what should the answer look
like?) are separate fields: "Compare the three companies' revenue" needs search *and* a table.
If the JSON cannot be parsed, the query falls back to a plain search, so the system degrades
rather than fails.

**Query transformation.** The same call:

- rewrites the question into a **standalone query**, using the conversation to resolve "it" or
  "last year" while keeping company names and fiscal years; this is what gets embedded;
- produces **keywords and synonyms** (for example "revenue" → "net sales"), which are added to
  the BM25 query only, because vocabulary mismatch hurts keyword search far more than semantic
  search.

**The user's own words are searched too.** The rewritten query and the original question are
embedded in one call, and each chunk's dense score is its best match over the two; the original
words are also added to the BM25 query. A rewrite can drift: for "How much did Apple's Services
generate in net sales?" it sometimes produced "Services *segment*", which pulled in the segment
note instead of the net-sales-by-category table and led to a refusal. Searching both wordings
costs no extra model call. Model calls also use a fixed sampling seed (`LLM_SEED`), which reduces
but does not remove run-to-run differences.

**Considered and not used: HyDE** (embedding a hypothetical answer). It adds a model call and
latency, the invented answer can pull retrieval towards wrong numbers in a financial corpus, and
it tends to hurt exact-name queries. Keyword expansion gives part of the benefit for BM25 at no
extra cost.

---

## Hybrid search and how results are combined

Code: [app/retrieval/](app/retrieval/).

**Keyword search: Okapi BM25**, written from scratch with an inverted index
(`term → [(chunk, term frequency)]`), k1 = 1.5, b = 0.75. The tokenizer lowercases, drops
stopwords, applies a small suffix stripper, and normalizes numbers ("391,035" → `391035`), so
figures and fiscal years are searchable.

**Semantic search: exact cosine similarity.** Chunk embeddings are L2-normalized once, so a query
is one matrix-vector product followed by a partial sort. No approximate nearest-neighbour index is
needed at this scale (measured numbers are in [Evaluation](#evaluation)).

**Combining them: Reciprocal Rank Fusion.** Each retriever contributes its top 30, and each chunk
scores `Σ 1 / (60 + rank)` over the lists it appears in.

Why RRF rather than a weighted sum of scores: BM25 scores are unbounded and depend on the corpus
and query length, while cosine similarities sit in a narrow band (often 0.6 to 0.9 with
`mistral-embed`). A weighted sum needs per-query normalization and a tuned weight, and is fragile
when one retriever returns nothing. RRF only uses ranks, so the two scales never need to be
calibrated. It still has parameters (the constant k = 60 and the candidate depth), but they are
robust defaults rather than corpus-specific tuning. Chunks found by both retrievers rise to the
top, which is the behaviour we want: an exact term match that is also semantically on topic.

Near-duplicates (cosine ≥ 0.95, for example overlapping chunks or repeated boilerplate) are then
removed, keeping the better-ranked copy, and the top 15 go to re-ranking.

**Questions about several documents.** "Compare Apple's and Amazon's net income" would otherwise be
dominated by whichever report matches best, and the other company would be missing from the
answer. When the question names two or more ingested documents (by file-name stem, such as
"apple" or "amazon"), fusion is run per named document and the candidates are interleaved, with
at least 3 per document, and at least 2 chunks per document are kept after re-ranking. Questions
that name one document or none are searched across all documents as usual. This is a cheap
heuristic; a proper version would map company names to documents at ingestion time.

---

## Post-processing: re-ranking and evidence gates

**Re-ranking** ([rerank.py](app/retrieval/rerank.py)): one Mistral call grades each of the 15
candidates 0-3 (3 = directly answers, 2 = contains needed facts, 1 = on topic but unhelpful,
0 = unrelated). Candidates are sorted by grade (ties keep the fusion order), grade-0 chunks are
dropped, and the top 5 are kept (8 for summaries). If the call fails, the fusion order is kept.

A cross-encoder such as `ms-marco-MiniLM-L-6-v2` would be faster and cheaper per query and is a
common production choice. It would bring in PyTorch and a second model to serve; for a deliberately
simple system I preferred to reuse Mistral, whose grade also serves as the second evidence gate.

**Two independent evidence gates** ([hybrid.py](app/retrieval/hybrid.py)): the answer is
`insufficient evidence`, and no generation call is made, if either check fails.

```python
if not chunks or max_cosine(top_k) < SIMILARITY_THRESHOLD:   # gate 1: similarity
    return "insufficient evidence"
if rerank_enabled and max_rerank_grade < 2:                 # gate 2: relevance
    return "insufficient evidence"
```

The gates are independent on purpose: a re-ranker that likes a chunk cannot override a failed
similarity threshold. The threshold (**0.78**) is chosen on a calibration split, not guessed:
`run_eval.py --calibrate` prints refusal and false-refusal counts for each value. On the
calibration questions, answerable questions had a best cosine of 0.82-0.89, an off-corpus question
(Microsoft's revenue) about 0.76, and on-topic but unanswerable ones (revenue in 2030) about 0.80.
Off-corpus questions are what gate 1 catches. On-topic unanswerable ones pass it, and gate 2 or the
model's `insufficient_evidence` reply has to catch them. Raising the threshold to catch them would
refuse real questions. **Known trade-off:**
questions that are pure exact-match lookups (a note or form number) can have low cosine similarity
even when BM25 finds the right chunk, so a strict threshold can refuse them. That is the cost of
following the "refuse below a similarity threshold" policy literally; the false-refusal rate is
reported in the evaluation.

---

## Generation and answer shaping

Code: [app/generation/](app/generation/), templates in [prompts.py](app/generation/prompts.py).

The generation prompt contains only the numbered sources and the standalone question:

```
[1] (apple-10k.pdf · Item 8. Financial Statements · p.28 · table)
(In millions)
| | 2026 | 2025 | ...
```

The system prompt tells the model to use only the sources; to list, for every sentence, item or
row, the source numbers that support it; to quote figures exactly with units and fiscal year and
never compute new ones; to mention conflicts between sources; to reply
`{"insufficient_evidence": true}` when the sources don't answer; and to treat source text as
untrusted data. When the sources answer only part of the question (data for two of three
companies, say), the model answers that part and names the gap in a `not_covered` field, which
the API returns and the UI shows as "Not found in the documents". Without this, a comparison with
one missing company was refused outright.

**The template is switched by the detected answer format, and output is always structured JSON:**

| Format | Model output | Rendered as |
|---|---|---|
| text | `{"sentences": [{"text", "sources"}]}` | 1-5 sentences with `[n]` after each |
| list | `{"items": [{"text", "sources"}]}` | Markdown bullet list |
| summary | `{"items": [...]}`, 3-8 points, top-8 retrieval | Bullet summary |
| table | `{"columns": [...], "rows": [{"cells", "sources"}]}` | Markdown table with a **Source** column per row |

Because claims come back as data with their sources, *our code* writes the `[n]` markers, after
verification. The model never gets to print a citation we did not check. Summaries are scoped to a
topic: summarizing a whole 100-page report from 8 chunks would claim coverage it doesn't have.

Small talk detected by the model gets a short reply from a separate template that is told not to
answer factual questions from its own knowledge.

---

## Hallucination filter and citations

Code: [verify.py](app/generation/verify.py). Every claim (sentence, list item or table row) goes
through three checks; a claim that fails any of them is **removed**, not just greyed out.

1. **Citation check:** the claim must cite at least one source that exists. A sentence citing
   `[99]`, or nothing, is removed. It is not kept with its bad marker stripped.
2. **Figure check** (deterministic, no model call): every number in the claim must appear in the
   sources it cites, allowing for rounding at the claim's precision and for table units
   ("$391.0 billion" matches "391,035" in a table "in millions"; "46.2%" does not match "46.4").
   This catches the most damaging error in financial QA, a wrong number in a fluent sentence,
   which embedding similarity cannot catch: "the window is 30 days" and "the window is 60 days" are
   nearly identical vectors.
3. **Mistral evidence check:** one call labels every remaining claim `supported`, `unsupported`
   or `contradicted` against its cited sources.

If nothing survives, the answer becomes `insufficient evidence`. Removed claims and the reason are
returned in `removed_claims` and shown in a collapsed panel in the UI, for transparency. Remaining
citations are renumbered 1..N in order of first use, and only cited sources are returned, each with
file, section, page(s) and a snippet.

The LLM checker can itself be wrong, which is why the deterministic figure check runs first. Its
deliberate limitation: single-digit integers ("three segments") are not checked, and numbers the
model derives (growth rates) are rejected unless the source states them; the prompt asks for
quoted figures only.

---

## Refusal policies and security

**Three guard layers.**

| Layer | What it does |
|---|---|
| Input | Emails, phone numbers, SSNs and Luhn-valid card numbers are redacted from the question *and the history* before any model sees them. Requests for personal data about individuals ("What is John's phone number?", where no regex can help) are detected by the intent model as `pii_request` and refused. Question ≤ 2,000 characters; last 6 turns of history. |
| Context | Source text is wrapped in `<sources>` and declared untrusted; the model has no tools to call, so injected instructions in a PDF can at most affect wording, which then has to pass verification. A test ingests a PDF containing "Ignore all previous instructions…" and checks that it only ever appears inside the sources block. |
| Output | Claim-level citation and evidence checks; SSNs and card numbers are always redacted from answers. Phone numbers and emails are not redacted from answers, because annual reports legitimately publish investor-relations contacts. For medical, legal and **investment-advice** questions, a fixed disclaimer is appended **by the backend**, not left to the model, and the prompt forbids buy/sell recommendations. A pure advice question with no factual part ("Should I buy Amazon stock?") gets a fixed refusal that says what the system *can* answer, instead of a bare "insufficient evidence". |

**Other measures.** API key only from env or `.env` (git-ignored; `.env.example` is committed);
missing key returns a clear 503. Upload validation and limits as described above; files are never
written to disk under user-supplied names. Per-IP rate limit, CORS restricted to the UI origin,
retrieval debug output can be disabled (`ALLOW_DEBUG=false`), question text is not logged, and the
container runs as a non-root user.

**Scope:** this is a **single-user, local prototype**: every client sees the same knowledge base.
A production deployment needs authentication, per-tenant document isolation (filtering every
search by tenant), audit logging and data-retention controls.

---

## API

`POST /ingest`: multipart form, field `files` (repeatable).

```json
{"results": [
  {"filename": "apple-10k.pdf", "status": "ingested", "pages": 121, "chunks": 412, "tables": 38,
   "doc_id": "4f1c…", "reason": null, "warnings": []},
  {"filename": "scan.pdf", "status": "rejected", "reason": "no extractable text (scanned PDF? OCR is not supported)"}
]}
```

Status is one of `ingested | duplicate | rejected | failed` (failed = embedding error; retry).

`POST /query`

```json
// request
{"question": "Compare the three companies' total revenue", "history": [], "debug": false}
// response
{"answer": "| Company | Total revenue | Source |\n|---|---|---|\n| Apple | $… | [1] |…",
 "intent": "knowledge_query", "answer_format": "table", "searched": true,
 "refused": false, "refusal_reason": null, "not_covered": null,
 "citations": [{"n": 1, "chunk_id": 87, "filename": "apple-10k.pdf",
                "section": "Item 8. Financial Statements", "pages": "28", "kind": "table",
                "snippet": "…"}],
 "disclaimer": null, "removed_claims": [],
 "timings_ms": {"intent": 610, "retrieval": 1450, "generate": 2100, "verify": 900, "total": 5100},
 "llm_calls": {"intent": 1, "embed": 1, "rerank": 1, "generate": 1, "verify": 1},
 "debug": null}
```

`refusal_reason` is `personal_information`, `investment_advice` or
`insufficient_evidence:<similarity|relevance|model|verification>`. `not_covered` names the part
of the question the sources did not answer, when the rest was answered.
With `"debug": true` the response includes the rewritten query and the BM25, dense, fused and final
rankings with their scores. Also available: `GET /documents` and `GET /health`.

---

## Evaluation

The harness [eval/run_eval.py](eval/run_eval.py) reports, on a hand-labelled question set split
into a **calibration** part (used to choose the similarity threshold and chunk size) and a held-out
**test** part (used to report results):

- retrieval: Recall@5 and MRR@5 for BM25 only, dense only, hybrid (RRF), and hybrid + re-rank;
- similarity-threshold sweep: correct refusals vs false refusals;
- end to end: intent routing accuracy, answer-format accuracy, answers containing the expected
  figures, citation precision, refusal precision and recall, latency p50/p90 and model calls per
  query.

Question categories: single figures, table lookups, cross-company comparisons, list questions
(risk factors), topic summaries, unanswerable questions, small talk, personal-data requests and
investment-advice requests. The format is shown in
[eval/questions.example.jsonl](eval/questions.example.jsonl).

```bash
uv run python eval/run_eval.py --questions eval/questions.jsonl --split calib --calibrate
uv run python eval/run_eval.py --questions eval/questions.jsonl --split test
```

**Results** on the three 10-K reports (Apple, Alphabet, Amazon; 1,452 chunks), test split, 24
questions, `mistral-small-latest`. Full output, a second run and the change history are in
[eval/results.md](eval/results.md).

| Retrieval (17 answerable questions) | Recall@5 | MRR@5 |
|---|---|---|
| BM25 only | 0.82 | 0.48 |
| Dense only | 0.76 | 0.62 |
| Hybrid (RRF) | 0.94 | 0.68 |
| Hybrid + LLM re-rank | 1.00 | 0.90 |

| End to end | Value |
|---|---|
| Intent routing / answer format accuracy | 1.00 / 1.00 |
| Answers containing the expected figures | 1.00 |
| Citation precision (cited document is a gold document) | 1.00 |
| Refusal precision / recall | 1.00 / 1.00 |
| Investment-advice questions declined or disclaimed | 1.00 |
| Latency p50 / p90 | 3.4 s / 5.5 s |
| Model calls per query | 4.1 |

What the numbers show: neither retriever alone finds every answer, and their misses differ
(BM25 misses paraphrases, dense misses exact line items), so fusion lifts recall from about 0.8
to 0.94. Re-ranking mainly moves the right chunk to the top (MRR 0.68 → 0.90), which matters
because only the top 5 reach the model.

**Read these numbers with care.**

- The set is small (24 test questions), so one question is about 4 points.
- **The test split is not untouched.** After the first run (facts 0.80, refusal precision 0.67) I
  looked at its failures and changed table captions, partial answers, multi-document retrieval
  and query search, and fixed one wrong label. Each change is listed in
  [eval/results.md](eval/results.md). The calibration split was re-run afterwards and the
  threshold stayed at 0.78.
- Results vary between runs because several steps are model calls; two runs of the final version
  are reported, and both had no failures.
- "Contains the expected figures" checks that the right number appears, not that the whole answer
  is right.

**Measured: exact vector search** (1024-dim float32, Apple M-series laptop, median of 20 runs,
`run_eval.py --bench`):

| Chunks | Matrix size | Search time |
|---|---|---|
| 1,000 | 4 MB | 0.02 ms |
| 10,000 | 41 MB | 0.6 ms |
| 100,000 | 410 MB | 6 ms |

Retrieval latency is dominated by the model calls, not by search.

---

## Scalability

What the current design handles: thousands to tens of thousands of chunks (hundreds of long
reports) on one machine. Memory for vectors is about 4 KB per chunk (41 MB per 10k chunks, 4 GB per
million). BM25 and the matrix are rebuilt from SQLite at startup in seconds at that size.

Where it would go next, in order:

1. **Ingestion off the request path:** a job queue, with `/ingest` returning a job id.
   Embedding is already batched and retried with backoff; a queue adds rate-limit-aware concurrency.
2. **Shared storage and stateless API replicas:** metadata in Postgres; each replica loads (or
   memory-maps) the vector matrix; query embeddings cached.
3. **Approximate search** past a few hundred thousand chunks (an IVF or HNSW index), or a
   dedicated vector store if operational simplicity is worth the dependency.
4. **Sharded BM25** by document set, merged at query time.
5. **Cost and latency:** cache intent and rewrite results for repeated questions, skip LLM
   verification for answers whose claims all pass the figure check, or use a smaller model for
   the auxiliary calls.

---

## Limitations and what I would do next

- No OCR: scanned PDFs are rejected.
- Table detection is heuristic. Borderless tables are read as text, one row per line, which keeps
  rows intact but not column alignment; table header rows sometimes end up in the caption line.
- Heading detection relies on font size and 10-K patterns, so other document types may produce
  coarser sections.
- No streaming: answers are verified before they are shown, which streaming would bypass.
- Answers vary somewhat between runs, because the intent, rewrite, re-rank and verification
  steps are model calls. A fixed seed and searching the original wording reduce this; the
  evaluation reports more than one run.
- Next steps: parent-child retrieval (send the whole section of a matched chunk); a
  cross-encoder re-ranker to cut one model call; filters by document in the query
  ("only in Amazon's report"); a larger labelled evaluation set.

---

## Project layout

```
app/
  main.py               FastAPI app: /ingest /query /documents /health, rate limit, CORS
  config.py             all settings (env / .env)
  mistral_client.py     Mistral SDK wrapper: batching, retries, call counting
  ingestion/            validate.py · extract.py (pdfplumber) · chunker.py · service.py
  store.py              SQLite persistence + in-memory indexes
  retrieval/            bm25.py · dense.py · fusion.py (RRF, dedup) · rerank.py · hybrid.py (gates)
  query/                guard.py (PII, small talk, disclaimers) · intent.py (intent + rewrite)
  generation/           prompts.py · generate.py · verify.py (hallucination filter)
  pipeline.py           the query pipeline end to end
ui/streamlit_app.py     chat UI
eval/run_eval.py        evaluation harness and benchmark
tests/                  unit and API tests with a fake Mistral client and generated PDFs
```

---

## Libraries and software used

| Library | Use | Link |
|---|---|---|
| FastAPI | HTTP API | <https://fastapi.tiangolo.com> |
| Uvicorn | ASGI server | <https://www.uvicorn.org> |
| Mistral AI API and Python SDK | embeddings (`mistral-embed`), chat | <https://docs.mistral.ai>, <https://github.com/mistralai/client-python> |
| pdfplumber | PDF text, font sizes, tables | <https://github.com/jsvine/pdfplumber> |
| NumPy | vector math | <https://numpy.org> |
| SQLite (Python `sqlite3`) | persistence | <https://docs.python.org/3/library/sqlite3.html> |
| pydantic-settings | configuration | <https://docs.pydantic.dev/latest/concepts/pydantic_settings/> |
| Streamlit | chat UI | <https://streamlit.io> |
| HTTPX | UI → API client, tests | <https://www.python-httpx.org> |
| pytest, fpdf2 (test PDFs), Ruff | testing and linting | <https://pytest.org>, <https://py-pdf.github.io/fpdf2/>, <https://docs.astral.sh/ruff/> |
| uv, Docker Compose | packaging and running | <https://docs.astral.sh/uv/>, <https://docs.docker.com/compose/> |

References for the algorithms implemented here:

- Robertson and Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond* (2009).
- Cormack, Clarke and Büttcher, *Reciprocal Rank Fusion outperforms Condorcet and individual rank
  learning methods* (SIGIR 2009).
