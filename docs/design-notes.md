# Design notes

Details behind the summary in the [README](../README.md): extraction and chunking rules, query
understanding, retrieval, generation and verification, evaluation notes, performance measurements
and the scalability roadmap.

## Contents

1. [Ingestion](#1-ingestion)
2. [Query understanding](#2-query-understanding)
3. [Hybrid retrieval](#3-hybrid-retrieval)
4. [Re-ranking and evidence gates](#4-re-ranking-and-evidence-gates)
5. [Answer generation](#5-answer-generation)
6. [Verification and citations](#6-verification-and-citations)
7. [Evaluation notes](#7-evaluation-notes)
8. [Performance](#8-performance)
9. [Scalability roadmap](#9-scalability-roadmap)
10. [Future work and references](#10-future-work-and-references)

## 1. Ingestion

Code: [app/ingestion/](../app/ingestion/).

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

**Chunking procedure** ([chunker.py](../app/ingestion/chunker.py))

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
[Performance](#8-performance).

## 2. Query understanding

Code: [app/query/](../app/query/).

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

## 3. Hybrid retrieval

Code: [app/retrieval/](../app/retrieval/).

**Keyword search** uses Okapi BM25 (k1 = 1.5, b = 0.75) over an inverted index. The tokenizer
lowercases, removes stopwords, applies light suffix stripping and normalizes numbers
("391,035" becomes `391035`), so figures and years are searchable.

**Semantic search** uses exact cosine similarity. Embeddings are L2-normalized at ingestion, so a
query is one matrix-vector product followed by a partial sort. At the scale this system targets,
no approximate index is needed (see [Performance](#8-performance)).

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

## 4. Re-ranking and evidence gates

**Re-ranking** ([rerank.py](../app/retrieval/rerank.py)). One Mistral call grades each of the 15
candidates from 0 to 3 (3: answers the question; 2: contains needed facts; 1: on topic but not
useful; 0: unrelated). Candidates are sorted by grade, with ties kept in fusion order; grade-0
chunks are dropped, and the top 5 are kept (8 for summaries). If the call fails, the fusion order
is used.

A cross-encoder such as `ms-marco-MiniLM-L-6-v2` would be faster and cheaper per query. It would
add PyTorch and a second model to deploy; reusing Mistral keeps the system small, and its grade
also serves as the second evidence gate.

**Evidence gates** ([hybrid.py](../app/retrieval/hybrid.py)). No answer is generated, and the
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
questions (see [Evaluation notes](#7-evaluation-notes)). Lookups of exact identifiers can have low cosine
similarity even when BM25 finds them, so a strict threshold trades some false refusals for fewer
unsupported answers.

## 5. Answer generation

Code: [app/generation/](../app/generation/); prompt templates in
[prompts.py](../app/generation/prompts.py).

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

## 6. Verification and citations

Code: [verify.py](../app/generation/verify.py). Every claim (a sentence, list item or table row)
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

## 7. Evaluation notes

The harness [eval/run_eval.py](../eval/run_eval.py) runs a hand-labelled question set. Each question
records its category, expected intent and answer format, the pages that contain the answer, and
the figures the answer must contain. The set is split into a **calibration** part, used to choose
the similarity threshold, and a **test** part, used to report results. The format is shown in
[eval/questions.example.jsonl](../eval/questions.example.jsonl).

**Corpus.** Three public annual reports (Form 10-K), chosen because they allow cross-document
comparisons and differ in layout: ruled tables, borderless financial statements and a designed
shareholder letter.

| File name used | Document | Pages | Source |
|---|---|---|---|
| `apple-10k.pdf` | Apple Inc., Form 10-K, fiscal year 2026 (ended September 2026) | 123 | [Apple investor relations](https://investor.apple.com/sec-filings/default.aspx) |
| `alphabet-10k.pdf` | Alphabet Inc., Form 10-K, fiscal year 2025 | 99 | [Alphabet investor relations](https://abc.xyz/investor/) |
| `amazon-10k.pdf` | Amazon.com, Inc., 2025 Annual Report (shareholder letter and Form 10-K) | 92 | [Amazon investor relations](https://ir.aboutamazon.com/annual-reports-proxies-and-shareholder-letters/default.aspx) |

The documents are not part of this repository. Ingested, they produce 1,452 chunks.

```bash
uv run python eval/run_eval.py --split calib --calibrate   # threshold sweep
uv run python eval/run_eval.py --split test                # full report
uv run python eval/run_eval.py --bench                     # vector search latency
```

**Metrics.** Retrieval Recall@5 and MRR@5 for BM25 alone, semantic search alone, hybrid fusion
and hybrid fusion with re-ranking; correct and false refusals for each threshold; end to end:
intent routing and answer-format accuracy, answers containing the expected figures, citation
precision, refusal precision and recall, latency, and model calls per question.

**Reading the results** (final run, shown in the README; all runs are in
[eval/results.md](../eval/results.md)). The two retrievers miss different questions: BM25 misses
paraphrases and semantic search misses exact line items. Fusion raises recall from about 0.8 to
1.00 in the final run (0.94 in earlier runs).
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
  hand. Each change is listed in [eval/results.md](../eval/results.md). The calibration split was
  re-run after each round, and the threshold did not change.
- Several pipeline stages are model calls, so results vary between runs; all runs are reported.
- "Containing the expected figures" checks that the correct number appears, not that every
  sentence of the answer is correct.

## 8. Performance

### 8.1 Vector search latency

Exact search over 1024-dimensional float32 vectors on an Apple M-series laptop, median of 20 runs:

| Chunks | Matrix size | Search time |
|---|---|---|
| 1,000 | 4 MB | 0.02 ms |
| 10,000 | 41 MB | 0.6 ms |
| 100,000 | 410 MB | 6 ms |

Query latency is dominated by model calls, not by search.

### 8.2 Ingestion

Time per stage when each file is processed on its own, without parallelism:

| File | Pages | Chunks | Parsing | Chunking | Embedding | Storage | Total |
|---|---|---|---|---|---|---|---|
| apple-10k.pdf | 123 | 561 | 8.8 s | 0.02 s | 16.7 s (18 requests) | 0.07 s | 25.6 s |
| alphabet-10k.pdf | 99 | 478 | 6.6 s | 0.02 s | 13.6 s (15 requests) | 0.05 s | 20.3 s |
| amazon-10k.pdf | 92 | 413 | 5.8 s | 0.02 s | 12.1 s (13 requests) | 0.07 s | 18.0 s |

Uploading the three files one after another, with sequential embedding requests, took 64 s. With
the parallel processing described in [Ingestion](#1-ingestion), the same upload in one request
takes **15 s**.

### 8.3 Query

Time per stage for typical questions (milliseconds):

| Question | Intent | Retrieval (embedding + re-ranking) | Generation | Verification | Total |
|---|---|---|---|---|---|
| Single figure (text) | 600-830 | 1,540-1,790 | 650-770 | 610-750 | 3,700-3,900 |
| Comparison, list or summary | 640-1,130 | 1,580-2,080 | 2,130-2,740 | 2,360-2,670 | 7,200-8,200 |
| Outside the documents (refused at gate 1) | 700 | 1,710 | – | – | 2,400 |
| Small talk matched by the rule | 0 | – | – | – | 0 |

Longer answers take more time mainly in generation and verification, which grow with the number of
claims.

## 9. Scalability roadmap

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

## 10. Future work and references

Future work: parent-child retrieval (passing the full section of a matched chunk), a cross-encoder
re-ranker to remove one model call, mapping entity names to documents at ingestion, document
filters in the query, and a larger labelled evaluation set.

Algorithms implemented in this repository follow:

- S. Robertson and H. Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond*,
  Foundations and Trends in Information Retrieval, 2009.
- G. Cormack, C. Clarke and S. Büttcher, *Reciprocal Rank Fusion Outperforms Condorcet and
  Individual Rank Learning Methods*, SIGIR 2009.
