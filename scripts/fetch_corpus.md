# Demo corpus

The demo knowledge base is the most recent annual report (Form 10-K) of three companies in the
same industry, so that cross-company comparison questions are possible. PDFs are not committed
to this repository; download them yourself and upload them through the UI or `/ingest`.

| File name used in the eval set | Company | Source |
|---|---|---|
| `apple-10k.pdf` | Apple Inc. | Apple investor relations site, or SEC EDGAR |
| `microsoft-10k.pdf` | Microsoft Corp. | Microsoft investor relations site, or SEC EDGAR |
| `alphabet-10k.pdf` | Alphabet Inc. | Alphabet investor relations site, or SEC EDGAR |

Form 10-K filings are public documents filed with the U.S. SEC. Exact URLs are listed here once
the files have been downloaded and checked (latest fiscal year: Apple and Microsoft FY2026,
Alphabet FY2025). Rename the files as above so the eval gold labels match.
