# Demo corpus

The demo knowledge base is the latest annual report of three large technology companies, so that
cross-company comparison questions are possible. PDFs are not committed to this repository
(`corpus/` and `*.pdf` are git-ignored). Download them from the companies' investor-relations
sites, then upload them in the UI or with `POST /ingest`.

| Save as | Document | Fiscal year | Size | Source (official investor relations) |
|---|---|---|---|---|
| `apple-10k.pdf` | Apple Inc. Form 10-K, filed 2026-11-03 | FY2026 (ended Sep 2026) | 1.1 MB | [investor.apple.com → SEC filings](https://investor.apple.com/sec-filings/default.aspx), [direct PDF](https://d18rn0p25nwr6d.cloudfront.net/CIK-0000320193/16fd0081-220e-4209-9531-d395a65dd3c7.pdf) |
| `alphabet-10k.pdf` | Alphabet Inc. Form 10-K | FY2025 (calendar year) | 0.9 MB | [abc.xyz/investor](https://abc.xyz/investor/), [direct PDF](https://s206.q4cdn.com/479360582/files/doc_financials/2025/q4/GOOG-10-K-2025.pdf) |
| `amazon-10k.pdf` | Amazon.com, Inc. 2025 Annual Report (shareholder letter + Form 10-K) | FY2025 (calendar year) | 1.6 MB | [ir.aboutamazon.com → annual reports](https://ir.aboutamazon.com/annual-reports-proxies-and-shareholder-letters/default.aspx), [direct PDF](https://s2.q4cdn.com/299287126/files/doc_financials/2026/ar/Amazon-2025-Annual-Report.pdf) |

```bash
mkdir -p corpus && cd corpus
curl -L -o apple-10k.pdf    "https://d18rn0p25nwr6d.cloudfront.net/CIK-0000320193/16fd0081-220e-4209-9531-d395a65dd3c7.pdf"
curl -L -o alphabet-10k.pdf "https://s206.q4cdn.com/479360582/files/doc_financials/2025/q4/GOOG-10-K-2025.pdf"
curl -L -o amazon-10k.pdf   "https://s2.q4cdn.com/299287126/files/doc_financials/2026/ar/Amazon-2025-Annual-Report.pdf"
```

Why these three: all are original PDFs as published by the companies (Microsoft publishes its
10-K only as a Word document), and they exercise different layouts. Apple's statements use ruled
tables, Alphabet's and Amazon's are borderless, and Amazon's report opens with a designed
shareholder letter. Their fiscal years also differ (Apple's ends in September), which tests that
query rewriting keeps the right fiscal year.

Extraction check with this repository's ingestion code (no model calls):

| File | Pages | Chunks | Table chunks | Sections | Empty pages |
|---|---|---|---|---|---|
| apple-10k.pdf | 123 | 583 | 60 | 171 | 0 |
| alphabet-10k.pdf | 99 | 484 | 41 | 228 | 0 |
| amazon-10k.pdf | 92 | 416 | 9 | 179 | 1 (blank back cover) |
