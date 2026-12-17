"""Streamlit chat UI for the RAG API. Run: streamlit run ui/streamlit_app.py

The UI only renders what the API returns: answers, citations, refusal reasons, timings and (when
"Show retrieval details" is on) the retrieval debug data. It has no retrieval logic of its own,
and it shows no number the API did not report.
"""

import os
import time
from html import escape

import httpx
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Ask Your PDFs", page_icon="📄", layout="wide")
st.markdown(
    """
    <style>
    section[data-testid="stSidebar"] { width: 300px !important; min-width: 300px !important; }
    .block-container { max-width: 960px; padding-top: 3.5rem; }
    [data-testid="stBottomBlockContainer"] { max-width: 960px; }
    [data-testid="stFileUploaderDropzoneInstructions"] span { display: none; }
    [data-testid="stFileUploaderDropzoneInstructions"] > div::after {
        content: "Up to MAX_MBMB per file"; color: #6b7280; font-size: 0.85rem; }
    .brand { display: flex; align-items: center; gap: 0.6rem; margin-bottom: 0.2rem; }
    .brand .logo { width: 34px; height: 34px; border-radius: 8px; background: #2563eb;
                   color: #fff; display: flex; align-items: center; justify-content: center;
                   font-weight: 700; font-size: 0.95rem; }
    .brand .name { font-size: 1.35rem; font-weight: 700; color: #111827; }
    .brand .name { line-height: 1.2; }
    .brand .tag { color: #6b7280; font-size: 0.85rem; }
    .hero { margin: 2.2rem 0 0.4rem 0; }
    .hero h1 { font-size: 2.1rem; margin-bottom: 0.2rem; }
    .hero p { color: #4b5563; margin-bottom: 0.6rem; }
    .pill { display: inline-block; background: #eff6ff; color: #1d4ed8; border-radius: 999px;
            padding: 0.15rem 0.7rem; font-size: 0.82rem; margin-bottom: 1rem; }
    .pill.grey { background: #f3f4f6; color: #4b5563; }
    .count { background: #e5e7eb; color: #374151; border-radius: 999px; padding: 0 0.5rem;
             font-size: 0.78rem; margin-left: 0.3rem; }
    .doc-meta { color: #6b7280; font-size: 0.8rem; margin-top: -0.7rem; }
    .kb-status { font-size: 0.85rem; color: #374151; }
    .dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%;
           margin-right: 0.4rem; }
    .answer-head { display: flex; justify-content: space-between; color: #374151;
                   font-size: 0.85rem; margin-bottom: 0.2rem; }
    .source-meta { color: #6b7280; font-size: 0.8rem; }
    .snippet { color: #374151; font-size: 0.85rem; font-style: italic;
               border-left: 3px solid #bfdbfe; padding-left: 0.6rem; margin-top: 0.3rem; }
    .stat { border: 1px solid #e5e7eb; border-radius: 8px; padding: 0.5rem 0.7rem;
            margin-bottom: 0.6rem; }
    .stat .label { color: #6b7280; font-size: 0.75rem; }
    .stat .value { color: #111827; font-size: 1.05rem; font-weight: 600; }
    .stat .sub { color: #6b7280; font-size: 0.75rem; }
    </style>
    """.replace("MAX_MB", str(st.get_option("server.maxUploadSize"))),
    unsafe_allow_html=True,
)

INSUFFICIENT_DETAIL = {
    "empty": "The knowledge base is empty. Upload and index PDFs first.",
    "similarity": "No passage in the documents is similar enough to the question.",
    "relevance": "Passages were found, but none of them answers the question.",
    "model": "The retrieved passages do not contain the answer.",
    "verification": "No statement in the draft answer could be checked against its sources.",
}
POLICY_LABEL = {
    "personal_information": "Declined: personal information",
    "investment_advice": "Declined: investment advice",
}


def api(method: str, path: str, **kwargs):
    try:
        r = httpx.request(method, f"{API_URL}{path}", timeout=180, **kwargs)
    except httpx.HTTPError as e:
        st.error(f"Cannot reach the API at {API_URL}: {type(e).__name__}")
        return None
    if r.status_code >= 400:
        detail = r.json().get("detail") if "json" in r.headers.get("content-type", "") else r.text
        st.error(f"API error {r.status_code}: {detail}")
        return None
    return r.json()


def plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


# ---- Sidebar: knowledge base -------------------------------------------------------------
def show_ingest_summary(summary: dict) -> None:
    results = summary["results"]
    ok = sum(r["status"] == "ingested" for r in results)
    st.caption(f"Last upload: {ok} of {plural(len(results), 'file')} indexed in "
               f"{summary['seconds']:.1f} s")
    for item in results:  # indexed files appear in the list below; only exceptions are shown
        name = f"**{item['filename']}**"
        if item["status"] == "duplicate":
            st.info(f"{name} is already in the knowledge base.", icon=":material/content_copy:")
        elif item["status"] != "ingested":
            st.error(f"{name} was not indexed: {item['reason']}", icon=":material/error:")
        for w in item.get("warnings", []):
            st.warning(f"{name}: {w}", icon=":material/warning:")


def document_row(d: dict) -> None:
    name_col, del_col = st.columns([6, 1], vertical_alignment="center")
    name_col.markdown(f":material/description: **{d['filename']}**")
    if del_col.button("", icon=":material/delete:", key=f"del_{d['id']}",
                      help=f"Delete {d['filename']}", type="tertiary"):
        st.session_state.confirm_delete = d["id"]
    st.markdown(f"<div class='doc-meta'>✓ Indexed successfully · {d['pages']} pages · "
                f"{d['chunks']} chunks</div>", unsafe_allow_html=True)
    if st.session_state.get("confirm_delete") == d["id"]:
        with st.container(border=True):
            st.markdown(f"Delete **{d['filename']}** and its {d['chunks']} chunks? "
                        "This cannot be undone.")
            yes, no = st.columns(2)
            if yes.button("Delete", type="primary", key=f"yes_{d['id']}",
                          use_container_width=True):
                if api("DELETE", f"/documents/{d['id']}") is not None:
                    st.session_state.flash = f"Deleted {d['filename']}."
                    st.session_state.pop("last_ingest", None)  # may mention the deleted file
                st.session_state.pop("confirm_delete", None)
                st.rerun()
            if no.button("Cancel", key=f"no_{d['id']}", use_container_width=True):
                st.session_state.pop("confirm_delete", None)
                st.rerun()


st.session_state.setdefault("uploader_key", 0)
st.session_state.setdefault("messages", [])

with st.sidebar:
    st.markdown("### Knowledge Base")
    st.markdown("**Upload PDFs**")
    files = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True,
                             key=f"uploader_{st.session_state.uploader_key}",
                             label_visibility="collapsed")
    if st.button("Index documents", type="primary", disabled=not files,
                 use_container_width=True):
        started = time.perf_counter()
        with st.status(f"Indexing {plural(len(files), 'file')}…", expanded=True) as status:
            st.write("Extracting text, chunking and embedding.")
            res = api("POST", "/ingest",
                      files=[("files", (f.name, f.getvalue(), "application/pdf")) for f in files])
            status.update(label="Done" if res else "Indexing failed",
                          state="complete" if res else "error")
        if res:
            # A new uploader key empties the upload box; the summary survives the rerun.
            st.session_state.last_ingest = {"results": res.get("results", []),
                                            "seconds": time.perf_counter() - started}
            st.session_state.uploader_key += 1
            st.rerun()
    if "last_ingest" in st.session_state:
        show_ingest_summary(st.session_state.last_ingest)

    st.divider()
    docs = api("GET", "/documents") or []
    st.markdown(f"**Documents** <span class='count'>{len(docs)}</span>", unsafe_allow_html=True)
    if flash := st.session_state.pop("flash", None):
        st.success(flash, icon=":material/check:")
    if not docs:
        st.caption("No documents indexed yet.")
    for d in docs:
        document_row(d)

    st.divider()
    st.markdown("**Settings**")
    show_debug = st.toggle("Show retrieval details", value=False,
                           help="Show intent, query rewrite, candidate counts, evidence gates "
                                "and stage timings under each answer.")
    if st.button("New conversation", icon=":material/add_comment:", use_container_width=True):
        st.session_state.messages = []
    st.caption("Starting a new conversation does not delete indexed documents.")

    st.divider()
    if docs:
        st.markdown("<div class='kb-status'><span class='dot' style='background:#16a34a'></span>"
                    "Knowledge base ready</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='kb-status'><span class='dot' style='background:#9ca3af'></span>"
                    "No documents indexed yet</div>", unsafe_allow_html=True)


# ---- Answer rendering ----------------------------------------------------------------------
def verification_status(res: dict) -> str:
    """Evidence-verification status, as reported by the API for this answer."""
    reason, v = res.get("refusal_reason") or "", res.get("verification")
    if reason == "insufficient_evidence:verification":
        return "Filtered: no statement supported"
    if reason.startswith("insufficient"):
        return "Failed evidence gate"
    if res["refused"] or not res["searched"] or v is None:
        return "Not applicable"
    if v == "failed":
        return "Verification unavailable"
    if v == "off":
        return "Off (citations and figures only)"
    return "Filtered" if res.get("removed_claims") else "Passed"


def show_sources(citations: list[dict]) -> None:
    with st.expander(f"Sources ({len(citations)})", icon=":material/format_quote:"):
        for c in citations:
            with st.container(border=True):
                meta = " · ".join(x for x in (f"Page {c['pages']}", c["section"],
                                              "table" if c["kind"] == "table" else "") if x)
                filename = escape(str(c["filename"]))
                meta = escape(meta)
                st.markdown(f"**[{c['n']}] {filename}**  \n"
                            f"<span class='source-meta'>{meta}</span>", unsafe_allow_html=True)
                # One line: a blank line inside the snippet would end the HTML block early.
                snippet = escape(" ".join(str(c["snippet"]).split()))
                st.markdown(f"<div class='snippet'>“{snippet}”</div>", unsafe_allow_html=True)


def stat(col, label: str, value, sub: str = "") -> None:
    sub_html = f"<div class='sub'>{escape(sub)}</div>" if sub else ""
    col.markdown(f"<div class='stat'><div class='label'>{escape(label)}</div>"
                 f"<div class='value'>{escape(str(value))}</div>{sub_html}</div>",
                 unsafe_allow_html=True)


def show_retrieval_details(res: dict) -> None:
    dbg, t = res["debug"], res["timings_ms"]
    plan, ret = dbg.get("plan", {}), dbg.get("retrieval") or {}
    total = t.get("total", 0) / 1000
    with st.expander(f"Retrieval details · {total:.1f} s total", icon=":material/manage_search:"):
        reason = res.get("refusal_reason") or ""
        if reason.startswith("insufficient"):
            gate = "Failed (" + reason.split(":", 1)[1] + ")"
        else:
            gate = "Passed" if ret else "Not run"
        c = st.columns(4)
        stat(c[0], "Detected intent",
             plan.get("intent", res["intent"]).replace("_", " ").capitalize())
        stat(c[1], "Answer format", res["answer_format"].capitalize())
        stat(c[2], "Knowledge base search", "Triggered" if res["searched"] else "Skipped")
        stat(c[3], "Evidence gate", gate)
        c = st.columns(4)
        stat(c[0], "Evidence verification", verification_status(res))
        stat(c[1], "Unsupported claims removed", len(res.get("removed_claims") or []))

        if plan.get("standalone_query"):
            st.markdown("**Rewritten query**")
            st.caption(plan["standalone_query"])
        if plan.get("keywords"):
            st.markdown("**Expanded keywords**")
            st.markdown(" ".join(f":blue-badge[{k.replace(']', '')}]" for k in plan["keywords"]))
        notes = []
        if plan.get("sensitive_domain") not in (None, "none"):
            notes.append(f"sensitive domain: {plan['sensitive_domain'].replace('_', ' ')}")
        if dbg.get("input_pii_redacted"):
            notes.append("redacted from the question: " + ", ".join(dbg["input_pii_redacted"]))
        if ret.get("documents_named"):
            notes.append("documents named: " + ", ".join(ret["documents_named"]))
        if notes:
            st.caption(" · ".join(notes))

        if ret:
            n = ret.get("counts") or {}
            st.markdown("**Retrieval pipeline**")
            c = st.columns(4)
            stat(c[0], "BM25", n.get("bm25", "–"), "keyword candidates")
            stat(c[1], "Semantic", n.get("semantic", "–"), "embedding candidates")
            stat(c[2], "RRF + Deduplication", f"{n.get('fused', '–')} candidates",
                 "sent to re-ranking")
            stat(c[3], "LLM Reranking", f"{n.get('final', '–')} final chunks",
                 f"re-ranking {ret['rerank']}")

            gates = [f"best cosine **{ret['max_cosine']}** vs threshold "
                     f"{ret.get('similarity_threshold', '–')}"]
            if "max_grade" in ret:
                gates.append(f"best re-rank grade **{ret['max_grade']}** vs minimum "
                             f"{ret.get('min_rerank_score', '–')}")
            st.markdown("**Evidence gates:** " + " · ".join(gates))
            cited = {c["chunk_id"]: c["n"] for c in res["citations"]}
            st.dataframe(
                [{"Rank": i + 1, "Chunk": h["id"], "Cosine": h["cosine"],
                  "Re-rank grade (0-3)": h["grade"], "Fused rank": h["fused_rank"],
                  "Cited as": f"[{cited[h['id']]}]" if h["id"] in cited else ""}
                 for i, h in enumerate(ret["final"])],
                hide_index=True, use_container_width=True)

        st.markdown("**Stage latency**")
        sub = ret.get("timings_ms") or {}
        stages = [("Intent & rewrite", t.get("intent")), ("Embedding", sub.get("embed")),
                  ("Hybrid search", sub.get("search")), ("Reranking", sub.get("rerank")),
                  ("Generation", t.get("generate")), ("Evidence check", t.get("verify")),
                  ("Small talk", t.get("chitchat"))]
        if not sub and "retrieval" in t:
            stages.insert(1, ("Retrieval", t["retrieval"]))
        longest = max((ms for _, ms in stages if ms), default=1)
        for label, ms in stages:
            if ms is None:
                continue
            a, b, c3 = st.columns([3, 6, 2], vertical_alignment="center")
            a.caption(label)
            b.progress(min(ms / longest, 1.0))
            c3.caption(f"{ms / 1000:.2f} s")
        calls = ", ".join(f"{k} {v}" for k, v in res["llm_calls"].items()) or "none"
        st.caption(f"Model calls: {calls}")


def show_answer(res: dict) -> None:
    st.markdown(f"<div class='answer-head'><b>Assistant</b>"
                f"<span>{res['timings_ms'].get('total', 0) / 1000:.1f} s</span></div>",
                unsafe_allow_html=True)
    reason = res.get("refusal_reason") or ""
    if reason.startswith("insufficient"):
        stage = reason.split(":", 1)[1] if ":" in reason else ""
        st.warning(f"**Not enough evidence in the documents.** "
                   f"{INSUFFICIENT_DETAIL.get(stage, '')}", icon=":material/search_off:")
    elif res["refused"]:
        st.error(f"**{POLICY_LABEL.get(reason, 'Request declined')}.** {res['answer']}",
                 icon=":material/shield:")
    else:
        st.markdown(res["answer"])
    if res.get("not_covered"):
        st.caption(f"Not found in the documents: {res['not_covered']}")
    if res.get("disclaimer"):
        st.info(res["disclaimer"], icon=":material/info:")

    if res.get("verification") == "failed" and not res["refused"]:
        st.warning("The claim check could not run for this answer. Citations and figures were "
                   "still checked against the sources.", icon=":material/warning:")
    _, copy_col = st.columns([4, 1], vertical_alignment="center")
    if not res["refused"]:
        with copy_col.popover("Copy answer", icon=":material/content_copy:"):
            st.code(res["answer"], language=None, wrap_lines=True)

    if res["citations"]:
        show_sources(res["citations"])
    if res.get("removed_claims"):
        n_removed = len(res["removed_claims"])
        with st.expander(f"{plural(n_removed, 'statement')} removed: not supported by the "
                         "cited sources", icon=":material/warning:"):
            for r in res["removed_claims"]:
                st.markdown(f"- ~~{r['text']}~~ — {r['reason']}")
    if show_debug and res.get("debug"):
        show_retrieval_details(res)


# ---- Main area -------------------------------------------------------------------------------
def actions(docs: list[dict]) -> list[tuple[str, str, str, str | None]]:
    """Starter actions (icon, title, description, question). File names come from the
    knowledge base, so nothing here is specific to one kind of document."""
    first = docs[0]["filename"]
    second = docs[1]["filename"] if len(docs) > 1 else None
    return [
        (":material/summarize:", "Summarize", "Summarize a document",
         f"Summarize the main points of {first}."),
        (":material/search:", "Find information", "Find specific facts",
         f"What are the most important facts and figures in {first}?"),
        (":material/checklist:", "Extract key points", "List the main findings",
         f"List the main findings of {first}."),
        (":material/compare_arrows:", "Compare", "Compare across documents",
         f"Compare the main topics of {first} and {second}." if second else None),
    ]


st.markdown("<div class='brand'><div class='logo'>A</div><div><div class='name'>Ask Your PDFs"
            "</div><div class='tag'>Document Intelligence Assistant</div></div></div>",
            unsafe_allow_html=True)

question = st.chat_input("Ask anything about your documents…")

if not st.session_state.messages and not question:
    welcome = st.empty()
    with welcome.container():
        if not docs:
            st.markdown("<div class='hero'><h1>Get started</h1><p>Upload PDF documents to "
                        "build your knowledge base.</p><span class='pill grey'>No documents "
                        "indexed yet</span></div>", unsafe_allow_html=True)
            steps = [(":material/upload_file:", "1. Upload PDFs",
                      "Use the Knowledge Base panel on the left."),
                     (":material/database:", "2. Index your documents",
                      "Text is extracted, chunked and embedded."),
                     (":material/forum:", "3. Ask questions",
                      "Answers cite the pages they come from.")]
            for col, (icon, title, text) in zip(st.columns(3), steps, strict=True):
                with col.container(border=True):
                    st.markdown(f"{icon} **{title}**")
                    st.caption(text)
        else:
            st.markdown("<div class='hero'><h1>What would you like to know?</h1><p>Explore "
                        "your documents with evidence-backed answers and verifiable "
                        f"citations.</p><span class='pill'>{plural(len(docs), 'document')} "
                        "ready to query</span></div>", unsafe_allow_html=True)
            cols = st.columns(2)
            for i, (icon, title, desc, q) in enumerate(actions(docs)):
                with cols[i % 2].container(border=True):
                    st.markdown(f"{icon} **{title}**")
                    st.caption(desc if q else f"{desc} (needs two or more documents)")
                    if st.button(q or "Upload another document to compare", key=f"act_{i}",
                                 type="tertiary", disabled=q is None):
                        question = q
    if question:
        welcome.empty()

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        if m["role"] == "assistant" and "result" in m:
            show_answer(m["result"])
        else:
            st.markdown(m["content"])

if question:
    history = [{"role": m["role"], "content": m["content"]}
               for m in st.session_state.messages][-12:]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the documents and checking the answer…"):
            res = api("POST", "/query",
                      json={"question": question, "history": history, "debug": show_debug})
        if res:
            show_answer(res)
            st.session_state.messages.append(
                {"role": "assistant", "content": res["answer"], "result": res})
