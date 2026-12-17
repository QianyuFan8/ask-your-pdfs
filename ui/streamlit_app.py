"""Streamlit chat UI for the RAG API. Run: streamlit run ui/streamlit_app.py"""

import os

import httpx
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Ask the Annual Reports", page_icon="📄", layout="wide")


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


# ---- Sidebar: upload + documents ---------------------------------------------------------
with st.sidebar:
    st.header("Knowledge base")
    files = st.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)
    if st.button("Ingest", disabled=not files, use_container_width=True):
        with st.spinner("Extracting, chunking and embedding…"):
            res = api("POST", "/ingest",
                      files=[("files", (f.name, f.getvalue(), "application/pdf")) for f in files])
        for item in (res or {}).get("results", []):
            msg = f"**{item['filename']}**: {item['status']}"
            if item["status"] == "ingested":
                st.success(f"{msg} · {item['pages']} pages · {item['chunks']} chunks · "
                           f"{item['tables']} tables")
            elif item["status"] == "duplicate":
                st.info(msg)
            else:
                st.error(f"{msg} · {item['reason']}")
            for w in item.get("warnings", []):
                st.warning(w)

    docs = api("GET", "/documents") or []
    st.caption(f"{len(docs)} document(s)")
    for d in docs:
        st.markdown(f"- {d['filename']} · {d['pages']} p · {d['chunks']} chunks")
    st.divider()
    show_debug = st.toggle("Show retrieval details", value=False)
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []


# ---- Chat ----------------------------------------------------------------------------------
st.title("Ask the Annual Reports")
st.caption("Answers come only from the uploaded PDFs and cite their sources. "
           "Not financial advice.")

if "messages" not in st.session_state:
    st.session_state.messages = []


def show_answer(res: dict) -> None:
    if res["refused"]:
        reason = res.get("refusal_reason") or ""
        label = "Not enough evidence in the documents" if reason.startswith("insufficient") \
            else "Request declined"
        st.warning(f"**{label}.** {res['answer']}")
    else:
        st.markdown(res["answer"])
    if res.get("not_covered"):
        st.caption(f"Not found in the documents: {res['not_covered']}")
    if res.get("disclaimer"):
        st.info(res["disclaimer"])
    meta = [f"intent: {res['intent']}", f"format: {res['answer_format']}",
            "searched the documents" if res["searched"] else "no search"]
    st.caption(" · ".join(meta))
    if res["citations"]:
        with st.expander(f"Sources ({len(res['citations'])})"):
            for c in res["citations"]:
                st.markdown(f"**[{c['n']}] {c['filename']}** · {c['section'] or '—'} · "
                            f"p. {c['pages']}{' · table' if c['kind'] == 'table' else ''}")
                st.text(c["snippet"])
    if res.get("removed_claims"):
        with st.expander(f"Removed by the evidence check ({len(res['removed_claims'])})"):
            for r in res["removed_claims"]:
                st.markdown(f"- ~~{r['text']}~~ — {r['reason']}")
    if show_debug and res.get("debug"):
        with st.expander("Retrieval details"):
            st.json({"timings_ms": res["timings_ms"], "llm_calls": res["llm_calls"],
                     **res["debug"]})


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        if m["role"] == "assistant" and "result" in m:
            show_answer(m["result"])
        else:
            st.markdown(m["content"])

if question := st.chat_input("Ask about the uploaded reports…"):
    history = [{"role": m["role"], "content": m["content"]}
               for m in st.session_state.messages][-12:]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"), st.spinner("Searching and answering…"):
        res = api("POST", "/query",
                  json={"question": question, "history": history, "debug": show_debug})
        if res:
            show_answer(res)
            st.session_state.messages.append(
                {"role": "assistant", "content": res["answer"], "result": res})
