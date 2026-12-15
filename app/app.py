"""Chat with 10-K filings: cited answers, checked against their sources.

Runs as a Databricks App (see app.yaml at the repo root). Locally:
    databricks auth login --host <workspace-url>
    DATABRICKS_WAREHOUSE_ID=<id> streamlit run app/app.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from lakehouse_rag.answer import answer_question  # noqa: E402
from lakehouse_rag.companies import COMPANIES  # noqa: E402
from lakehouse_rag.databricks_io import DatabricksBackend, Settings  # noqa: E402

st.set_page_config(page_title="Lakehouse RAG · 10-K chat", page_icon="📄", layout="wide")

BADGES = {
    "grounded": ("✅ Grounded", "Every claim checked out against its cited source."),
    "partly_unsupported": ("⚠️ Partly unsupported", "Flagged sentences were not supported by their sources."),
    "withheld": ("⛔ Withheld", "Most claims were unsupported, so the answer is not shown."),
    "not_verified": ("❔ Not verified", "The grounding check could not run."),
    "not_covered": ("ℹ️ Not in the filings", "Only the 10 companies' latest 10-Ks are loaded."),
}


@st.cache_resource
def backend() -> DatabricksBackend:
    return DatabricksBackend(Settings.from_env())


def render_answer(answer) -> None:
    by_id = {s.sid: s for s in answer.sources}
    label, help_text = BADGES[answer.grounding.verdict]
    if answer.grounding.verdict == "withheld":
        st.warning("The draft answer was mostly unsupported by the filings, so it is withheld.")
    else:
        text = answer.text
        for s in answer.grounding.unsupported:
            text = text.replace(s.text, f"~~{s.text}~~ ⚠️")

        def link(match: re.Match) -> str:
            sid = match.group(1)
            src = by_id.get(sid)
            return f"[[{sid}]]({src.url})" if src and src.url else f"[{sid}]"

        st.markdown(re.sub(r"\[(S\d+)\]", link, text))
    st.caption(f"{label} · {help_text}")
    if answer.grounding.verdict == "not_covered":
        return
    with st.expander(f"Sources ({len(answer.sources)})"):
        for s in answer.sources:
            st.markdown(f"**[{s.sid}] {s.label}**")
            st.text(s.text[:800])
        for s in answer.grounding.unsupported:
            st.markdown(f"⚠️ *{s.reason}*: {s.text}")


st.title("📄 Ask the 10-Ks")
st.caption("Answers come only from the latest annual reports of: " + ", ".join(c.ticker for c in COMPANIES))

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant" and "answer" in message:
            render_answer(message["answer"])
        else:
            st.markdown(message["content"])

if question := st.chat_input("e.g. Compare Apple's and Microsoft's total revenue"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Finding sources, writing and checking the answer…"):
            b = backend()
            history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages[:-1]]
            answer = answer_question(question, b.fetch_facts, b.search_chunks, b.complete, history=history)
        render_answer(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer.text, "answer": answer})
