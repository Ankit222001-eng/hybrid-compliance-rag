import os
from datetime import date

import streamlit as st

import compliance_rag as rag


st.set_page_config(
    page_title="RBI Compliance RAG",
    page_icon="⚖",
    layout="wide",
)


def configure_provider():
    try:
        groq_key = st.secrets["GROQ_API_KEY"]
        groq_model = st.secrets.get("GROQ_MODEL", "openai/gpt-oss-20b")
    except (KeyError, FileNotFoundError):
        groq_key = os.getenv("GROQ_API_KEY")
        groq_model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

    if groq_key:
        os.environ["GROQ_API_KEY"] = groq_key
        os.environ["GROQ_MODEL"] = groq_model


@st.cache_resource(show_spinner="Loading RBI corpus and retrieval models...")
def load_retriever():
    docs = rag.load_docs()
    chunks = [chunk for doc in docs for chunk in rag.chunk(doc)]
    return docs, rag.Retriever(chunks)


configure_provider()

st.title("RBI Compliance Copilot")
st.caption("Grounded answers from RBI circulars with citations and an as-of date")

with st.sidebar:
    st.header("Query settings")
    as_of = st.date_input("Circulars effective as of", value=date.today())
    st.divider()
    groq_configured = bool(os.getenv("GROQ_API_KEY"))
    st.caption("Groq configured" if groq_configured else "Ollama fallback")

try:
    docs, retriever = load_retriever()
except Exception as exc:
    st.error(f"Corpus could not be loaded: {exc}")
    st.stop()

question = st.text_input("Ask a compliance question", placeholder="What revised instructions apply to periodic updation of KYC?")

if st.button("Ask RBI copilot", type="primary", use_container_width=True):
    question = question.strip()
    if not question:
        st.stop()

    allowed = rag.active_docs(docs, as_of)
    hits = retriever.search(question, allowed)

    with st.spinner("Retrieving and verifying sources..."):
        answer = rag.answer(question, hits, as_of)

    st.subheader("Answer")
    if answer.startswith("Answer withheld"):
        st.warning(answer)
    else:
        st.markdown(answer)

    st.subheader("Retrieved evidence")
    if not hits:
        st.info("No documents were effective on the selected date.")
    else:
        for hit in hits:
            with st.expander(f"{hit['cid']} - effective {hit['effective']}"):
                st.write(hit["text"])
                st.caption(f"Document: {hit['doc']} | Amends: {', '.join(hit['amends']) or 'None'}")
