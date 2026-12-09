# 1. SQLite patch for Streamlit Cloud (safe fallback for local/Codespaces)
try:
    __import__("pysqlite3")
    import sys
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

import os
import logging
import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage

from src.config import MAX_INPUT_CHARS, MAX_HISTORY_TURNS, WELCOME_MESSAGE
from src.security import check_rate_limit, validate_query
from src.rag_engine import (
    init_vectorstore,
    init_llm,
    build_rag_chain,
    get_available_faculties,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="Monash Malaysia Academic Advisor",
    page_icon="🎓",
    layout="centered",
)


def load_api_key() -> str | None:
    """Safely resolves GOOGLE_API_KEY from env vars or Streamlit Secrets."""
    if api_key := os.environ.get("GOOGLE_API_KEY"):
        return api_key
    try:
        if "GOOGLE_API_KEY" in st.secrets:
            os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]
            return os.environ["GOOGLE_API_KEY"]
    except Exception:
        # st.secrets raises when running locally without .streamlit/secrets.toml
        pass
    return None


if not load_api_key():
    st.error("Missing GOOGLE_API_KEY in Streamlit Secrets or environment variables.")
    st.stop()


@st.cache_resource
def get_vectorstore():
    return init_vectorstore()


@st.cache_resource
def get_llm():
    return init_llm()


@st.cache_resource
def get_rag_chain(_vectorstore, _llm, faculty_filter: str):
    """Caches the hybrid retriever (Chroma + BM25) and RAG chain per faculty filter."""
    return build_rag_chain(_vectorstore, faculty_filter=faculty_filter, llm=_llm)


@st.cache_data(ttl=300)
def get_faculties(_vectorstore):
    return ["All Faculties", *get_available_faculties(_vectorstore)]


def reset_chat():
    st.session_state.messages = [{"role": "assistant", "content": WELCOME_MESSAGE}]
    st.session_state.chat_history = []


def render_sources(sources: list[str]):
    if sources:
        with st.expander("📚 Verified Sources"):
            for src in sources:
                st.markdown(f"- [{src}]({src})")


def render_debug_context(chunks: list[dict]):
    if chunks:
        with st.expander(f"🔍 Retrieved Context ({len(chunks)} chunks)"):
            for i, chunk in enumerate(chunks, 1):
                st.markdown(f"**Chunk {i}** — `{chunk['source']}`")
                st.text(chunk["content"])
                if i < len(chunks):
                    st.divider()


vectorstore = get_vectorstore()
llm = get_llm()

# Sidebar Controls
with st.sidebar:
    st.header("⚙️ Advisor Settings")
    faculty_filter = st.selectbox(
        "Filter by Faculty:",
        get_faculties(vectorstore),
    )
    show_debug_context = st.toggle("🔍 Show Retrieved Context", value=False)
    if st.button("🗑️ Clear Chat", use_container_width=True):
        reset_chat()
        st.rerun()
    st.divider()
    st.caption(f"Indexed Knowledge Chunks: {vectorstore._collection.count()}")

st.title("🎓 Monash University Course Advisor")
st.caption("Ask questions about undergraduate courses, entry pathways, and specialisations at Monash University Malaysia.")

# Session State Initialization
if "messages" not in st.session_state:
    reset_chat()
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "request_timestamps" not in st.session_state:
    st.session_state.request_timestamps = []

# Render Chat History (including persisted Verified Sources)
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        render_sources(msg.get("sources", []))
        if show_debug_context:
            render_debug_context(msg.get("debug_chunks", []))

# Starter Prompts (only shown on fresh or cleared session)
user_query = None
if len(st.session_state.messages) == 1:
    col1, col2 = st.columns(2)
    if col1.button("🔬 School of Science Courses", use_container_width=True):
        user_query = "What undergraduate courses are offered in the School of Science?"
    if col2.button("⚙️ Engineering Specialisations", use_container_width=True):
        user_query = "What engineering specialisations can I choose after the common first year?"

if chat_input := st.chat_input("Ask about Monash courses...", max_chars=MAX_INPUT_CHARS):
    user_query = chat_input

if user_query:
    # Security Check 1: Input Validation & XML Tag Sanitization
    is_valid, validated_msg = validate_query(user_query)
    if not is_valid:
        st.warning(validated_msg)
        st.stop()

    # Security Check 2: Rate Limiting
    allowed, updated_timestamps = check_rate_limit(st.session_state.request_timestamps)
    st.session_state.request_timestamps = updated_timestamps
    if not allowed:
        st.warning("⚠️ Rate limit reached. Please wait a minute before sending another message.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": validated_msg})
    with st.chat_message("user"):
        st.markdown(validated_msg)

    with st.chat_message("assistant"):
        try:
            rag_chain = get_rag_chain(vectorstore, llm, faculty_filter)
            retrieved_docs = []

            def response_stream():
                for chunk in rag_chain.stream({
                    "input": validated_msg,
                    "chat_history": st.session_state.chat_history,
                }):
                    if "context" in chunk:
                        retrieved_docs.extend(chunk["context"])
                    if "answer" in chunk:
                        yield chunk["answer"]

            with st.spinner("Searching Monash course catalogs..."):
                stream = response_stream()
                # Pull first token inside spinner so the user sees immediate progress
                first_chunk = next(stream, "")

            def full_stream():
                if first_chunk:
                    yield first_chunk
                yield from stream

            answer = st.write_stream(full_stream())
            answer = answer if isinstance(answer, str) else ""

            # Update sliding memory window
            st.session_state.chat_history.extend([
                HumanMessage(content=validated_msg),
                AIMessage(content=answer),
            ])
            st.session_state.chat_history = st.session_state.chat_history[-MAX_HISTORY_TURNS:]

            # Render and persist verified source links (and optional debug context)
            sources = sorted({
                d.metadata["source"]
                for d in retrieved_docs
                if "source" in d.metadata
            })
            debug_chunks = [
                {
                    "source": d.metadata.get("source", "unknown"),
                    "content": d.page_content,
                }
                for d in retrieved_docs
            ]
            render_sources(sources)
            if show_debug_context:
                render_debug_context(debug_chunks)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources,
                "debug_chunks": debug_chunks,
            })
        except Exception as e:
            logger.exception("RAG pipeline error: %s", e)
            st.error("Sorry, the advisor is temporarily busy. Please try again in a few seconds.")
