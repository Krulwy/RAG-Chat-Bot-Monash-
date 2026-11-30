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

from src.config import MAX_INPUT_CHARS, MAX_HISTORY_TURNS
from src.security import check_rate_limit, validate_query
from src.rag_engine import init_vectorstore, build_rag_chain

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="Monash Malaysia Academic Advisor",
    page_icon="🎓",
    layout="centered",
)

# API Key setup
if "GOOGLE_API_KEY" in st.secrets:
    os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]
elif "GOOGLE_API_KEY" not in os.environ:
    st.error("Missing GOOGLE_API_KEY in Streamlit Secrets or environment variables.")
    st.stop()

@st.cache_resource
def get_vectorstore():
    return init_vectorstore()

vectorstore = get_vectorstore()

# Sidebar Controls
with st.sidebar:
    st.header("⚙️ Advisor Settings")
    faculty_filter = st.selectbox(
        "Filter by Faculty:",
        ["All Faculties", "engineering", "business", "information-technology", "science"],
    )
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.chat_history = []
        st.rerun()
    st.divider()
    st.caption(f"Indexed Knowledge Chunks: {vectorstore._collection.count()}")

st.title("🎓 Monash University Course Advisor")
st.caption("Ask questions about undergraduate courses, entry pathways, and specialisations at Monash University Malaysia.")

# Session State Initialization
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi! Ask me anything about Monash Malaysia undergraduate programs."}
    ]
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "request_timestamps" not in st.session_state:
    st.session_state.request_timestamps = []

# Render Chat History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Starter Prompts (only shown on fresh session)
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
    # Security Check 1: Input Validation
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
        with st.spinner("Searching Monash course catalogs..."):
            try:
                rag_chain = build_rag_chain(vectorstore, faculty_filter)
                result = rag_chain.invoke({
                    "input": validated_msg,
                    "chat_history": st.session_state.chat_history,
                })
                answer = result["answer"]
                st.markdown(answer)

                # Update sliding memory window
                st.session_state.chat_history.extend([
                    HumanMessage(content=validated_msg),
                    AIMessage(content=answer),
                ])
                st.session_state.chat_history = st.session_state.chat_history[-MAX_HISTORY_TURNS:]

                # Render verified source links
                sources = sorted({
                    d.metadata["source"]
                    for d in result.get("context", [])
                    if "source" in d.metadata
                })
                if sources:
                    with st.expander("📚 Verified Sources"):
                        for src in sources:
                            st.markdown(f"- [{src}]({src})")

                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as e:
                logger.exception("RAG pipeline error: %s", e)
                st.error("Sorry, the advisor is temporarily busy. Please try again in a few seconds.")