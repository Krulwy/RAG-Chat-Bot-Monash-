import logging
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_classic.chains import create_retrieval_chain, create_history_aware_retriever
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

from src.config import (
    EMBEDDING_MODEL, LLM_MODEL, CHROMA_DIR, COLLECTION_NAME,
    RETRIEVER_K, RETRIEVER_FETCH_K, CONTEXTUALIZE_Q_PROMPT, SYSTEM_QA_PROMPT
)

logger = logging.getLogger(__name__)

def init_vectorstore() -> Chroma:
    """Loads the persisted ChromaDB collection from disk."""
    logger.info("Loading ChromaDB from %s", CHROMA_DIR)
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )

def build_rag_chain(vectorstore: Chroma, faculty_filter: str = "All Faculties"):
    """Builds a history-aware RAG chain with MMR retrieval."""
    search_kwargs = {"k": RETRIEVER_K, "fetch_k": RETRIEVER_FETCH_K}
    if faculty_filter != "All Faculties":
        search_kwargs["filter"] = {"faculty": faculty_filter}

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs=search_kwargs,
    )

    llm = ChatGoogleGenerativeAI(model=LLM_MODEL)

    # 1. Reformulate follow-up questions into standalone search queries
    contextualize_prompt = ChatPromptTemplate.from_messages([
        ("system", CONTEXTUALIZE_Q_PROMPT),
        MessagesPlaceholder("chat_history"),
        ("human", "<student_query>{input}</student_query>"),
    ])
    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_prompt
    )

    # 2. Generate grounded response
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_QA_PROMPT),
        MessagesPlaceholder("chat_history"),
        ("human", "<student_query>{input}</student_query>"),
    ])
    qa_chain = create_stuff_documents_chain(llm, qa_prompt)
    return create_retrieval_chain(history_aware_retriever, qa_chain)