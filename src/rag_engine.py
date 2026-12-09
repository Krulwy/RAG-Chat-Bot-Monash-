import logging
from typing import Any, List, Optional

from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.retrievers import BaseRetriever
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_classic.chains import create_retrieval_chain, create_history_aware_retriever
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

try:
    from langchain_classic.retrievers import EnsembleRetriever
except ImportError:
    from langchain.retrievers import EnsembleRetriever

from src.config import (
    EMBEDDING_MODEL,
    LLM_MODEL,
    LLM_TEMPERATURE,
    CHROMA_DIR,
    COLLECTION_NAME,
    RETRIEVER_K,
    RETRIEVER_FETCH_K,
    RETRIEVER_LAMBDA_MULT,
    HYBRID_VECTOR_WEIGHT,
    HYBRID_BM25_WEIGHT,
    MAX_EXPANDED_SOURCES,
    MAX_CONTEXT_CHUNKS,
    DEFAULT_FACULTIES,
    CONTEXTUALIZE_Q_PROMPT,
    SYSTEM_QA_PROMPT,
)

logger = logging.getLogger(__name__)


class SourceExpandingRetriever(BaseRetriever):
    """Expands the top matched source URLs to include their sibling chunks for full-page coverage."""

    base_retriever: Any
    vectorstore: Any
    max_expanded_sources: int = MAX_EXPANDED_SOURCES
    max_total_docs: int = MAX_CONTEXT_CHUNKS

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Optional[CallbackManagerForRetrieverRun] = None,
    ) -> List[Document]:
        initial_docs = self.base_retriever.invoke(query)
        if not initial_docs:
            return []

        top_sources: List[str] = []
        for doc in initial_docs:
            src = doc.metadata.get("source")
            if src and src not in top_sources:
                top_sources.append(src)
            if len(top_sources) >= self.max_expanded_sources:
                break

        merged: List[Document] = []
        seen = set()

        def add_doc(d: Document):
            key = (d.metadata.get("source", ""), d.page_content)
            if key not in seen:
                seen.add(key)
                merged.append(d)

        # Preserve highest-ranked initial matches first
        for doc in initial_docs:
            add_doc(doc)

        # Pull sibling chunks from the top matched URLs so multi-part questions see the whole page
        if top_sources and len(merged) < self.max_total_docs:
            try:
                where_clause = (
                    {"source": top_sources[0]}
                    if len(top_sources) == 1
                    else {"source": {"$in": top_sources}}
                )
                raw = self.vectorstore.get(
                    where=where_clause,
                    include=["documents", "metadatas"],
                )
                by_source: dict[str, List[Document]] = {s: [] for s in top_sources}
                for text, meta in zip(raw.get("documents") or [], raw.get("metadatas") or []):
                    if text and meta and meta.get("source") in by_source:
                        by_source[meta["source"]].append(Document(page_content=text, metadata=meta))

                for src in top_sources:
                    for sibling in by_source.get(src, []):
                        if len(merged) >= self.max_total_docs:
                            break
                        add_doc(sibling)
            except Exception as e:
                logger.warning("Source expansion failed (%s); returning initial chunks.", e)

        return merged[: self.max_total_docs]


def init_vectorstore() -> Chroma:
    """Loads the persisted ChromaDB collection from disk."""
    logger.info("Loading ChromaDB from %s", CHROMA_DIR)
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )


def init_llm() -> ChatGoogleGenerativeAI:
    """Initializes the Gemini chat model (intended to be cached by the caller)."""
    logger.info("Initializing LLM: %s (temperature=%s)", LLM_MODEL, LLM_TEMPERATURE)
    return ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=LLM_TEMPERATURE)


def get_available_faculties(vectorstore: Chroma) -> List[str]:
    """Returns sorted faculty names present in ChromaDB, falling back to DEFAULT_FACULTIES."""
    try:
        data = vectorstore.get(include=["metadatas"])
        faculties = sorted({
            meta["faculty"]
            for meta in (data.get("metadatas") or [])
            if meta and meta.get("faculty")
        })
        if faculties:
            return faculties
    except Exception as e:
        logger.warning("Could not read faculty metadata from ChromaDB: %s", e)
    return list(DEFAULT_FACULTIES)


def _build_hybrid_retriever(vectorstore: Chroma, faculty_filter: str):
    """Combines Chroma MMR + BM25 hybrid search with top-source sibling expansion."""
    search_kwargs = {
        "k": RETRIEVER_K,
        "fetch_k": RETRIEVER_FETCH_K,
        "lambda_mult": RETRIEVER_LAMBDA_MULT,
    }
    where_filter = None
    if faculty_filter != "All Faculties":
        # Include "general" pages (admissions, fees, scholarships, pathways) alongside the selected faculty
        if faculty_filter == "general":
            where_filter = {"faculty": "general"}
        else:
            where_filter = {"faculty": {"$in": [faculty_filter, "general"]}}
        search_kwargs["filter"] = where_filter

    vector_retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs=search_kwargs,
    )

    base_retriever = vector_retriever
    try:
        raw = vectorstore.get(where=where_filter, include=["documents", "metadatas"])
        docs = [
            Document(page_content=text, metadata=meta or {})
            for text, meta in zip(raw.get("documents") or [], raw.get("metadatas") or [])
            if text
        ]
        if not docs:
            logger.warning("No documents found for BM25 (faculty=%s); using vector retriever only.", faculty_filter)
        else:
            bm25_retriever = BM25Retriever.from_documents(docs, k=RETRIEVER_K)
            base_retriever = EnsembleRetriever(
                retrievers=[vector_retriever, bm25_retriever],
                weights=[HYBRID_VECTOR_WEIGHT, HYBRID_BM25_WEIGHT],
            )
    except Exception as e:
        logger.warning("BM25 initialization failed (%s); falling back to vector retriever.", e)

    return SourceExpandingRetriever(
        base_retriever=base_retriever,
        vectorstore=vectorstore,
    )


def build_rag_chain(
    vectorstore: Chroma,
    faculty_filter: str = "All Faculties",
    llm: Optional[ChatGoogleGenerativeAI] = None,
):
    """Builds a history-aware hybrid (MMR + BM25) RAG chain."""
    retriever = _build_hybrid_retriever(vectorstore, faculty_filter)
    llm = llm or init_llm()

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
