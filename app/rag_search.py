"""RAG-based profile search with FAISS vector store and optional Ollama LLM."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

from langchain_core.prompts import PromptTemplate
from langchain_community.llms import Ollama
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document
from langchain_community.embeddings import HuggingFaceEmbeddings


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
INDEX_DIR = DATA_DIR / "faiss_index"
METADATA_PATH = INDEX_DIR / "metadata.json"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "tinyllama")  # Using tinyllama for minimal memory usage
DEFAULT_TOP_K = int(os.getenv("TOP_K_RESULTS", "3"))
# Set DISABLE_LLM=1 to skip LLM summarization entirely (useful when memory is constrained)
DISABLE_LLM = os.getenv("DISABLE_LLM", "0").lower() in ("1", "true", "yes")


SUMMARY_PROMPT = PromptTemplate(
    input_variables=["question", "context"],
    template=(
        "You are an AI assistant helping a recruiter find the best candidates for a role.\n"
        "Using only the provided candidate profiles, write a concise summary (<= 120 words) "
        "that answers the user's query.\n"
        "Highlight top matches with name, title, location, experience, and relevant skills.\n"
        "Do NOT invent information or mention candidates not included in the context.\n\n"
        "User query:\n{question}\n\n"
        "Candidate profiles:\n{context}\n\n"
        "Summary:"
    ),
)


class IndexNotBuiltError(RuntimeError):
    """Raised when the FAISS index has not yet been generated."""


def ensure_index_files() -> None:
    """Check that FAISS index exists before searching."""
    index_file = INDEX_DIR / "index.faiss"
    if not index_file.exists():
        raise IndexNotBuiltError(
            f"FAISS index not found at {index_file}. "
            "Run `python app/build_index.py` to build it before searching."
        )


@lru_cache(maxsize=1)
def load_embeddings() -> Embeddings:
    """Load embedding model (cached for Streamlit)."""
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)


@lru_cache(maxsize=1)
def load_vector_store() -> FAISS:
    """Load persisted FAISS vector store."""
    ensure_index_files()
    embeddings = load_embeddings()
    return FAISS.load_local(
        str(INDEX_DIR),
        embeddings,
        allow_dangerous_deserialization=True,
    )


def load_metadata() -> List[Dict]:
    """Load profile metadata for UI rendering."""
    if not METADATA_PATH.exists():
        return []

    with METADATA_PATH.open("r", encoding="utf-8") as fp:
        return json.load(fp)


@lru_cache(maxsize=1)
def get_metadata_by_name() -> Dict[str, Dict]:
    """Index metadata by candidate name."""
    metadata = load_metadata()
    return {item.get("name", ""): item for item in metadata}


def build_context(documents: List[Document]) -> str:
    """Combine documents into a single string for LLM prompt."""
    blocks = []
    for doc in documents:
        blocks.append(doc.page_content)
    return "\n\n---\n\n".join(blocks)


def summarize_candidates(question: str, documents: List[Document]) -> str:
    """Generate summary using Ollama LLM, with fallback if unavailable."""
    if not documents:
        return "No matching candidates were found. Try broadening your search terms."

    if DISABLE_LLM:
        return _generate_fallback_summary(question, documents)

    prompt = SUMMARY_PROMPT.format(question=question, context=build_context(documents))

    try:
        llm = Ollama(model=OLLAMA_MODEL, temperature=0.1, base_url="http://localhost:11434")
        response = llm.invoke(prompt)
        return str(response).strip() if isinstance(response, str) else str(response)
    except Exception:
        return _generate_fallback_summary(question, documents)


def _generate_fallback_summary(question: str, documents: List[Document]) -> str:
    """Template-based summary when LLM is unavailable."""
    summary_parts = [f"**Found {len(documents)} matching candidate(s) for:** '{question}'\n\n"]
    
    for i, doc in enumerate(documents[:5], 1):
        metadata = doc.metadata
        name = metadata.get("name", "Unknown")
        role = metadata.get("role") or metadata.get("title", "N/A")
        location = metadata.get("location", "N/A")
        experience = metadata.get("experience") or metadata.get("experience_years", "N/A")
        skills = metadata.get("skills", "N/A")
        summary_text = metadata.get("summary", "")[:100]
        
        summary_parts.append(
            f"**{i}. {name}** - {role}\n"
            f"   📍 Location: {location}  |  ⏱️ Experience: {experience}\n"
            f"   🛠️ Skills: {skills}\n"
        )
        if summary_text:
            summary_parts.append(f"   📝 {summary_text}...\n")
        summary_parts.append("\n")
    
    if len(documents) > 5:
        summary_parts.append(f"*... and {len(documents) - 5} more candidate(s) shown below.*\n\n")
    
    if DISABLE_LLM:
        summary_parts.append(
            "*Note: LLM summarization is disabled. Profiles are ranked by semantic similarity to your query.*"
        )
    else:
        summary_parts.append(
            "*Note: AI summarization unavailable (memory constraints). "
            "Profiles are ranked by semantic similarity to your query.*"
        )
    
    return "".join(summary_parts)


def retrieve_candidates(question: str, top_k: Optional[int] = None) -> List[Document]:
    """Retrieve most relevant candidates for the query."""
    if not question.strip():
        return []
    vector_store = load_vector_store()
    return vector_store.similarity_search(question, k=top_k or DEFAULT_TOP_K)


def format_profile_metadata(doc: Document) -> Dict:
    """Format document metadata for UI display."""
    metadata = dict(doc.metadata)
    metadata["score"] = getattr(doc, "score", None)
    return metadata


def search_profiles(question: str, top_k: Optional[int] = None) -> Dict:
    """Perform RAG search and return summary + profiles."""
    documents = retrieve_candidates(question, top_k=top_k)
    summary = summarize_candidates(question, documents)
    profiles = [format_profile_metadata(doc) for doc in documents]
    return {"summary": summary, "profiles": profiles}



