"""
Utility script to generate embeddings for applicant profiles and persist a FAISS index.

Runs entirely on local resources (CSV dataset + sentence-transformer embeddings).
Designed so the data-loading layer can be swapped with Supabase or Odoo later.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Iterable, List, Tuple

import pandas as pd
from langchain_core.documents import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
CSV_PATH = DATA_DIR / "profiles.csv"
INDEX_DIR = DATA_DIR / "faiss_index"

# Model compatible with CPU-only environments and included in requirements.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_profiles(source: str = "csv") -> pd.DataFrame:
    """
    Load applicant profiles from the selected source.

    Parameters
    ----------
    source:
        Currently only "csv" is implemented. Future options include "supabase" or "odoo".

    Returns
    -------
    pandas.DataFrame
        Tabular representation of all available applicant profiles.
    """
    if source == "csv":
        if not CSV_PATH.exists():
            raise FileNotFoundError(
                f"CSV dataset not found at {CSV_PATH}. "
                "Add your profiles to data/profiles.csv before building the index."
            )
        return pd.read_csv(CSV_PATH).fillna("")

    if source == "supabase":
        raise NotImplementedError(
            "Supabase loading is not yet implemented. "
            "See README.md for integration notes."
        )

    raise ValueError(f"Unsupported data source: {source}")


def profile_to_document(row: pd.Series) -> Document:
    """
    Convert a profile row into a LangChain Document with rich metadata.
    """
    # Handle both old schema (title, experience_years) and new schema (role, experience)
    role = row.get("role") or row.get("title", "")
    experience = row.get("experience", "") or (f"{row.get('experience_years', '')} years" if row.get("experience_years") else "N/A")
    skills = row.get("skills", "")
    summary = row.get("summary", "")
    location = row.get("location", "")

    # Construct page content with enough context for the retriever.
    page_content = (
        f"Name: {row.get('name', 'Unknown')}\n"
        f"Role: {role}\n"
        f"Location: {location}\n"
        f"Experience: {experience}\n"
        f"Skills: {skills}\n"
        f"Summary: {summary}"
    )

    metadata = {
        "name": row.get("name", ""),
        "title": role,  # Keep 'title' for backward compatibility with UI
        "role": role,
        "location": location,
        "experience": experience,
        "experience_years": experience,  # Keep for backward compatibility
        "skills": skills,
        "summary": summary,
    }

    return Document(page_content=page_content, metadata=metadata)


def build_documents(df: pd.DataFrame) -> List[Document]:
    """
    Transform the DataFrame into a list of Documents that FAISS can index.
    """
    documents = [profile_to_document(row) for _, row in df.iterrows()]
    if not documents:
        raise ValueError("No profiles found. Provide at least one profile in the dataset.")
    return documents


def save_metadata(documents: Iterable[Document], output_dir: Path) -> None:
    """
    Persist profile metadata to JSON so the UI can render rich profile cards.
    """
    metadata_list = [doc.metadata for doc in documents]
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "metadata.json"
    with metadata_path.open("w", encoding="utf-8") as fp:
        json.dump(metadata_list, fp, indent=2)


def build_and_save_index(source: str = "csv") -> Tuple[FAISS, HuggingFaceEmbeddings]:
    """
    Create embeddings, build FAISS index, and persist it to disk.
    """
    print(f"Loading profiles from: {source}")
    df = load_profiles(source=source)
    documents = build_documents(df)

    print("Loading embedding model...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

    print(f"Computing embeddings for {len(documents)} profiles...")
    vector_store = FAISS.from_documents(documents, embeddings)

    print(f"Saving FAISS index to {INDEX_DIR} ...")
    vector_store.save_local(str(INDEX_DIR))
    save_metadata(documents, INDEX_DIR)

    print("Index build complete.")
    return vector_store, embeddings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build FAISS index for profile search.")
    parser.add_argument(
        "--source",
        default=os.getenv("PROFILE_SOURCE", "csv"),
        choices=["csv", "supabase"],
        help=(
            "Data source to ingest profiles from. "
            "Supabase integration is a placeholder for future expansion."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_and_save_index(source=args.source)


if __name__ == "__main__":
    main()

