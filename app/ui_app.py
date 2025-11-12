"""Streamlit UI for RAG profile search."""

from __future__ import annotations

import traceback
import warnings
from typing import Dict, List

warnings.filterwarnings("ignore", message=".*pyarrow.*")

import streamlit as st

from rag_search import IndexNotBuiltError, search_profiles


st.set_page_config(
    page_title="RAG Profile Search",
    page_icon="🔍",
    layout="wide",
)

st.title("🔍 RAG Profile Search")
st.caption(
    "Query applicant profiles using semantic search powered by LangChain, FAISS, and Ollama."
)


@st.cache_data(show_spinner=False)
def _search(query: str, top_k: int) -> Dict:
    """Cached search wrapper."""
    return search_profiles(query, top_k=top_k)


def render_profiles(profiles: List[Dict]) -> None:
    """Display profile cards."""
    if not profiles:
        st.info("No profiles matched this query. Try different keywords or broaden your search.")
        return

    for profile in profiles:
        with st.container():
            role = profile.get('role') or profile.get('title', '')
            st.subheader(f"{profile.get('name', 'Unknown')} — {role}")
            experience = profile.get('experience') or (f"{profile.get('experience_years', 'N/A')} years" if profile.get('experience_years') else 'N/A')
            st.write(
                f"**Location:** {profile.get('location', 'N/A')}  |  "
                f"**Experience:** {experience}"
            )
            st.write(f"**Skills:** {profile.get('skills', 'N/A')}")
            st.write(profile.get("summary", ""))
            if score := profile.get("score"):
                st.caption(f"Similarity score: {score:.3f}")
            st.divider()


def show_error(error: Exception) -> None:
    """Display error with debug details."""
    st.error(str(error))
    with st.expander("Debug details"):
        st.code("".join(traceback.format_exception(error)))


def main() -> None:
    with st.sidebar:
        st.header("Settings")
        top_k = st.slider("Number of profiles to retrieve", min_value=1, max_value=10, value=3)

    query = st.text_input(
        "Describe the candidate you are looking for:",
        placeholder="e.g. Python developer in Delhi with API experience",
    )

    if not query:
        st.info("Enter a search query to get started.")
        return

    try:
        with st.spinner("Searching profiles and summarizing matches..."):
            result = _search(query, top_k)
    except IndexNotBuiltError as exc:
        show_error(exc)
        st.stop()
    except Exception as exc:  # pylint: disable=broad-except
        show_error(exc)
        st.stop()

    st.subheader("AI Summary")
    st.write(result.get("summary", "No summary available."))

    st.subheader("Top Matching Profiles")
    render_profiles(result.get("profiles", []))


if __name__ == "__main__":
    main()

