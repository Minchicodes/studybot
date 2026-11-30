#STREAMLIT INTERFACE

import streamlit as st

from pathlib import Path

from src.indexing.index_manager import (
    DEFAULT_MANIFEST_PATH,
    load_active_corpus_chunks,
)

from src.indexing.manifest_store import load_manifest

from src.retrieval.bm25_retriever import build_bm25_index

from src.rag_pipeline import answer_question

from src.ui.styles import load_custom_css

from src.generation.query_router import (
    handle_conversational_query,
)

from src.generation.conversation_manager import (
    resolve_follow_up,
)


# --------------------------------------------------
# Application configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

CHUNKS_DIRECTORY = (
    PROJECT_ROOT / "data" / "processed" / "chunks"
)

st.set_page_config(
    page_title="StudyBot",
    page_icon="📚",
    layout="wide",
)

load_custom_css()


# --------------------------------------------------
# Load RAG resources
# --------------------------------------------------

@st.cache_resource(show_spinner="Loading StudyBot knowledge base...")
def load_studybot_resources():

    manifest = load_manifest(DEFAULT_MANIFEST_PATH)

    chunks = load_active_corpus_chunks(
        manifest=manifest,
        chunks_directory=CHUNKS_DIRECTORY,
    )

    if not chunks:
        raise ValueError("No active document chunks found.")

    bm25_index = build_bm25_index(chunks)

    return chunks, bm25_index


# --------------------------------------------------
# Helper functions
# --------------------------------------------------


def display_sources(sources):
    """
    Display retrieved chunks with their metadata and retrieval scores.
    Supports the actual nested metadata structure returned by RAG.
    """

    if not sources:
        return

    with st.expander("View retrieved sources"):

        for index, source in enumerate(sources, start=1):

            # Metadata is nested inside the metadata dictionary.
            metadata = source.get("metadata", {})

            document_name = metadata.get(
                "document_name",
                "Unknown document",
            )

            page_number = metadata.get(
                "page_number",
                "Unknown",
            )

            content = source.get(
                "content",
                "No content available.",
            )

            st.markdown(
                f"**{index}. {document_name}**"
            )

            st.caption(f"Page {page_number}")

            if source.get("rrf_score") is not None:
                st.caption(
                    f"RRF score: {source['rrf_score']:.4f}"
                )

            if source.get("reranker_score") is not None:
                st.caption(
                    f"Reranker score: {source['reranker_score']:.4f}"
                )

            st.write(content)

            st.divider()



# --------------------------------------------------
# Application state
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_query" not in st.session_state:
    st.session_state.pending_query = None


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

st.sidebar.title("📚 StudyBot")

st.sidebar.caption(
    "Your personal AI-powered learning assistant"
)

if st.sidebar.button(
    "New conversation",
    use_container_width=True,
):
    st.session_state.messages = []
    st.session_state.pending_query = None
    st.rerun()

st.sidebar.divider()

st.sidebar.subheader("Knowledge Base")

try:

    chunks, bm25_index = load_studybot_resources()

    st.sidebar.metric(
        "Indexed chunks",
        f"{len(chunks):,}",
    )

    document_names = sorted(
        {chunk.document_name for chunk in chunks}
    )

    st.sidebar.metric(
        "Active documents",
        len(document_names),
    )

    with st.sidebar.expander("View documents"):

        for document_name in document_names:
            st.write(f"📄 {document_name}")

except Exception as exc:

    st.error(
        f"Unable to load StudyBot resources: {exc}"
    )

    st.stop()


# --------------------------------------------------
# Main chat interface
# --------------------------------------------------

st.title("📚 StudyBot")

st.markdown(
    """
    Learn smarter. Ask questions. Explore your textbooks.

    Your personal AI study assistant, powered by hybrid retrieval
    and grounded answers from your learning materials.
    """
)


# --------------------------------------------------
# Welcome screen and suggested questions
# --------------------------------------------------

if not st.session_state.messages:

    st.markdown(
        "### What would you like to learn today?"
    )

    col1, col2 = st.columns(2)

    with col1:

        if st.button(
            "📊 Explain a statistical concept",
            use_container_width=True,
        ):

            st.session_state.pending_query = (
                "Explain the concept of entropy with an example."
            )

            st.rerun()

    with col2:

        if st.button(
            "🗄️ Explore database systems",
            use_container_width=True,
        ):

            st.session_state.pending_query = (
                "Explain database normalization and its purpose."
            )

            st.rerun()


# --------------------------------------------------
# Display conversation history
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            display_sources(
                message.get("sources", [])
            )


# --------------------------------------------------
# Handle user questions
# --------------------------------------------------


# --------------------------------------------------
# Handle user questions
# --------------------------------------------------

query = st.session_state.pop("pending_query", None)

if query is None:
    query = st.chat_input(
        "Ask a question about your study material..."
    )

if query:

    # Step 1: Check conversational intent.
    conversational_response = handle_conversational_query(query)

    # Step 2: Save and display original user message.
    st.session_state.messages.append({
        "role": "user",
        "content": query,
    })

    with st.chat_message("user"):
        st.markdown(query)

    # Step 3: Handle greetings, thanks, and help locally.
    if conversational_response is not None:

        with st.chat_message("assistant"):
            st.markdown(conversational_response)

        st.session_state.messages.append({
            "role": "assistant",
            "content": conversational_response,
            "sources": [],
        })

    # Step 4: Handle substantive questions.
    else:

        # Get conversation history BEFORE the current question.
        previous_messages = st.session_state.messages[:-1]

        # Resolve the current question using conversation context.
        try:
            resolution = resolve_follow_up(
                query=query,
                messages=previous_messages,
            )

            # Define both variables here.
            resolved_query = resolution["resolved_query"]
            is_follow_up = resolution["is_follow_up"]

        except Exception as exc:
            st.warning(
                f"Follow-up resolution failed. Using original question: {exc}"
            )

            resolved_query = query
            is_follow_up = False

        # Step 5: Execute RAG using the resolved query.
        with st.chat_message("assistant"):

            try:
                with st.spinner("Thinking..."):

                    result = answer_question(
                        query=resolved_query,
                        chunks=chunks,
                        bm25_index=bm25_index,
                    )

                answer = result["answer"]
                sources = result.get("retrieved_chunks", [])

                st.markdown(answer)

                if is_follow_up:
                    with st.expander("Resolved follow-up query"):
                        st.write(resolved_query)

                # Save the successful answer and sources.
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                })

                # Display sources separately.
                display_sources(sources)

            except Exception as exc:

                error_message = (
                    "I encountered an error while generating your answer. "
                    "Please try again."
                )

                st.error(error_message)
                st.exception(exc)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message,
                    "sources": [],
                })


