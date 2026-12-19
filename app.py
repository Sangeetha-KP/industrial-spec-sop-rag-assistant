
"""
Industrial Spec & SOP RAG Assistant

Streamlit user interface for the RAG backend.

Features:
1. Ask questions about industrial documents.
2. Generate answers using the RAG pipeline.
3. Display citation validation results.
4. Show retrieved source evidence.
5. Maintain conversation history.
"""

import streamlit as st

from src.generation.rag_pipeline import RAGPipeline


# --------------------------------------------------
# 1. Streamlit page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Industrial Spec & SOP RAG Assistant",
    page_icon="🏗️",
    layout="wide",
)


# --------------------------------------------------
# 2. Application heading
# --------------------------------------------------

st.title("🏗️ Industrial Spec & SOP RAG Assistant")

st.markdown(
    """
    Ask questions about industrial equipment specifications,
    maintenance information, and construction safety procedures.

    Answers are generated using retrieved documents and include
    source references wherever available.
    """
)

st.divider()


# --------------------------------------------------
# 3. Initialize session state
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# --------------------------------------------------
# 4. Load the RAG pipeline only once per session cache
# --------------------------------------------------

@st.cache_resource
def load_rag_pipeline():
    """
    Initialize and cache the RAG pipeline.

    Streamlit reuses this object across app reruns,
    instead of rebuilding all indexes for every question.
    """

    return RAGPipeline(top_k=5)


# --------------------------------------------------
# 5. Sidebar information
# --------------------------------------------------

with st.sidebar:

    st.header("About this assistant")

    st.write(
        """
        This application uses:

        - PDF and CSV document ingestion
        - Text chunking
        - Sentence Transformer embeddings
        - FAISS vector search
        - BM25 keyword search
        - Reciprocal Rank Fusion
        - Groq LLM
        - Citation validation
        """
    )

    st.divider()

    st.subheader("Knowledge base")

    st.write("Indexed document chunks: 343")

    st.caption(
        "The equipment specification CSV contains "
        "synthetic training examples."
    )

    st.warning(
        "Do not use this training application as the "
        "sole authority for real industrial operations."
    )

    st.divider()

    if st.button("Clear conversation", use_container_width=True):

        st.session_state.messages = []
        st.rerun()


# --------------------------------------------------
# 6. Display existing conversation
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        if message["role"] == "user":

            st.markdown(message["content"])

        else:

            # Display generated answer
            st.markdown(message["content"])

            result = message.get("result")

            if result:

                report = result["citation_report"]

                # Citation validation status
                st.markdown("### Citation validation")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Total citations",
                    report["total_citations"],
                )

                col2.metric(
                    "Valid citations",
                    len(report["valid_citations"]),
                )

                col3.metric(
                    "Invalid citations",
                    len(report["invalid_citations"]),
                )

                if report["all_valid"]:

                    st.success(
                        "All detected citations match retrieved evidence."
                    )

                elif report["total_citations"] == 0:

                    st.warning(
                        "No supported citations were detected. "
                        "Check the answer sources before relying on it."
                    )

                else:

                    st.error(
                        "One or more citations do not match retrieved evidence."
                    )

                # Show citation details
                with st.expander("View citation details"):

                    st.write("Valid citations")

                    if report["valid_citations"]:

                        for citation in report["valid_citations"]:

                            st.write(
                                f"- {citation['source']} | "
                                f"{citation['reference_type'].title()}: "
                                f"{citation['reference_number']}"
                            )

                    else:

                        st.write("No valid citations.")

                    st.write("Invalid citations")

                    if report["invalid_citations"]:

                        for citation in report["invalid_citations"]:

                            st.write(
                                f"- {citation['source']} | "
                                f"{citation['reference_type'].title()}: "
                                f"{citation['reference_number']}"
                            )

                    else:

                        st.write("No invalid citations.")

                # Show retrieved evidence
                with st.expander(
                    f"View retrieved evidence "
                    f"({len(result['retrieved_documents'])} documents)"
                ):

                    for index, document in enumerate(
                        result["retrieved_documents"],
                        start=1,
                    ):

                        metadata = document.get("metadata", {})

                        st.markdown(f"**Evidence {index}**")

                        st.write(
                            "Source:",
                            metadata.get("source", "Unknown"),
                        )

                        if metadata.get("page_number") is not None:

                            st.write(
                                "Page:",
                                metadata["page_number"],
                            )

                        if metadata.get("row_number") is not None:

                            st.write(
                                "CSV Row:",
                                metadata["row_number"],
                            )

                        st.text(
                            document.get("text", "")
                        )

                        st.divider()


# --------------------------------------------------
# 7. Accept a new user question
# --------------------------------------------------

user_question = st.chat_input(
    "Ask about equipment specifications or safety procedures..."
)


# --------------------------------------------------
# 8. Process the user question
# --------------------------------------------------

if user_question:

    # Store and display the user's question
    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_question,
        }
    )

    with st.chat_message("user"):

        st.markdown(user_question)

    # Generate assistant response
    with st.chat_message("assistant"):

        try:

            with st.spinner(
                "Searching documents and generating your answer..."
            ):

                # Load the pipeline
                pipeline = load_rag_pipeline()

                # Ask the RAG system
                result = pipeline.ask(user_question)

            # Display answer
            st.markdown(result["answer"])

            report = result["citation_report"]

            st.markdown("### Citation validation")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total citations",
                report["total_citations"],
            )

            col2.metric(
                "Valid citations",
                len(report["valid_citations"]),
            )

            col3.metric(
                "Invalid citations",
                len(report["invalid_citations"]),
            )

            if report["all_valid"]:

                st.success(
                    "All detected citations match retrieved evidence."
                )

            elif report["total_citations"] == 0:

                st.warning(
                    "No supported citations were detected."
                )

            else:

                st.error(
                    "Some citations could not be verified."
                )

            # Store answer and full result
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                    "result": result,
                }
            )

            # Show retrieved evidence
            with st.expander(
                f"View retrieved evidence "
                f"({len(result['retrieved_documents'])} documents)"
            ):

                for index, document in enumerate(
                    result["retrieved_documents"],
                    start=1,
                ):

                    metadata = document.get("metadata", {})

                    st.markdown(f"**Evidence {index}**")

                    st.write(
                        "Source:",
                        metadata.get("source", "Unknown"),
                    )

                    if metadata.get("page_number") is not None:

                        st.write(
                            "Page:",
                            metadata["page_number"],
                        )

                    if metadata.get("row_number") is not None:

                        st.write(
                            "CSV Row:",
                            metadata["row_number"],
                        )

                    st.text(document.get("text", ""))

                    st.divider()

        except Exception as error:

            error_message = (
                "Something went wrong while processing your question. "
                "Please check the terminal for the technical details."
            )

            st.error(error_message)

            print("RAG application error:", repr(error))

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": error_message,
                }
            )
