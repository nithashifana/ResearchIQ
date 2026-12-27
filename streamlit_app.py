import streamlit as st
import os
from google.genai.errors import APIError
import logging

logger = logging.getLogger(__name__)

# Page configuration

st.set_page_config(
    page_title="ResearchIQ",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)
PAPERS = {
    "All papers (Auto-detect)": None,
    "P01 — Question Decomposition": "P01",
    "P02 — MS-RAG": "P02",
    "P03 — InfoGain-RAG": "P03",
    "P04 — Knowledge Selection": "P04",
    "P05 — ParetoRAG": "P05",
    "P06 — Stronger Baselines": "P06",
    "P07 — MAIN-RAG": "P07",
    "P08 — LiveRAG": "P08"
}
CLOUD_MODE = (
    os.getenv("RESEARCHIQ_CLOUD", "false").lower()
    == "true"
)

RETRIEVAL_MODES = {
    "BM25 (Recommended)": "bm25",
    "Dense Semantic Search": "dense",
    "Hybrid (Dense + BM25)": "hybrid",
    "Hybrid + Reranking": "rerank"
}

if CLOUD_MODE:
    st.caption(
        "Cloud edition: lightweight vector search. "
        "First use of advanced retrieval may take longer."
    )



# Session state

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pipeline" not in st.session_state:
    st.session_state.pipeline = None


# Lazy pipeline initialization

def get_pipeline():

    if st.session_state.pipeline is None:

        from app.orchestration.unified_pipeline import UnifiedPipeline

        st.session_state.pipeline = UnifiedPipeline()

    return st.session_state.pipeline


def render_evidence(result):

    sources = result.get("cited_sources", [])

    if not sources:
        return

    st.markdown("#### Supporting Evidence")

    st.caption(
        "[S] = Text evidence | [V] = Visual evidence"
    )

    for source in sources:

        source_id = source.get("source_id", "")
        paper_id = source.get("paper_id", "")
        page = source.get("page_number", "")

        paper_name = next(
            (
                name for name, pid in PAPERS.items()
                if pid == paper_id
            ),
            paper_id
        )

        is_visual = bool(source.get("visual_id"))

        if is_visual:

            visual_type = source.get(
                "visual_type", "visual"
            ).title()

            visual_number = source.get(
                "visual_number", ""
            )

            label = (
                f"[{source_id}] {paper_name} | "
                f"{visual_type} {visual_number} | "
                f"Page {page}"
            )

        else:

            label = (
                f"[{source_id}] {paper_name} | "
                f"Page {page}"
            )

        with st.expander(label):

            st.caption(
                f"Source: {source.get('source', '')}"
            )

            if is_visual:

                from pathlib import Path

                image_path = source.get("image_path")

                if image_path and Path(image_path).is_file():

                    st.image(
                        image_path,
                        width="stretch"
                    )

                else:

                    st.warning(
                        "Visual image is unavailable."
                    )

                st.markdown("**Figure / Table Caption**")

                st.text(source.get("caption", ""))

                if source.get("nearby_text"):

                    st.markdown("**Related Text**")

                    st.text(source["nearby_text"])

                st.caption(
                    f"Visual ID: {source['visual_id']}"
                )

                st.caption(
                    "Extraction: "
                    + source.get(
                        "extraction_method", "unknown"
                    )
                )

            else:

                st.markdown("**Retrieved Text**")

                st.text(source.get("text", ""))

                st.caption(
                    f"Chunk ID: {source.get('chunk_id', '')}"
                )

def render_metrics(result):

    st.divider()

    status = result.get("status", "unknown")

    route = result.get(
        "executed_route",
        result.get("route", "unknown")
    )

    mode = result.get("retrieval_mode") or "visual"

    latency = result.get("total_latency", 0)

    tokens = result.get("total_tokens")

    sources = result.get("sources", [])

    cited_sources = result.get("cited_sources", [])

    if status == "answered":

        st.success("Evidence-grounded response generated")

    elif status == "insufficient_evidence":

        st.warning("Insufficient research evidence")

    elif status == "citation_validation_failed":

        st.warning("Citation validation failed")

    with st.expander("Response Analytics"):

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Response Time",
            f"{latency:.2f} s"
        )

        col2.metric(
            "Total Tokens",
            tokens if tokens is not None else "N/A"
        )

        col3.metric(
            "Citations",
            len(cited_sources)
        )

        col4, col5, col6 = st.columns(3)

        col4.metric(
            "Retrieved",
            len(sources)
        )

        col5.metric(
            "Retrieval",
            mode.upper()
        )

        col6.metric(
            "Route",
            route.replace("_", " ").title()
        )

        st.caption(
            f"Model: {result.get('model') or 'Not used'}"
        )

        selected_papers = result.get(
            "selected_papers", []
        )

        st.caption(
            "Paper scope: "
            + (
                ", ".join(selected_papers)
                if selected_papers
                else "All papers"
            )
        )

        retrieval_time = result.get(
            "retrieval_latency", 0
        )

        generation_time = result.get(
            "generation_latency", 0
        )

        st.caption(
            f"Retrieval: {retrieval_time:.3f}s | "
            f"Generation: {generation_time:.3f}s"
        )


# Sidebar

with st.sidebar:

    st.title("🔬 ResearchIQ")

    st.caption("Research Intelligence Platform")

    st.divider()

    st.header("Research Settings")
    if CLOUD_MODE:
        st.caption(
            "Cloud edition: BM25 and multimodal retrieval. "
            "Advanced retrieval modes are available locally."
        )

    selected_paper = st.selectbox(
        "Select paper",
        options=list(PAPERS.keys()),
        help="Select a specific paper or enable automatic paper detection."
    )

    selected_mode = st.selectbox(
        "Retrieval strategy",
        options=list(RETRIEVAL_MODES.keys()),
        help="BM25 performed best in our diagnostic retrieval benchmark."
    )

    paper_id = PAPERS[selected_paper]
    retrieval_mode = RETRIEVAL_MODES[selected_mode]

    if retrieval_mode == "rerank":
        st.caption(
            "Reranking may increase response latency."
        )

    st.caption(
        "Visual questions automatically use visual retrieval."
    )


    st.divider()

    st.subheader("Knowledge Base")

    col1, col2 = st.columns(2)

    col1.metric("Papers", 8)
    col2.metric("Text Chunks", 586)

    st.metric("Visual Evidence", 107)

    st.divider()

    if st.button(
        "＋ New Chat",
        width="stretch"
    ):
        st.session_state.messages = []
        st.rerun()

    st.caption("ResearchIQ v1.0")


# Main interface

st.title("ResearchIQ")

st.caption(
    "Intelligent Multimodal Research Assistant"
)

st.divider()


# Welcome screen

if not st.session_state.messages:

    st.subheader("Explore. Compare. Discover.")
    st.caption(
        "Citation guide: [S1] refers to text evidence "
        "and [V1] refers to visual evidence. "
        "Expand Supporting Evidence below each answer "
        "to inspect its original research sources. "
        "Each question is processed independently."
    )
    st.markdown(
        """
        ResearchIQ helps you understand research papers
        through evidence-grounded artificial intelligence.
        """
    )

    col1, col2 = st.columns(2)

    with col1:

        st.info(
            "**Research Q&A**\n\n"
            "Ask questions about research methods "
            "and findings."
        )

        st.info(
            "**Visual Understanding**\n\n"
            "Interpret research figures, tables "
            "and diagrams."
        )

    with col2:

        st.info(
            "**Cross-Paper Comparison**\n\n"
            "Compare research methodologies "
            "across papers."
        )

        st.info(
            "**Research Gap Discovery**\n\n"
            "Explore limitations and potential "
            "future research directions."
        )


# Display conversation history
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if "result" in message:

            render_evidence(message["result"])

            render_metrics(message["result"])

# Chat input

question = st.chat_input(
    "Ask a research question...",
    max_chars=1000
)


# Process question

if question:

    question = question.strip()

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.markdown(question)

    with st.chat_message("assistant"):

        try:

            with st.spinner(
                "Analyzing research evidence..."
            ):

                pipeline = get_pipeline()

                result = pipeline.ask(
                    query=question,
                    paper_id=paper_id,
                    mode=retrieval_mode
                )

            answer = result["answer"]

            st.markdown(answer)

            render_evidence(result)

            render_metrics(result)
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "result": result
            })

        except ValueError as error:

            answer = f"Request rejected: {error}"

            st.warning(answer)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

        except APIError as error:

            code = getattr(error, "code", None)
            logger.warning(
                "Gemini API request failed. Code: %s",
                code
            )

            if code == 429:

                answer = (
                    "API usage limit reached. "
                    "Please try again after your "
                    "quota becomes available."
                )

            elif code in {500, 502, 503, 504}:

                answer = (
                    "The AI service is temporarily "
                    "unavailable. Please try again."
                )

            else:

                answer = "The AI service returned an error."

            st.error(answer)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

        except Exception as error:
            logger.error(
                "ResearchIQ request failed: %s",
                type(error).__name__
            )

            answer = (
                "ResearchIQ encountered an unexpected "
                "error while processing your request."
            )

            st.error(answer)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })
