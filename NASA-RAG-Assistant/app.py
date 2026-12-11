from __future__ import annotations

import os

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage

from src.rag_engine import PROJECT_ROOT, RAGEngine


load_dotenv(PROJECT_ROOT / ".env", override=False)

# Streamlit Community Cloud secrets are exposed without committing a .env file.
try:
    for secret_name in ("GROQ_API_KEY", "GOOGLE_API_KEY", "GROQ_MODEL", "GEMINI_MODEL"):
        if secret_name not in os.environ and secret_name in st.secrets:
            os.environ[secret_name] = str(st.secrets[secret_name])
except Exception:
    # st.secrets raises when no secrets file is configured locally; .env still works.
    pass

st.set_page_config(
    page_title="NASA Space Assistant",
    page_icon="🪐",
    layout="centered",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main .block-container {max-width: 980px; padding-top: 2rem; padding-bottom: 3rem;}
    [data-testid="stSidebar"] {border-right: 1px solid rgba(120, 140, 170, .18);}
    .hero {padding: 1.25rem 1.4rem; border: 1px solid rgba(100, 150, 220, .25);
           border-radius: 18px; background: linear-gradient(120deg, rgba(20,45,80,.42), rgba(20,25,45,.15));
           margin-bottom: 1.2rem;}
    .hero h1 {margin: 0 0 .35rem 0;}
    .hero p {margin: 0; opacity: .82;}
    .source-card {padding: .65rem .8rem; border: 1px solid rgba(130,145,170,.2);
                  border-radius: 10px; margin: .45rem 0;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>🪐 NASA Space Assistant</h1>
      <p>Ask about the solar system. Answers are grounded only in the local NASA knowledge files.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_engine() -> RAGEngine:
    return RAGEngine()


with st.sidebar:
    st.header("Project status")
    st.caption("Local documents → cleaning → chunking → embeddings → ChromaDB → RAG")
    st.markdown("**LLM providers**")
    groq_ready = bool(os.getenv("GROQ_API_KEY", "").strip())
    gemini_ready = bool(os.getenv("GOOGLE_API_KEY", "").strip())
    st.write(f"{'✅' if groq_ready else '⚪'} Groq primary")
    st.write(f"{'✅' if gemini_ready else '⚪'} Gemini fallback")
    st.divider()
    st.markdown("**Memory**")
    st.caption("Conversation memory is kept for this browser session only and is cleared when you reset the chat.")

try:
    with st.spinner("Loading the local knowledge base and preparing ChromaDB on first run..."):
        engine = get_engine()
except Exception as error:
    st.error("The project could not initialize. Check the setup instructions in README.md.")
    st.exception(error)
    st.stop()

with st.sidebar:
    st.metric("Local documents", engine.document_count)
    st.metric("Indexed chunks", engine.chunk_count)
    st.caption("The original Markdown files are inside the project's data/ folder.")
    if st.button("Rebuild Chroma index", use_container_width=True):
        with st.spinner("Rebuilding the vector database..."):
            try:
                engine.rebuild_index()
                st.success("Chroma index rebuilt successfully.")
                st.rerun()
            except Exception as error:
                st.error(f"Could not rebuild the index: {error}")
    if st.button("Clear chat memory", use_container_width=True):
        st.session_state.messages = []
        st.session_state.langchain_history = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "langchain_history" not in st.session_state:
    st.session_state.langchain_history = []

if not groq_ready or not gemini_ready:
    st.info(
        "Configure both API keys for the full setup: GROQ_API_KEY (primary) and "
        "GOOGLE_API_KEY (fallback). See the .env.example file and README.md."
    )

if not st.session_state.messages:
    st.markdown("#### Try one of these questions")
    example_questions = [
        "Why is Venus hotter than Mercury?",
        "What are the five officially recognized dwarf planets?",
        "What is the difference between the Kuiper Belt and the Oort Cloud?",
        "How did the solar system form?",
    ]
    for question in example_questions:
        if st.button(question, use_container_width=True):
            st.session_state.pending_question = question
            st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            if message.get("used_fallback"):
                st.caption("Fallback model used")
            if message.get("sources"):
                with st.expander(f"Sources ({len(message['sources'])})"):
                    for index, source in enumerate(message["sources"], start=1):
                        title = source.get("title", "NASA source")
                        url = source.get("url", "")
                        if url:
                            st.markdown(f"**[{index}] [{title}]({url})** — {source.get('organization', 'NASA')}")
                        else:
                            st.markdown(f"**[{index}] {title}**")
                        if source.get("excerpt"):
                            st.caption(source["excerpt"])

pending_question = st.session_state.pop("pending_question", None)
user_question = st.chat_input("Ask a question about the solar system...")
question_to_process = user_question or pending_question

if question_to_process:
    st.session_state.messages.append({"role": "user", "content": question_to_process})
    with st.chat_message("user"):
        st.markdown(question_to_process)

    with st.chat_message("assistant"):
        with st.spinner("Searching the local NASA knowledge base..."):
            result = engine.ask(question_to_process, st.session_state.langchain_history)
        st.markdown(result["answer"])
        if result.get("used_fallback"):
            st.caption("Fallback model used")
        if result.get("sources"):
            with st.expander(f"Sources ({len(result['sources'])})", expanded=True):
                for index, source in enumerate(result["sources"], start=1):
                    title = source.get("title", "NASA source")
                    url = source.get("url", "")
                    if url:
                        st.markdown(f"**[{index}] [{title}]({url})** — {source.get('organization', 'NASA')}")
                    else:
                        st.markdown(f"**[{index}] {title}**")
                    if source.get("excerpt"):
                        st.caption(source["excerpt"])

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "sources": result.get("sources", []),
            "used_fallback": result.get("used_fallback", False),
        }
    )
    st.session_state.langchain_history.extend(
        [HumanMessage(content=question_to_process), AIMessage(content=result["answer"])]
    )
    # Keep a short, bounded memory so prompts remain compact.
    st.session_state.langchain_history = st.session_state.langchain_history[-8:]
