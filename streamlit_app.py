"""Streamlit UI for Agentic RAG System (Dynamic Ingestion Version)"""

import streamlit as st
from pathlib import Path
import sys
import time

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.config.config import Config
from src.document_ingestion.document_processor import DocumentProcessor
from src.vectorstore.vectorstore import VectorStore
from src.graph_builder.graph_builder import GraphBuilder

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="🤖 RAG Search",
    page_icon="🔍",
    layout="centered"
)

st.markdown("""
    <style>
    .stButton > button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# ---------------- SESSION STATE ----------------
def init_session_state():
    if 'rag_system' not in st.session_state:
        st.session_state.rag_system = None
    if 'initialized' not in st.session_state:
        st.session_state.initialized = False
    if 'history' not in st.session_state:
        st.session_state.history = []

# ---------------- RAG INITIALIZATION ----------------
@st.cache_resource(show_spinner=False)
def initialize_rag(sources):
    try:
        llm = Config.get_llm()

        doc_processor = DocumentProcessor(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP
        )

        vector_store = VectorStore()

        # 🔥 unified ingestion
        documents = doc_processor.process(sources)

        vector_store.create_vectorstore(documents)

        graph_builder = GraphBuilder(
            retriever=vector_store.get_retriever(),
            llm=llm
        )
        graph_builder.build()

        return graph_builder, len(documents)

    except Exception as e:
        return None, str(e)

# ---------------- MAIN APP ----------------
def main():
    init_session_state()

    st.title("🔍 Agentic RAG Search")
    st.markdown("Provide data sources (URLs, files, or directory) and ask questions.")

    # -------- INPUT SECTION --------
    st.markdown("### 📂 Provide Data Sources")

    # URL input
    url_input = st.text_area(
        "Enter URLs (one per line)",
        placeholder="https://example.com\nhttps://another.com"
    )

    # File upload
    uploaded_files = st.file_uploader(
        "Upload files (PDF, TXT, DOCX)",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True
    )

    # Directory input
    dir_input = st.text_input(
        "Optional: Enter local directory path",
        placeholder="data/"
    )

    # -------- BUILD SOURCES --------
    sources = []

    # URLs
    if url_input:
        urls = [u.strip() for u in url_input.split("\n") if u.strip()]
        sources.extend(urls)

    # Files → temp storage
    temp_dir = Path("temp_uploads")
    temp_dir.mkdir(exist_ok=True)

    for file in uploaded_files or []:
        file_path = temp_dir / file.name
        with open(file_path, "wb") as f:
            f.write(file.read())
        sources.append(str(file_path))

    # Directory
    if dir_input:
        path = Path(dir_input)
        if path.exists():
            sources.append(str(path))
        else:
            st.warning("⚠️ Directory path does not exist")

    # -------- INIT BUTTON --------
    if st.button("🚀 Process & Build Index"):
        if not sources:
            st.warning("Please provide at least one source")
        else:
            with st.spinner("Processing documents..."):
                rag_system, info = initialize_rag(sources)

                if rag_system:
                    st.session_state.rag_system = rag_system
                    st.session_state.initialized = True
                    st.success(f"✅ System ready! Loaded {info} chunks")
                else:
                    st.error(f"❌ Initialization failed: {info}")

    # Reset button
    if st.button("🔄 Reset System"):
        st.session_state.rag_system = None
        st.session_state.initialized = False
        st.session_state.history = []
        st.rerun()

    st.markdown("---")

    # -------- SEARCH SECTION --------
    if st.session_state.initialized:

        with st.form("search_form"):
            question = st.text_input(
                "Ask a question:",
                placeholder="What would you like to know?"
            )
            submit = st.form_submit_button("🔍 Search")

        if submit and question:
            with st.spinner("Thinking..."):
                start_time = time.time()

                result = st.session_state.rag_system.run(question)

                elapsed_time = time.time() - start_time

                # Save history
                st.session_state.history.append({
                    "question": question,
                    "answer": result["answer"],
                    "time": elapsed_time
                })

                # Answer
                st.markdown("### 💡 Answer")
                st.success(result["answer"])

                # Sources
                with st.expander("📄 Source Documents"):
                    for i, doc in enumerate(result["retrieved_docs"], 1):
                        st.text_area(
                            f"Document {i}",
                            doc.page_content[:300] + "...",
                            height=100,
                            disabled=True
                        )

                st.caption(f"⏱️ Response time: {elapsed_time:.2f} sec")

    # -------- HISTORY --------
    if st.session_state.history:
        st.markdown("---")
        st.markdown("### 📜 Recent Searches")

        for item in reversed(st.session_state.history[-3:]):
            st.markdown(f"**Q:** {item['question']}")
            st.markdown(f"**A:** {item['answer'][:200]}...")
            st.caption(f"{item['time']:.2f}s")
            st.markdown("")

# ---------------- RUN ----------------
if __name__ == "__main__":
    main()