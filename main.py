import io
import os
import time
import pickle
import shutil
from pathlib import Path
from typing import List, Tuple

import streamlit as st
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from docx import Document as DocxDocument
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

# LangChain imports
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA

# LLM options
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
from langchain_huggingface import HuggingFaceEndpoint
from langchain.llms import HuggingFacePipeline

# Config & Constants
load_dotenv()

APP_TITLE = "RAG CV Q&A (Streamlit + FAISS + Hugging Face)"
STORAGE_DIR = Path("storage")
INDEX_DIR = STORAGE_DIR / "faiss_index"
META_PATH = STORAGE_DIR / "docs_metadata.pkl"

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LOCAL_LLM_MODEL = "google/flan-t5-base"  # CPU-friendly
DEFAULT_ENDPOINT_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"  # requires HF endpoint token

# -------------------------
# Utilities: Document Loading
# -------------------------

def _read_pdf(file: io.BytesIO) -> str:
    reader = PdfReader(file)
    texts = []
    for page in reader.pages:
        try:
            texts.append(page.extract_text() or "")
        except Exception:
            pass
    return "\n".join(texts)

def _read_docx(file: io.BytesIO) -> str:
    doc = DocxDocument(file)
    return "\n".join([p.text for p in doc.paragraphs])

def _read_txt(file: io.BytesIO) -> str:
    return file.read().decode("utf-8", errors="ignore")

def load_files(files: List[Tuple[str, io.BytesIO]]) -> List[Tuple[str, str]]:
    data = []
    for name, f in files:
        suffix = Path(name).suffix.lower()
        try:
            if suffix == ".pdf":
                text = _read_pdf(f)
            elif suffix in (".docx",):
                text = _read_docx(f)
            elif suffix in (".txt", ".md"):
                text = _read_txt(f)
            else:
                st.warning(f"Unsupported file type for {name}; skipping.")
                continue
        except Exception as e:
            st.error(f"Failed to read {name}: {e}")
            continue
        if text and text.strip():
            data.append((name, text))
        else:
            st.warning(f"No extractable text found in {name}.")
    return data

# -------------------------
# Caching: Embeddings & Models
# -------------------------

@st.cache_resource(show_spinner=False)
def get_embedder(model_name: str = DEFAULT_EMBEDDING_MODEL):
    return HuggingFaceEmbeddings(model_name=model_name)

@st.cache_resource(show_spinner=False)
def get_local_llm(model_name: str = LOCAL_LLM_MODEL):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    gen = pipeline("text2text-generation", model=model, tokenizer=tokenizer)
    return HuggingFacePipeline(pipeline=gen)

@st.cache_resource(show_spinner=False)
def get_endpoint_llm(model_id: str = DEFAULT_ENDPOINT_MODEL, temperature: float = 0.2, max_new_tokens: int = 512):
    token = os.environ.get("HUGGINGFACE_API_KEY") or st.secrets.get("HUGGINGFACE_API_KEY", None)
    if not token:
        raise RuntimeError("HUGGINGFACE_API_KEY not set. Add it to environment or .streamlit/secrets.toml")
    return HuggingFaceEndpoint(
        repo_id=model_id,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
        huggingfacehub_api_token=token,
    )

# -------------------------
# FAISS Index Utils
# -------------------------

def chunk_documents(pairs: List[Tuple[str, str]], chunk_size=800, chunk_overlap=120):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    texts, metadatas = [], []
    for name, text in pairs:
        chunks = splitter.split_text(text)
        for i, ch in enumerate(chunks):
            texts.append(ch)
            metadatas.append({"source": name, "chunk": i})
    return texts, metadatas

def build_or_update_index(texts: List[str], metadatas: List[dict], embedder) -> FAISS:
    if not texts:
        raise ValueError("No texts provided to index.")
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)

    if INDEX_DIR.exists():
        vs = FAISS.load_local(str(INDEX_DIR), embedder, allow_dangerous_deserialization=True)
        vs.add_texts(texts, metadatas=metadatas)
    else:
        vs = FAISS.from_texts(texts, embedding=embedder, metadatas=metadatas)
    vs.save_local(str(INDEX_DIR))

    with open(META_PATH, "ab") as f:
        pickle.dump(metadatas, f)
    return vs

@st.cache_resource(show_spinner=False)
def load_index(_embedder) -> FAISS | None:
    if INDEX_DIR.exists():
        return FAISS.load_local(
            str(INDEX_DIR),
            _embedder,
            allow_dangerous_deserialization=True
        )
    return None

# -------------------------
# RAG Chain
# -------------------------

RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template=(
        "You are an assistant that answers questions using only the provided context.\n"
        "If the answer is not in the context, say you don't know.\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}\n\n"
        "Answer concisely and cite relevant document names if possible."
    ),
)

# -------------------------
# PDF Generator for Profile
# -------------------------

def create_pdf(profile):
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    c.setFont("Helvetica", 12)

    text_obj = c.beginText(40, 750)
    text_obj.textLine("Candidate Profile")
    text_obj.textLine("")
    for key, val in profile.items():
        text_obj.textLine(f"{key}: {val}")
    c.drawText(text_obj)
    c.save()
    buffer.seek(0)
    return buffer

# -------------------------
# Main Streamlit App
# -------------------------

def main():
    st.set_page_config(page_title=APP_TITLE, page_icon="📄", layout="wide")
    st.title(APP_TITLE)
    st.caption("Upload PDF/DOCX/TXT, build a FAISS index, ask questions, and manage your CV profile.")

    # Sidebar Profile Input
    with st.sidebar:
        st.header("Candidate Profile")
        profile = {
            "Name": st.text_input("Full Name", "Alexander Aronowitz"),
            "Summary": st.text_area("Summary", "Marketing Specialist with strong expertise in digital campaigns and brand strategy."),
            "Education": st.text_area("Education", "Bachelor of Business Administration, Wardiere University (2005–2009)"),
            "Experience": st.text_area("Experience", "10+ years in marketing roles across industries, specializing in social media and SEO."),
            "Contact": st.text_area("Contact", "alexander.aronowitz@email.com | +1-234-567-8901"),
            "Skills": st.text_area("Skills", "Digital Marketing, SEO, PPC, Branding, Communication"),
            "Languages": st.text_area("Languages", "English, Spanish"),
    }

        st.markdown(
            f"""
            **Name:**  
            {profile['Name']}  

            **Summary:**  
            {profile['Summary']}  

            **Education:**  
            {profile['Education']}  

            **Experience:**  
            {profile['Experience']}  

            **Contact:**  
            {profile['Contact']}  

            **Skills:**  
            {profile['Skills']}  

            **Languages:**  
            {profile['Languages']}  
            """,
            unsafe_allow_html=True
    )
        st.header("Settings")
        emb_model_name = st.text_input("Embedding Model", value=DEFAULT_EMBEDDING_MODEL)
        llm_choice = st.radio("LLM Backend", ["Local (FLAN-T5)", "HuggingFace Endpoint"], index=0)
        endpoint_model_id = st.text_input("HF Endpoint Model (if used)", value=DEFAULT_ENDPOINT_MODEL)
        temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)
        max_new_tokens = st.slider("Max New Tokens", 64, 2048, 512, 32)
        chunk_size = st.number_input("Chunk Size", min_value=200, max_value=2000, value=800, step=50)
        chunk_overlap = st.number_input("Chunk Overlap", min_value=0, max_value=400, value=120, step=10)
        top_k = st.slider("Top-K Chunks", 1, 10, 4)

        if st.button("Clear Saved Index", type="secondary"):
            try:
                if INDEX_DIR.exists():
                    shutil.rmtree(INDEX_DIR, ignore_errors=True)
                if META_PATH.exists():
                    META_PATH.unlink()
                st.success("Cleared stored FAISS index and metadata.")
            except Exception as e:
                st.error(f"Failed to clear: {e}")

    # Display Profile
    st.subheader("📄 Candidate Profile")
    st.markdown("\n".join([f"**{k}:** {v}" for k, v in profile.items()]))

    # PDF Download
    pdf_buffer = create_pdf(profile)
    st.download_button(
        label="📥 Download Candidate Profile as PDF",
        data=pdf_buffer,
        file_name=f"{profile['Name'].replace(' ', '_')}_Profile.pdf",
        mime="application/pdf"
    )

    # Load embedder & index
    with st.spinner("Loading embedding model..."):
        embedder = get_embedder(emb_model_name)

    # Upload & Index
    st.subheader("1) Upload and Index Documents")
    files = st.file_uploader("Upload PDF/DOCX/TXT files", type=["pdf", "docx", "txt", "md"], accept_multiple_files=True)
    if st.button("Build / Update Index", type="primary"):
        if files:
            loaded = [(f.name, io.BytesIO(f.getvalue())) for f in files]
            pairs = load_files(loaded)
            texts, metas = chunk_documents(pairs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

            if not texts:
                st.warning("No text to index.")
            else:
                with st.spinner("Embedding and indexing documents..."):
                    t0 = time.time()
                    build_or_update_index(texts, metas, embedder)
                    dt = time.time() - t0
                st.cache_data.clear()
                st.cache_resource.clear()
                st.session_state.vs = load_index(embedder)
                st.success(f"Indexed {len(texts)} chunks in {dt:.1f}s. Index saved to {INDEX_DIR}.")
                st.rerun()
        else:
            st.warning("Please upload at least one file.")

    # Q&A
    st.subheader("2) Ask Questions")
    vs = st.session_state.get("vs")
    if not vs or len(vs.index_to_docstore_id) == 0:
        st.warning("Index exists but is empty. Please upload and build documents.")
        return

    question = st.text_input("Enter your question about the uploaded documents")
    if st.button("Get Answer", type="primary") and question.strip():
        retriever = vs.as_retriever(search_kwargs={"k": top_k})
        try:
            if llm_choice == "HuggingFace Endpoint":
                llm = get_endpoint_llm(endpoint_model_id, temperature, max_new_tokens)
            else:
                llm = get_local_llm(LOCAL_LLM_MODEL)

            chain = RetrievalQA.from_chain_type(
                llm=llm,
                chain_type="stuff",
                retriever=retriever,
                chain_type_kwargs={"prompt": RAG_PROMPT},
                return_source_documents=True,
            )

            with st.spinner("Thinking..."):
                result = chain({"query": question})

            st.markdown("### Answer")
            st.write(result.get("result", "(No answer)"))

            sources = result.get("source_documents", [])
            if sources:
                st.markdown("### Sources")
                for i, doc in enumerate(sources, 1):
                    meta = doc.metadata or {}
                    src = meta.get("source", "(unknown)")
                    ch = meta.get("chunk", "?")
                    st.markdown(f"**{i}. {src}** — chunk {ch}")
                    with st.expander("Show snippet"):
                        st.write(doc.page_content)
        except Exception as e:
            st.error(f"Q&A failed: {e}")

    st.markdown("---")
    st.caption("Tip: Ask specific CV-related questions like 'What experience do I have with Python?' or 'Summarize my education.'")

if __name__ == "__main__":
    main()
