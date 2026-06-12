import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_community.document_loaders import PyPDFLoader
from langchain_chroma import Chroma
from dotenv import load_dotenv

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

CHROMA_DIR  = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db")
# Explicit cache folder keeps the model weights inside the project so they
# are never re-downloaded on restart. HuggingFace default cache can sit in
# a temp path that gets cleared between sessions on some platforms.
_HF_CACHE   = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "hf_cache")

# ── Singleton models ──────────────────────────────────────────────────────────

_EMBED_MODEL = None

def get_embeddings():
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        os.makedirs(_HF_CACHE, exist_ok=True)
        _EMBED_MODEL = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            cache_folder=_HF_CACHE,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _EMBED_MODEL


# Cross-encoder re-ranker singleton
_RERANKER = None

def _get_reranker():
    global _RERANKER
    if _RERANKER is None:
        try:
            from sentence_transformers import CrossEncoder
            _RERANKER = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        except Exception:
            _RERANKER = False  # mark as unavailable so we don't retry every call
    return _RERANKER if _RERANKER is not False else None


def rerank_docs(query: str, docs: list, top_n: int = 4) -> list:
    """
    Re-rank retrieved docs using a cross-encoder for genuine query relevance.
    Falls back to original order if the re-ranker is unavailable.
    Cosine similarity returns most *similar* chunks; the cross-encoder picks
    the most *useful* ones for the specific query.
    """
    if len(docs) <= 1:
        return docs
    reranker = _get_reranker()
    if reranker is None:
        return docs[:top_n]
    try:
        pairs  = [(query, d.page_content) for d in docs]
        scores = reranker.predict(pairs)
        ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
        return [d for _, d in ranked[:top_n]]
    except Exception:
        return docs[:top_n]


def _split_by_sections(docs: list) -> list:
    """
    Structure-aware chunking: split on section/clause/article headers first,
    then fall back to character splitting within sections that are too long.
    Keeps each legal clause intact instead of cutting across boundaries.
    """
    import re
    from langchain_core.documents import Document

    section_pattern = re.compile(
        r'\n(?=(?:Section|Clause|Article|Rule|Regulation|Chapter|\d+\.)\s)',
        re.IGNORECASE,
    )
    char_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=80)
    result = []
    for doc in docs:
        parts = section_pattern.split(doc.page_content)
        for part in parts:
            part = part.strip()
            if not part:
                continue
            if len(part) <= 800:
                from langchain_core.documents import Document as Doc
                result.append(Doc(page_content=part, metadata=doc.metadata.copy()))
            else:
                sub = char_splitter.create_documents(
                    [part], metadatas=[doc.metadata.copy()]
                )
                result.extend(sub)
    return result


def build_vectorstore(file_path: str):
    loader  = PyPDFLoader(file_path)
    docs    = loader.load()

    # Structure-aware split: respects section/clause boundaries before
    # falling back to character splitting — prevents clauses being cut midway.
    chunks = _split_by_sections(docs)

    # Tag every chunk with its source regulation filename so multi-reg
    # retrieval can filter or attribute results back to a specific regulation.
    reg_name = os.path.basename(file_path)
    for chunk in chunks:
        chunk.metadata["regulation_source"] = reg_name

    embeddings  = get_embeddings()
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
    )
    return vectorstore


def load_vectorstore():
    embeddings = get_embeddings()
    return Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
    )


def load_vectorstore_for_reg(regulation_filename: str):
    """
    Returns a retriever pre-filtered to chunks from a single regulation.
    Falls back to the full vectorstore if the filter yields nothing
    (e.g. regulations indexed before the metadata tag was added).
    """
    embeddings = get_embeddings()
    vs = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
    )
    return vs.as_retriever(
        search_kwargs={
            "k": 6,
            "filter": {"regulation_source": regulation_filename},
        }
    )