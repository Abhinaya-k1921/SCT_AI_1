
"""
SkillCraft RAG Studio
Optimized Hybrid Retrieval-Augmented Generation Pipeline.

Features:
- PDF extraction and chunking
- FAISS semantic retrieval
- BM25 keyword retrieval
- Reciprocal Rank Fusion
- Cross-encoder reranking
- Groq grounded answers and citations
- Local Sentence Transformer embeddings for semantic retrieval
- Local document summaries
- Follow-up questions in the same Groq request
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any

from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings

# Load project .env even when this module is imported directly.
load_dotenv()
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


# ============================================================
# CONFIGURATION
# ============================================================

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CHAT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

TOP_K_RETRIEVE = 8
TOP_K_RERANK = 3

CHUNK_SIZE = 1600
CHUNK_OVERLAP = 100

MAX_FILES = 5
MAX_PAGES = 200
MAX_EXTRACTED_CHARS = 1_000_000


# ============================================================
# RESPONSE NORMALIZATION
# ============================================================

def content_to_text(content: Any) -> str:
    """Convert model response content into plain text."""

    if content is None:
        return ""

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts = []

        for item in content:
            if isinstance(item, str):
                parts.append(item)

            elif isinstance(item, dict):
                value = item.get("text")
                if isinstance(value, str):
                    parts.append(value)

            else:
                value = getattr(item, "text", None)
                if isinstance(value, str):
                    parts.append(value)

        return "\n".join(parts).strip()

    value = getattr(content, "text", None)

    if isinstance(value, str):
        return value.strip()

    return str(content).strip()


# ============================================================
# PDF EXTRACTION
# ============================================================

def load_pdf(file, source_name: str) -> list[Document]:
    """Extract readable text from PDF pages."""

    reader = PdfReader(file)

    if reader.is_encrypted:
        raise ValueError(
            f"{source_name} is password-protected."
        )

    if len(reader.pages) > MAX_PAGES:
        raise ValueError(
            f"{source_name} exceeds the {MAX_PAGES}-page limit."
        )

    docs = []

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""

        if not isinstance(page_text, str):
            page_text = content_to_text(page_text)

        page_text = page_text.strip()

        if page_text:
            docs.append(
                Document(
                    page_content=page_text,
                    metadata={
                        "source": source_name,
                        "page": page_number,
                    },
                )
            )

    return docs


# ============================================================
# CHUNKING
# ============================================================

def chunk_documents(docs: list[Document]) -> list[Document]:
    """Split documents while preserving page metadata."""

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    return splitter.split_documents(docs)


# ============================================================
# LOCAL SUMMARIES
# ============================================================

def create_local_summary(docs: list[Document]) -> str:
    """Create a quick extractive summary without an API request."""

    text = " ".join(
        doc.page_content for doc in docs[:3]
    )

    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return "No readable text found."

    sentences = re.split(r"(?<=[.!?])\s+", text)
    summary = " ".join(sentences[:3])

    if len(summary) > 600:
        summary = summary[:597].rsplit(" ", 1)[0] + "..."

    return summary


# ============================================================
# RECIPROCAL RANK FUSION
# ============================================================

def _doc_key(doc: Document) -> str:
    return (
        f"{doc.metadata.get('source')}::"
        f"{doc.metadata.get('page')}::"
        f"{doc.page_content[:80]}"
    )


def _rrf_merge(
    list_a: list[Document],
    list_b: list[Document],
    k: int,
    c: int = 60,
) -> list[Document]:

    scores = {}
    by_key = {}

    for ranked_list in (list_a, list_b):
        for rank, doc in enumerate(ranked_list):

            key = _doc_key(doc)

            scores[key] = (
                scores.get(key, 0.0)
                + 1.0 / (c + rank + 1)
            )

            by_key[key] = doc

    fused_keys = sorted(
        scores,
        key=scores.get,
        reverse=True,
    )

    return [by_key[key] for key in fused_keys[:k]]


# ============================================================
# HYBRID RETRIEVER
# ============================================================

class HybridRetriever:

    def __init__(
        self,
        chunks: list[Document],
        api_key: str | None = None,  # kept for compatibility with older app.py versions
    ):

        if not chunks:
            raise ValueError("No chunks available for indexing.")

        # Local Sentence Transformer embeddings avoid any Google API key/quota.
        embeddings = HuggingFaceEmbeddings(
            model_name=EMBED_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        self.vector_store = FAISS.from_documents(
            chunks,
            embeddings,
        )

        self.bm25 = BM25Retriever.from_documents(chunks)
        self.bm25.k = TOP_K_RETRIEVE
        self.k = TOP_K_RETRIEVE

    def retrieve(self, query: str) -> list[Document]:

        semantic = self.vector_store.similarity_search(
            query,
            k=self.k,
        )

        keyword = self.bm25.invoke(query)

        return _rrf_merge(
            semantic,
            keyword,
            k=self.k,
        )


# ============================================================
# LAZY CROSS-ENCODER
# ============================================================

class Reranker:
    """
    Import and load PyTorch/Sentence Transformers only
    when the first question is asked.
    """

    def __init__(self, model_name: str = RERANKER_MODEL):
        self.model_name = model_name
        self.model = None

    def _load_model(self):

        if self.model is None:
            print("Loading cross-encoder...")

            # Lazy import improves application startup.
            from sentence_transformers import CrossEncoder

            self.model = CrossEncoder(self.model_name)

            print("Cross-encoder ready.")

        return self.model

    def rerank(
        self,
        query: str,
        docs: list[Document],
        top_k: int = TOP_K_RERANK,
    ) -> list[tuple[Document, float]]:

        if not docs:
            return []

        model = self._load_model()

        pairs = [
            (query, doc.page_content)
            for doc in docs
        ]

        scores = model.predict(pairs).tolist()

        ranked = sorted(
            zip(docs, scores),
            key=lambda item: item[1],
            reverse=True,
        )

        return ranked[:top_k]


# ============================================================
# DATA CLASSES
# ============================================================

@dataclass
class Citation:
    marker: int
    source: str
    page: int
    excerpt: str
    score: float


@dataclass
class Answer:
    text: str
    citations: list[Citation]
    followups: list[str] = field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0


# ============================================================
# CITATIONS
# ============================================================

def _truncate(text: str, n: int) -> str:

    text = re.sub(r"\s+", " ", text).strip()

    if len(text) <= n:
        return text

    return text[:n - 1].rsplit(" ", 1)[0] + "…"


def _build_context(
    ranked: list[tuple[Document, float]],
) -> tuple[list[str], list[Citation]]:

    blocks = []
    citations = []

    for i, (doc, score) in enumerate(ranked, start=1):

        source = doc.metadata.get("source", "unknown")
        page = int(doc.metadata.get("page", 0))

        blocks.append(
            f"[{i}] (Source: {source}, page {page})\n"
            f"{doc.page_content}"
        )

        citations.append(
            Citation(
                marker=i,
                source=source,
                page=page,
                excerpt=_truncate(doc.page_content, 280),
                score=float(score),
            )
        )

    return blocks, citations


def _select_citations(
    answer_text: str,
    citations: list[Citation],
) -> list[Citation]:

    by_marker = {
        citation.marker: citation
        for citation in citations
    }

    selected = []
    seen = set()

    for raw_marker in re.findall(r"\[(\d+)\]", answer_text):

        marker = int(raw_marker)

        if marker in by_marker and marker not in seen:
            selected.append(by_marker[marker])
            seen.add(marker)

    return selected


# ============================================================
# FOLLOW-UP PARSING
# ============================================================

def _parse_followups(raw: Any) -> list[str]:

    raw_text = content_to_text(raw)

    lines = [
        line.strip()
        for line in raw_text.splitlines()
        if line.strip()
    ]

    cleaned = []

    for line in lines:
        line = re.sub(
            r"^[\-\*\d\.\)\s]+",
            "",
            line,
        ).strip()

        if line and len(line) < 200:
            cleaned.append(line)

    return cleaned[:3]


def _split_answer_and_followups(raw: Any) -> tuple[str, list[str]]:
    """Separate answer and follow-ups from one model response."""

    text = content_to_text(raw)

    marker = "FOLLOW_UPS:"

    if marker not in text:
        return text, []

    answer_text, followup_text = text.split(marker, 1)

    return (
        answer_text.strip(),
        _parse_followups(followup_text),
    )


# ============================================================
# ANSWER PROMPT
# ============================================================

ANSWER_PROMPT = """
You are SkillCraft RAG Studio, an accurate document question-answering assistant.

Answer the user's question using only the information in the supplied document context.

Rules:
1. Use the document context as the source of truth. Do not invent facts.
2. If the context does not contain the answer, clearly say that the uploaded
   documents do not provide enough information.
3. Answer clearly and directly. Use a short explanation or bullet points when useful.
4. Add inline citations for factual claims using the exact source markers shown
   in the context, such as [1] or [2].
5. Do not create citation numbers that are not present in the context.
6. Use conversation history only to understand references in the current question.
   Do not treat history as evidence about the document.
7. If the question asks for a calculation, calculate only from values present
   in the context and show the calculation briefly.

Conversation history:
{history}

Document context:
{context}

User question:
{question}

Write the answer now, with relevant inline citations.
"""


# ============================================================
# GROQ GENERATOR
# ============================================================

class Generator:

    def __init__(
        self,
        api_key: str | None = None,
        model: str = CHAT_MODEL,
    ):
        # Prefer an explicit key, otherwise read GROQ_API_KEY from .env.
        self.api_key = api_key or os.getenv("GROQ_API_KEY")

        if not self.api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Add it to your .env file."
            )

        self.llm = ChatGroq(
            model=model,
            api_key=self.api_key,
            temperature=0.2,
        )

    def answer(
        self,
        question: str,
        ranked: list[tuple[Document, float]],
        history: str = "",
    ) -> Answer:

        context_blocks, citations = _build_context(ranked)

        if not context_blocks:
            return Answer(
                text="I could not find relevant information in the uploaded documents.",
                citations=[],
            )

        prompt = ANSWER_PROMPT.format(
            question=question,
            context="\n\n".join(context_blocks),
            history=history or "(none)",
        )

        # Ask for follow-ups in the same request.
        prompt += """

After answering, add a separate section exactly like this:

FOLLOW_UPS:
Question one?
Question two?
Question three?

Give up to three short, distinct follow-up questions.
Do not put follow-up questions inside the answer.
"""

        response = self.llm.invoke(prompt)

        usage = getattr(response, "usage_metadata", {}) or {}

        answer_text, followups = _split_answer_and_followups(
            response.content
        )

        return Answer(
            text=answer_text,
            citations=_select_citations(
                answer_text,
                citations,
            ),
            followups=followups,
            tokens_in=usage.get("input_tokens", 0),
            tokens_out=usage.get("output_tokens", 0),
        )


# ============================================================
# MAIN PIPELINE
# ============================================================

class SkillCraftRAGStudio:

    def __init__(self, api_key: str | None = None):

        # api_key is accepted for backwards compatibility, but no Google key is used.
        groq_api_key = os.getenv("GROQ_API_KEY")
        if not groq_api_key:
            raise RuntimeError(
                "GROQ_API_KEY is required for answer generation. "
                "Add it to your .env file."
            )

        self.retriever: HybridRetriever | None = None

        self.reranker = Reranker()
        self.generator = Generator(groq_api_key)

        self.summaries: dict[str, str] = {}

        self.total_tokens_in = 0
        self.total_tokens_out = 0

        self.total_pages = 0
        self.total_chunks = 0

    def ingest(self, files) -> None:
        """Extract, summarize, chunk and index PDF documents."""

        files = list(files)

        if len(files) > MAX_FILES:
            raise ValueError(
                f"Upload at most {MAX_FILES} PDFs at a time."
            )

        all_docs = []
        total_chars = 0
        self.summaries = {}

        for name, file_obj in files:

            page_docs = load_pdf(file_obj, name)

            if not page_docs:
                continue

            all_docs.extend(page_docs)

            if len(all_docs) > MAX_PAGES:
                raise ValueError(
                    f"Uploaded PDFs exceed the {MAX_PAGES}-page limit."
                )

            total_chars += sum(
                len(doc.page_content)
                for doc in page_docs
            )

            if total_chars > MAX_EXTRACTED_CHARS:
                raise ValueError(
                    "Uploaded PDFs contain too much extracted text."
                )

            # Local summary: no Groq call.
            self.summaries[name] = create_local_summary(page_docs)

        if not all_docs:
            raise RuntimeError(
                "No readable text found in uploaded PDFs."
            )

        self.total_pages = len(all_docs)

        chunks = chunk_documents(all_docs)

        if not chunks:
            raise RuntimeError("No text chunks were generated.")

        self.total_chunks = len(chunks)

        print(
            f"Extracted {self.total_pages} pages; "
            f"created {self.total_chunks} chunks."
        )

        self.retriever = HybridRetriever(chunks)

        print("Document indexing completed.")

    def ask(
        self,
        question: str,
        history: str = "",
    ) -> Answer:

        if self.retriever is None:
            raise RuntimeError("No documents ingested yet.")

        candidates = self.retriever.retrieve(question)

        ranked = self.reranker.rerank(
            question,
            candidates,
        )

        answer = self.generator.answer(
            question,
            ranked,
            history=history,
        )

        self.total_tokens_in += answer.tokens_in
        self.total_tokens_out += answer.tokens_out

        return answer
