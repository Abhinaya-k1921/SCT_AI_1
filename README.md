# SkillCraft RAG Studio

**AI Engineering Internship – SkillCraft | Task 1**

SkillCraft RAG Studio is an AI-powered Retrieval-Augmented Generation (RAG) application that enables users to upload PDF documents, ask questions, and receive context-aware answers based on document content.

The application combines semantic search, keyword-based retrieval, hybrid ranking, and Cross-Encoder reranking to improve document retrieval and answer relevance.

## Key Features

- PDF document upload and text extraction
- Document chunking with overlapping text segments
- Semantic search using FAISS
- Keyword-based retrieval using BM25
- Hybrid retrieval using Reciprocal Rank Fusion (RRF)
- Cross-Encoder reranking for improved relevance
- AI-powered question answering using Groq API
- Context-grounded responses with source citations
- Automatic document summarization
- Follow-up question suggestions
- Retrieval performance comparison

## Architecture

```text
             PDF Documents
                   |
                   v
           PDF Text Extraction
                   |
                   v
          Text Chunking & Metadata
                   |
          +--------+--------+
          |                 |
          v                 v
    Dense Retrieval     BM25 Retrieval
       (FAISS)          (Keyword Search)
          |                 |
          +--------+--------+
                   |
                   v
       Reciprocal Rank Fusion
                 (RRF)
                   |
                   v
        Cross-Encoder Reranking
                   |
                   v
          Relevant Top Chunks
                   |
                   v
          Groq LLM Inference
                   |
                   v
       Context-Aware Answer
                   |
                   v
         Source Citations
```

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Web application interface |
| Groq API | LLM inference and answer generation |
| LangChain | RAG pipeline components |
| FAISS | Vector similarity search |
| BM25 | Keyword-based retrieval |
| Sentence Transformers | Text embeddings |
| Hugging Face | Cross-Encoder reranking |
| PyPDF | PDF text extraction |

## Retrieval Pipeline

SkillCraft RAG Studio implements three retrieval approaches:

**1. BM25 Retrieval**

Uses keyword-based search to identify relevant document chunks.

**2. Dense Retrieval**

Uses semantic embeddings and FAISS similarity search to retrieve contextually relevant information.

**3. Hybrid Retrieval**

Combines BM25 and Dense Retrieval using Reciprocal Rank Fusion (RRF) to leverage both keyword matching and semantic similarity.

**4. Cross-Encoder Reranking**

Reranks retrieved candidates to prioritize the most relevant document chunks before passing them to the language model.

## Retrieval Benchmark

The following results were recorded during retrieval experiments.

| Metric | BM25 | Dense | Hybrid |
|---|---:|---:|---:|
| Precision@3 | 0.812 | 0.812 | 0.812 |
| Recall@3 | 1.000 | 1.000 | 1.000 |
| MRR | 0.812 | 1.000 | 0.812 |
| Latency | 5.69 ms | 7.76 ms | 6.98 ms |

**Observation:** Dense retrieval achieved the highest MRR, while BM25 recorded the lowest retrieval latency in this experiment.

## Project Structure

```text
SkillCraft-RAG-Studio/
│
├── assets/
├── app.py
├── pipeline.py
├── prompts.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### Requirements

- Python 3.11+
- Groq API key

### 1. Clone the Repository

```bash
git clone https://github.com/Abhinaya-k1921/SCT_AI_1.git
cd SCT_AI_1
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Environment Variables

Create a `.env` file in the project directory:

```env
GROQ_API_KEY=your_groq_api_key
```

Add your Groq API key from:

https://console.groq.com/keys

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## How It Works

1. Upload one or more PDF documents.
2. Extract text and divide it into overlapping chunks.
3. Generate embeddings and index document chunks using FAISS.
4. Retrieve relevant content using BM25 and Dense Search.
5. Combine retrieval rankings using RRF.
6. Rerank retrieved chunks using a Cross-Encoder.
7. Send relevant context to the Groq-powered language model.
8. Generate an answer with document-based source citations.

## Limitations

- Scanned PDFs requiring OCR may not be supported.
- Retrieval quality depends on document quality and chunking.
- Answers depend on the relevance of retrieved context.
- Cross-Encoder model loading may take additional time initially.
- Groq API availability and usage limits may affect answer generation.

## Learning Outcomes

Through this project, I gained practical experience in:

- Generative AI and Large Language Models
- Retrieval-Augmented Generation architecture
- Semantic and keyword-based search
- Vector databases and embeddings
- Reciprocal Rank Fusion
- Cross-Encoder reranking
- Prompt engineering
- AI application development using Streamlit

## Internship

**Organization:** SkillCraft

**Domain:** AI Engineering

**Project:** SkillCraft RAG Studio

## Author

**Abhinaya**

GitHub: https://github.com/Abhinaya-k1921

---

*Developed as part of the SkillCraft AI Engineering Internship.*