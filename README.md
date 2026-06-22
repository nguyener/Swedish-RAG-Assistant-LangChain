# Swedish RAG Assistant with LangChain

A production-style Retrieval-Augmented Generation (RAG) application that answers questions about Swedish healthcare by retrieving relevant information from Swedish healthcare websites and generating grounded responses with OpenAI.

This project demonstrates modern LangChain RAG patterns including:

* LangChain Expression Language (LCEL)
* Hybrid Retrieval (FAISS + BM25)
* OpenAI Embeddings
* ChatOpenAI
* FAISS Vector Store
* Retriever Abstraction
* Prompt Templates
* Source Attribution

---

# Architecture

```
                     Swedish Websites
                            │
                            ▼
                     Web Page Scraper
                            │
                            ▼
                      Text Splitter
                            │
                            ▼
                  OpenAI Embeddings
                            │
                            ▼
                     FAISS Vector Store
                            │
                ┌───────────┴───────────┐
                │                       │
                ▼                       ▼
        FAISS Retriever          BM25 Retriever
                │                       │
                └───────────┬───────────┘
                            ▼
                   EnsembleRetriever
                            │
                            ▼
                     Relevant Documents
                            │
                            ▼
                 ChatPromptTemplate (LCEL)
                            │
                            ▼
                       ChatOpenAI
                            │
                            ▼
                    StrOutputParser
                            │
                            ▼
                      JSON Response
```

---

# Features

* Crawl Swedish healthcare websites
* Automatically split documents into semantic chunks
* Generate embeddings using OpenAI
* Store vectors locally using FAISS
* Hybrid retrieval using semantic and keyword search
* LCEL-based RAG pipeline
* Source attribution for every answer
* FastAPI REST API
* Swagger UI

---

# Technology Stack

| Component      | Technology                    |
| -------------- | ----------------------------- |
| LLM            | OpenAI GPT-4.1 Mini           |
| Embeddings     | OpenAI text-embedding-3-small |
| Framework      | LangChain                     |
| Vector Store   | FAISS                         |
| Keyword Search | BM25                          |
| Retriever      | EnsembleRetriever             |
| Prompt         | ChatPromptTemplate            |
| Output Parser  | StrOutputParser               |
| API            | FastAPI                       |

---

# Project Structure

```
app/
│
├── config.py
├── ingest.py
├── main.py
├── models.py
├── rag_service.py
├── scraper.py
├── text_splitter.py
├── vector_store.py
└── utils.py

data/
└── seed_urls/
```

---

# Installation

## Clone

```bash
git clone https://github.com/nguyener/Swedish-RAG-Assistant-LangChain.git

cd Swedish-RAG-Assistant-LangChain
```

---

## Create Virtual Environment

```bash
python3.11 -m venv venv

source venv/bin/activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Configuration

Create a `.env`

```text
OPENAI_API_KEY=YOUR_API_KEY

OPENAI_CHAT_MODEL=gpt-4.1-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
```

---

# Build the Vector Index

```bash
python -m app.ingest \
    --urls-file data/seed_urls/swedish_urls.txt
```

This creates

```
faiss_index/

    index.faiss

    index.pkl
```

---

# Start the Server

```bash
uvicorn app.main:app --reload
```

Swagger

```
http://localhost:8000/docs
```

---

# Example Request

```
POST /ask
```

```json
{
    "question": "How do I make an appointment?"
}
```

Example Response

```json
{
    "answer": "...",
    "sources": [
        "https://www.swedish.org/"
    ]
}
```

---

# Hybrid Retrieval

This project combines two retrieval techniques.

## FAISS

Performs semantic similarity search using dense vector embeddings.

Useful when users ask questions with wording different from the source documents.

Example

> How can I book an appointment?

matches

> Schedule a visit.

---

## BM25

Performs traditional keyword search.

Useful for

* Provider names
* Clinic names
* Medical terms
* Acronyms
* URLs

---

## EnsembleRetriever

LangChain combines both retrieval methods.

```
Question
      │
      ├──────────────► FAISS Retriever
      │
      └──────────────► BM25 Retriever
                       │
                       ▼
              EnsembleRetriever
                       │
                       ▼
               Best Matching Documents
```

This produces better retrieval quality than either method alone.

---

# LCEL Pipeline

The response generation uses LangChain Expression Language.

```python
chain = (
    prompt
    | model
    | StrOutputParser()
)
```

The retrieval flow is

```
Retriever

↓

Documents

↓

Prompt

↓

ChatOpenAI

↓

Answer
```

---

# Metadata

Each indexed document stores metadata.

```python
{
    "source": "...",
    "title": "...",
    "chunk_index": 5
}
```

Metadata is preserved by FAISS and returned alongside retrieved documents to provide source attribution.

---

# Future Improvements

* MultiQueryRetriever
* ContextualCompressionRetriever
* ParentDocumentRetriever
* Conversation Memory
* Streaming Responses
* LangSmith Tracing
* PDF Ingestion
* Image OCR
* Reranking
* Qdrant / Pinecone support
* Docker
* Kubernetes Deployment
* CI/CD Pipeline

---

# Why LangChain?

This project demonstrates several core LangChain concepts commonly used in production RAG systems.

* LCEL
* Retriever abstraction
* Prompt templates
* Hybrid retrieval
* Vector stores
* Output parsers

The retriever abstraction makes it easy to replace FAISS with Qdrant, Pinecone, Milvus, or other vector databases without changing the application logic.

---

# License

MIT
