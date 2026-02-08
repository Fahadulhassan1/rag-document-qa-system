# 🤖 RAG (Retrieval-Augmented Generation) System

A production-ready RAG system built with Python, LangChain, ChromaDB, and Groq LLM. This project demonstrates how to build an intelligent document question-answering system using semantic search and large language models.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Technologies Used](#technologies-used)
- [How It Works](#how-it-works)
- [Examples](#examples)
- [Contributing](#contributing)

## 🎯 Overview

This RAG system allows you to:
- Load and process documents (PDFs, text files)
- Split documents into semantic chunks
- Generate embeddings using Sentence Transformers
- Store embeddings in ChromaDB vector database
- Retrieve relevant documents based on semantic similarity
- Generate natural language answers using Groq LLM

## ✨ Features

- **Multi-Format Document Loading**: Support for PDF and text files
- **Intelligent Text Splitting**: Recursive character splitting with overlap for context preservation
- **Semantic Search**: Vector-based similarity search using sentence transformers
- **Persistent Vector Storage**: ChromaDB for efficient embedding storage and retrieval
- **LLM Integration**: Powered by Groq's fast inference API
- **Source Attribution**: Tracks similarity scores and source ranking
- **Configurable Retrieval**: Adjustable top-k results and score thresholds

## 🏗️ Architecture

```
┌─────────────┐
│  Documents  │ (PDFs, Text Files)
└──────┬──────┘
       │
       ↓
┌──────────────────┐
│  Document Loader │ (PyMuPDF, TextLoader)
└──────┬───────────┘
       │
       ↓
┌──────────────────┐
│  Text Splitter   │ (Chunk: 1000, Overlap: 200)
└──────┬───────────┘
       │
       ↓
┌──────────────────┐
│ Embedding Model  │ (all-MiniLM-L6-v2, 384-dim)
└──────┬───────────┘
       │
       ↓
┌──────────────────┐
│  Vector Store    │ (ChromaDB)
└──────┬───────────┘
       │
       ↓
┌──────────────────┐
│   Retriever      │ (Cosine Similarity)
└──────┬───────────┘
       │
       ↓
┌──────────────────┐
│      LLM         │ (Groq - Llama 3.3 70B)
└──────┬───────────┘
       │
       ↓
   [Answer]
```

## 🚀 Installation

### Prerequisites

- Python 3.9 or higher
- uv (modern Python package manager)

### Setup

1. **Clone the repository**
```bash
git clone https://github.com/fahadkhalid/rag-document-qa-system.git
cd rag-document-qa-system
```

2. **Install uv (if not already installed)**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
```

3. **Install dependencies**
```bash
uv sync
```

4. **Set up environment variables**

Create a `.env` file in the root directory:
```bash
GROK_API_KEY=your_groq_api_key_here
```

Get your free Groq API key from: [console.groq.com](https://console.groq.com)

## 💻 Usage

### Basic RAG Pipeline

```python
from embedding_manager import EmbeddingManager
from vector_store import VectorStore
from rag_retriever import RAGRetriever
from langchain_groq import ChatGroq

# Initialize components
embedding_manager = EmbeddingManager(model_name="all-MiniLM-L6-v2")
vectorstore = VectorStore(embedding_manager=embedding_manager)
retriever = RAGRetriever(vector_store=vectorstore, embedding_manager=embedding_manager)

# Load LLM
llm = ChatGroq(
    groq_api_key=os.getenv("GROK_API_KEY"),
    model_name="llama-3.3-70b-versatile",
    temperature=0.1
)

# Ask a question
answer = rag_simple("What is RAG?", retriever, llm)
print(answer)
```

### Advanced RAG with Source Attribution

```python
result = rag_complete(
    query="What are the benefits of RAG?",
    retriever=retriever,
    llm=llm,
    top_k=5,
    score_threshold=0.3
)
```

### Loading Documents

```python
from langchain_community.document_loaders import DirectoryLoader, PyMuPDFLoader

# Load PDFs
loader = DirectoryLoader(
    path="./data/pdf_files",
    glob="**/*.pdf",
    loader_cls=PyMuPDFLoader
)
docs = loader.load()

# Split documents
split_docs = split_documents(docs, chunk_size=1000, chunk_overlap=200)

# Generate and store embeddings
texts = [doc.page_content for doc in split_docs]
embeddings = embedding_manager.generate_embeddings(texts)
vectorstore.add_documents(documents=split_docs, embeddings=embeddings)
```

## 📁 Project Structure

```
RAG/
├── data/
│   ├── pdf_files/          # PDF documents
│   ├── text_files/         # Text documents
│   └── vector_store/       # ChromaDB persistent storage
├── notebook/
│   └── document.ipynb      # Jupyter notebook with examples
├── .env                    # Environment variables (create this)
├── .gitignore
├── .python-version
├── pyproject.toml          # Project dependencies
├── requirements.txt
├── README.md
└── uv.lock
```

## 🛠️ Technologies Used

| Technology | Purpose |
|------------|---------|
| **LangChain** | Document processing and LLM orchestration |
| **ChromaDB** | Vector database for embedding storage |
| **Sentence Transformers** | Text embedding generation (all-MiniLM-L6-v2) |
| **Groq** | Fast LLM inference (Llama 3.3 70B) |
| **PyMuPDF** | PDF document processing |
| **FAISS** | Optional vector similarity search |
| **Python-dotenv** | Environment variable management |

## 🔬 How It Works

### 1. Document Ingestion
- Load documents from various sources (PDF, text files)
- Extract text content and metadata

### 2. Text Chunking
- Split documents into smaller chunks (1000 characters)
- 200-character overlap to preserve context
- Hierarchical splitting: paragraphs → sentences → words

### 3. Embedding Generation
- Convert each chunk into a 384-dimensional vector
- Uses `all-MiniLM-L6-v2` model from Sentence Transformers
- Captures semantic meaning of text

### 4. Vector Storage
- Store embeddings in ChromaDB
- Persistent storage on disk
- Fast similarity search with HNSW indexing

### 5. Retrieval
- Convert user query to embedding
- Find top-k most similar document chunks
- Use cosine similarity for matching
- Filter by score threshold

### 6. Answer Generation
- Pass retrieved chunks to LLM as context
- Generate natural language answer
- Include source attribution and confidence scores

## 📊 Examples

### Example 1: Simple Q&A
```python
Q: "What is RAG?"
A: "RAG stands for Retrieval-Augmented Generation, a technique that combines 
    document retrieval with language model generation to provide accurate, 
    context-aware responses."
```

### Example 2: With Source Attribution
```python
Query: "What are the benefits of RAG?"

Retrieved Sources:
[Rank 1] Similarity: 0.823 🔥
Content: "RAG can be used for question answering, summarization..."

[Rank 2] Similarity: 0.782 🔥
Content: "RAG combines retrieval with generation for accurate outputs..."

Answer:
"Based on the sources, RAG offers several benefits:
1. Question Answering [Source 1]
2. Summarization [Source 1]
3. Context-Aware Outputs [Source 2]
..."
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📝 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- Built with [LangChain](https://www.langchain.com/)
- Powered by [Groq](https://groq.com/)
- Embeddings from [Sentence Transformers](https://www.sbert.net/)
- Vector storage by [ChromaDB](https://www.trychroma.com/)

## 📧 Contact

**Fahad Khalid**
- GitHub: [@fahadulhassan](https://github.com/fahadulhassan1)

---

⭐ If you find this project helpful, please give it a star!
# rag-document-qa-system
