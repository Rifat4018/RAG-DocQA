# RAG-DocQA

RAG-DocQA is a document-based question answering system built with FastAPI, FAISS, sentence-transformers, and Ollama.

## Features
- Upload PDF files
- Upload Word (.docx) files
- Extract document text
- Chunk and embed content
- Store vectors in FAISS
- Retrieve relevant context
- Generate answers using Ollama Llama3
- Reset knowledge base

## Tech Stack
- Python
- FastAPI
- FAISS
- sentence-transformers
- Ollama
- requests
- pypdf
- python-docx

## Project Structure
```text
RAG-DocQA/
├── app/
│   ├── main.py
│   ├── rag.py
│   ├── schemas.py
│   └── utils.py
├── data/
├── requirements.txt
├── .gitignore
├── README.md
└── .env.example