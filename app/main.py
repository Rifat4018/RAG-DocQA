import os

from fastapi import FastAPI, File, HTTPException, UploadFile
from dotenv import load_dotenv

from app.rag import MiniRAG
from app.schemas import QuestionInput
from app.utils import extract_text_from_docx, extract_text_from_pdf

load_dotenv()

app = FastAPI(
    title="RAG-DocQA",
    version="4.0.0",
    description="Upload PDF or Word documents and ask questions using FAISS + Ollama.",
)

rag = MiniRAG()


@app.get("/")
def home():
    return {
        "message": "RAG-DocQA API Running",
        "endpoints": [
            "/upload-file",
            "/chat",
            "/reset",
            "/health",
        ],
        "ollama_model": os.getenv("OLLAMA_MODEL", "phi3"),
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "ollama_base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        "ollama_model": os.getenv("OLLAMA_MODEL", "llama3"),
    }


@app.post("/upload-file")
async def upload_file(file: UploadFile = File(...)):
    try:
        filename = (file.filename or "").lower()

        if not (filename.endswith(".pdf") or filename.endswith(".docx")):
            raise HTTPException(
                status_code=400,
                detail="Only PDF and DOCX files are supported.",
            )

        file_bytes = await file.read()

        if filename.endswith(".pdf"):
            extracted_text = extract_text_from_pdf(file_bytes)
        else:
            extracted_text = extract_text_from_docx(file_bytes)

        if not extracted_text.strip():
            raise HTTPException(
                status_code=400,
                detail="Could not extract text from the uploaded file.",
            )

        chunks_created = rag.add_text(extracted_text)

        return {
            "message": "File uploaded and processed successfully.",
            "filename": file.filename,
            "characters_extracted": len(extracted_text),
            "chunks_created": chunks_created,
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")


@app.post("/chat")
def chat(payload: QuestionInput):
    try:
        return rag.answer_question(payload.question, payload.top_k)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chat failed: {str(e)}")


@app.post("/reset")
def reset_knowledge_base():
    rag.reset()
    return {"message": "Knowledge base reset successful."}