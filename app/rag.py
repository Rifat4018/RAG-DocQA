import os
import pickle
from typing import Any, Dict, List

import faiss
import numpy as np
import requests
from sentence_transformers import SentenceTransformer


class MiniRAG:
    def __init__(self) -> None:
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.index = None
        self.chunks: List[str] = []

        self.index_path = "data/faiss.index"
        self.meta_path = "data/chunks.pkl"

        self.ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.ollama_model = os.getenv("OLLAMA_MODEL", "phi3")

        os.makedirs("data", exist_ok=True)
        self._load_if_exists()

    def _load_if_exists(self) -> None:
        if os.path.exists(self.index_path) and os.path.exists(self.meta_path):
            self.index = faiss.read_index(self.index_path)
            with open(self.meta_path, "rb") as f:
                self.chunks = pickle.load(f)

    def _save(self) -> None:
        if self.index is not None:
            faiss.write_index(self.index_path, self.index)
            with open(self.meta_path, "wb") as f:
                pickle.dump(self.chunks, f)

    def reset(self) -> None:
        self.index = None
        self.chunks = []

        if os.path.exists(self.index_path):
            os.remove(self.index_path)

        if os.path.exists(self.meta_path):
            os.remove(self.meta_path)

    def add_text(self, text: str) -> int:
        text = text.strip()
        if not text:
            return 0

        new_chunks = self._chunk_text(text)
        if not new_chunks:
            return 0

        embeddings = self.model.encode(new_chunks, convert_to_numpy=True)
        embeddings = np.array(embeddings).astype("float32")

        if self.index is None:
            dimension = embeddings.shape[1]
            self.index = faiss.IndexFlatL2(dimension)

        self.index.add(embeddings)
        self.chunks.extend(new_chunks)
        self._save()

        return len(new_chunks)

    def _chunk_text(self, text: str, chunk_size: int = 500, overlap: int = 100) -> List[str]:
        text = text.strip()
        if not text:
            return []

        chunks = []
        start = 0
        text_length = len(text)
        step = chunk_size - overlap

        if step <= 0:
            step = chunk_size

        while start < text_length:
            end = start + chunk_size
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            start += step

        return chunks

    def search(self, question: str, top_k: int = 3) -> List[Dict[str, Any]]:
        if self.index is None or not self.chunks:
            return []

        safe_top_k = min(top_k, len(self.chunks))

        query_embedding = self.model.encode([question], convert_to_numpy=True)
        query_embedding = np.array(query_embedding).astype("float32")

        distances, indices = self.index.search(query_embedding, safe_top_k)

        results = []
        for idx, dist in zip(indices[0], distances[0]):
            if 0 <= idx < len(self.chunks):
                results.append(
                    {
                        "chunk": self.chunks[idx],
                        "score": float(dist),
                    }
                )

        return results

    def _simple_fallback_answer(self, question: str, context_chunks: List[str]) -> str:
        if not context_chunks:
            return "No relevant information found in the uploaded document."

        question_lower = question.lower()
        combined = "\n".join(context_chunks)

        if "phone" in question_lower:
            for line in combined.splitlines():
                if "phone" in line.lower():
                    return line.strip()

        if "email" in question_lower:
            for line in combined.splitlines():
                if "@" in line:
                    return line.strip()

        return context_chunks[0]

    def generate_answer_with_ollama(self, question: str, context_chunks: List[str]) -> str:
        if not context_chunks:
            return "I could not find relevant context in the uploaded document."

        context_text = "\n\n".join(context_chunks)
        short_context = context_text[:1200]

        prompt = f"""
Answer the question only from the context below.
If the exact answer is missing, say: "I could not find the exact answer in the uploaded document."

Context:
{short_context}

Question:
{question}

Answer:
"""

        try:
            response = requests.post(
                f"{self.ollama_base_url}/api/generate",
                json={
                    "model": self.ollama_model,
                    "prompt": prompt,
                    "stream": False,
                },
                timeout=120,
            )

            if response.status_code != 200:
                return self._simple_fallback_answer(question, context_chunks)

            data = response.json()
            answer = data.get("response", "").strip()

            if not answer:
                return self._simple_fallback_answer(question, context_chunks)

            return answer

        except Exception:
            return self._simple_fallback_answer(question, context_chunks)

    def answer_question(self, question: str, top_k: int = 3) -> Dict[str, Any]:
        results = self.search(question, top_k=top_k)

        if not results:
            return {
                "question": question,
                "answer": "No document data found. Please upload a PDF or Word file first.",
                "context": [],
                "llm_provider": "ollama",
                "model": self.ollama_model,
            }

        context = [item["chunk"] for item in results]
        final_answer = self.generate_answer_with_ollama(question, context)

        return {
            "question": question,
            "answer": final_answer,
            "context": context,
            "llm_provider": "ollama",
            "model": self.ollama_model,
        }