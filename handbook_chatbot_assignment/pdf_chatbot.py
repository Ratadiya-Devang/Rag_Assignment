import json
import os
import urllib.request
import chromadb
from sentence_transformers import SentenceTransformer

CHROMA_DIR = "handbook_chroma_pdf"
COLLECTION_NAME = "handbook_pdf"
MODEL_NAME = "all-MiniLM-L6-v2"

# Backend: 'gemini' (free tier) or 'ollama' (local small model)
BACKEND = os.getenv("LLM_BACKEND", "gemini")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")

_embed_model = None
_collection = None


def _get_resources(embed_model=None):
    global _embed_model, _collection
    if embed_model is not None:
        model = embed_model
    else:
        if _embed_model is None:
            _embed_model = SentenceTransformer(MODEL_NAME)
        model = _embed_model

    if _collection is None:
        client = chromadb.PersistentClient(path=CHROMA_DIR)
        _collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    return model, _collection


def call_llm(prompt: str, temperature: float = 0.0) -> str:
    """Call Gemini free tier or local Ollama model at temperature 0. Reads API key from env only."""
    if BACKEND == "gemini":
        from google import genai
        from google.genai import types

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError("GEMINI_API_KEY environment variable is not set.")
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=temperature),
        )
        return (response.text or "").strip()

    elif BACKEND == "ollama":
        payload = json.dumps({
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature},
        }).encode("utf-8")
        req = urllib.request.Request(
            OLLAMA_URL,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data.get("response", "").strip()

    else:
        raise ValueError(f"Unsupported LLM_BACKEND: {BACKEND}")


def answer_question(question: str, k: int = 3, embed_model=None) -> tuple[str, list[int]]:
    """Retrieve top-3 chunks from 'handbook_pdf', answer ONLY from them or reply 'Not in the handbook.'."""
    model, collection = _get_resources(embed_model=embed_model)
    q_emb = model.encode(question, normalize_embeddings=True).tolist()

    results = collection.query(query_embeddings=[q_emb], n_results=k)
    docs = results["documents"][0] if results["documents"] else []
    metas = results["metadatas"][0] if results["metadatas"] else []

    context_blocks = []
    pages = set()
    for doc, meta in zip(docs, metas):
        page = meta.get("page")
        if page is not None:
            pages.add(int(page))
        context_blocks.append(f"[Page {page}] {doc}")

    context_str = "\n\n".join(context_blocks)
    prompt = (
        "You are a helpful assistant for Meridian Science Academy. "
        "Answer the user's question using ONLY the context chunks provided below. "
        "Do not use any outside knowledge or guess. "
        "If the answer is not directly contained in the context chunks, reply with EXACTLY:\n"
        "Not in the handbook.\n\n"
        f"Context:\n{context_str}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )

    answer = call_llm(prompt, temperature=0.0)
    source_pages = sorted(pages)
    return answer, source_pages


if __name__ == "__main__":
    sample_q = "What is the annual tuition fee for Class 12 students?"
    ans, pages = answer_question(sample_q)
    print(f"Q: {sample_q}\nA: {ans}\nSource pages: {pages}")
