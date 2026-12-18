import os
from pypdf import PdfReader
import chromadb
from sentence_transformers import SentenceTransformer

PDF_PATH = "class_handbook.pdf"
CHROMA_DIR = "handbook_chroma_pdf"
COLLECTION_NAME = "handbook_pdf"
MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_SIZE = 100
OVERLAP = 20


def chunk_words(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]:
    """Split text into overlapping word-based chunks."""
    words = text.split()
    if not words:
        return []
    stride = chunk_size - overlap
    chunks = []
    start = 0
    while start < len(words):
        chunks.append(" ".join(words[start : start + chunk_size]))
        if start + chunk_size >= len(words):
            break
        start += stride
    return chunks


def ingest_pdf(pdf_path: str = PDF_PATH) -> tuple[int, int]:
    """Extract text per page, chunk at 100 words (overlap 20), embed, and store in ChromaDB."""
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    reader = PdfReader(pdf_path)
    total_pages = len(reader.pages)

    ids, documents, metadatas = [], [], []
    chunk_counter = 1
    non_empty_pages = 0

    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            # Skip empty pages
            continue
        non_empty_pages += 1
        for chunk in chunk_words(text, CHUNK_SIZE, OVERLAP):
            ids.append(f"pdf_chunk_{chunk_counter:03d}")
            documents.append(chunk)
            metadatas.append({"page": page_num})
            chunk_counter += 1

    print(f"Total PDF pages: {total_pages} (non-empty: {non_empty_pages})")
    print(f"Total chunks created: {len(documents)} (chunk_size={CHUNK_SIZE}, overlap={OVERLAP})")

    embed_model = SentenceTransformer(MODEL_NAME)
    embeddings = embed_model.encode(documents, normalize_embeddings=True).tolist()

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    print(f"Stored {collection.count()} chunks in ChromaDB collection '{COLLECTION_NAME}' at '{CHROMA_DIR}'.")
    return total_pages, len(documents)


if __name__ == "__main__":
    ingest_pdf()
