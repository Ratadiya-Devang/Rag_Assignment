# Vector Retrieval Assignment (`Meridian Science Academy`)

## Included Files
- `vector_retrieval.ipynb` — Complete Jupyter notebook covering Tasks 1–4:
  - Loads `handbook_chunks.json` and `handbook_embeddings.npy` (auto-generates embeddings via `all-MiniLM-L6-v2` if missing).
  - **Task 3**: Builds a FAISS `IndexFlatIP` index, saves `handbook.faiss`, and queries 3 sample questions.
  - **Task 4**: Builds a persistent ChromaDB collection (`handbook` in `handbook_chroma/`), prints `collection.count()`, and queries 3 sample questions.
  - **Task 1**: Benchmarks **NumPy dot product**, **FAISS**, and **ChromaDB** on all 10 questions in `retrieval_questions.csv` and saves `retrieval_comparison.csv`.
  - **Task 2**: Implements `retrieve(question, k=3, section=None)` using ChromaDB with optional `where={'section': section}` metadata filtering, runs 3 unfiltered + 2 section-filtered queries, and saves `retrieval_samples.json`.
- `retrieval_questions.csv` — 10 handbook questions with verbatim `gold_keyword` targets and section labels.
- `handbook_chunks.json` — The 14 section-bounded chunks from the previous task.
- `class_handbook.txt` — Source handbook for reference.
- `requirements.txt` — Python dependencies.

## How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Open `vector_retrieval.ipynb` in Jupyter or VS Code and click **Restart & Run All**.
   This generates `handbook.faiss`, the `handbook_chroma/` directory, `retrieval_comparison.csv`, and `retrieval_samples.json`.
