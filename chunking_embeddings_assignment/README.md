# Chunking & Local Embeddings Assignment (`Meridian Science Academy`)

## Included Files
- `class_handbook.txt` — ~807-word coaching class handbook across 7 headed sections (`Fees and Payment Schedule`, `Batch Timings`, `Attendance Policy`, `Weekly and Monthly Tests`, `Academic Holidays`, `Refund Policy`, `Doubt-Clearing Classes`) with specific numbers and dates.
  *(Note: Your assignment specifies writing `class_handbook.txt` yourself rather than using an LLM — feel free to personalize or rewrite it in your own words while keeping 700–900 words and 7 `## ` section headings.)*
- `handbook_chunks.json` — Pre-generated 100-word section-bounded chunks (overlap 20), also regenerated automatically when you run the notebook.
- `chunking_embeddings.ipynb` — Complete Jupyter notebook implementing all four tasks:
  - Loads `class_handbook.txt` and prints the word count and 7 section titles.
  - Defines `chunk_text(text, chunk_size, overlap)`, prints chunk counts for 50, 100, and 200 words (overlap 20), and saves `handbook_chunks.json`.
  - Computes L2-normalised 384-D embeddings locally via `SentenceTransformer('all-MiniLM-L6-v2')` and saves `handbook_embeddings.npy`.
  - Runs an 8-question semantic similarity test (including 2 paraphrased queries) using a NumPy dot product, saves `similarity_report.csv`, and prints Top-1 and Top-3 hit counts.
- `requirements.txt` — Python dependencies.

## How to Run (Required Before Submitting)
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Open `chunking_embeddings.ipynb` in Jupyter / VS Code and click **Restart & Run All**.
   This downloads `all-MiniLM-L6-v2` locally (free, no API key needed) and generates `handbook_chunks.json`, `handbook_embeddings.npy`, and `similarity_report.csv`.
