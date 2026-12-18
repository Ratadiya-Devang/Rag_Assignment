# Kirana Store RAG Intro Assignment (`Banyan Leaf Kirana Store`)

## Included Files
- `kirana_offers.txt` — 15 one-line fictional facts for **Banyan Leaf Kirana Store** (dated offers, prices in rupees, closing times).
- `kirana_questions.csv` — 8 test questions with one-word/one-number expected answers.
- `rag_intro.ipynb` — Complete Jupyter notebook covering Tasks 1–4:
  - **Task 1**: Plain LLM baseline (`temperature=0`, no context) -> `plain_answers.csv`
  - **Task 2**: Keyword-overlap retriever (lowercase, 20 stop words, top-2 lines, no embeddings/vector DB) -> `rag_answers.csv` + live price-change verification
  - **Task 3**: Prompt-engineering-only baseline (role, fixed format, 2 unrelated worked examples, `Not sure` rule, no document) -> `pe_answers.csv`
  - **Task 4**: Case-insensitive substring scorecard -> `rag_scorecard.csv`
- `requirements.txt` — Python dependencies (`pandas`, `google-genai`, `jupyter`).

## How to Run (Required Before Submitting)
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Configure your LLM backend:
   - **Option A — Gemini Free Tier (default):**
     ```bash
     export GEMINI_API_KEY="your_api_key_here"
     ```
     (On Windows PowerShell: `$env:GEMINI_API_KEY="your_api_key_here"`)
   - **Option B — Local Ollama (1B–4B model):**
     ```bash
     ollama pull llama3.2:3b
     ```
     In cell 1 of `rag_intro.ipynb`, set `BACKEND = "ollama"` (and optionally `OLLAMA_MODEL = "llama3.2:3b"`).
3. Open `rag_intro.ipynb` in Jupyter / VS Code and click **Restart & Run All**.
   This generates live `plain_answers.csv`, `rag_answers.csv`, `pe_answers.csv`, and `rag_scorecard.csv` files from your chosen LLM.
