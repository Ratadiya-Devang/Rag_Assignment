# Handbook PDF RAG Chatbot (`Meridian Science Academy`)

## Included Files
- `class_handbook.txt` — Source student handbook text.
- `class_handbook.pdf` — Multi-page PDF exported from the handbook text (ready for `ingest_pdf.py`).
- `ingest_pdf.py` — Extracts text page-by-page using `pypdf` (skipping empty pages), chunks at 100 words with overlap 20, embeds with `all-MiniLM-L6-v2`, stores in persistent ChromaDB collection `handbook_pdf` with `page` metadata, and prints page and chunk counts.
- `pdf_chatbot.py` — Implements `answer_question(question)` querying the top-3 chunks from `handbook_pdf`, calling Gemini free tier (`GEMINI_API_KEY` from env) or local Ollama at `temperature=0`, replying `Not in the handbook.` when unsupported, and returning `(answer, source_pages)`.
- `chatbot_questions.csv` — 10 test questions (7 answerable with `expected_keyword`, 3 unanswerable).
- `eval_chatbot.py` — Runs all 10 questions through `answer_question`, saves `chatbot_outputs.csv`, and prints scores for both groups.
- `handbook_chatbot_app.py` — Streamlit chat app using `st.chat_input`, `st.chat_message`, `st.session_state`, `@st.cache_resource`, displaying source pages, and appending every Q&A to `chat_log.csv`.
- `requirements.txt` — Python dependencies.

## Quickstart
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Set your API key (for Gemini free tier — never hardcode it):
   ```bash
   export GEMINI_API_KEY="your_api_key_here"
   ```
   *(Or set `LLM_BACKEND=ollama` to use a local Ollama model such as `llama3.2:3b`.)*
3. Ingest the PDF into ChromaDB:
   ```bash
   python ingest_pdf.py
   ```
4. Evaluate the 10 benchmark questions:
   ```bash
   python eval_chatbot.py
   ```
5. Launch the Streamlit app and ask your 3 hardest questions to generate `chat_log.csv`:
   ```bash
   streamlit run handbook_chatbot_app.py
   ```
