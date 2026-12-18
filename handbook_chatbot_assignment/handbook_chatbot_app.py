import csv
import os
from datetime import datetime
import streamlit as st
from sentence_transformers import SentenceTransformer
from pdf_chatbot import answer_question, MODEL_NAME

CHAT_LOG_CSV = "chat_log.csv"

st.set_page_config(page_title="Meridian Science Academy Handbook Bot", page_icon="📘")
st.title("📘 Meridian Science Academy — Handbook Chatbot")
st.caption("Answers strictly from `class_handbook.pdf` using ChromaDB + local embeddings.")


@st.cache_resource
def load_embedding_model():
    return SentenceTransformer(MODEL_NAME)


def log_interaction(question: str, answer: str, pages: list[int]):
    file_exists = os.path.exists(CHAT_LOG_CSV)
    with open(CHAT_LOG_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp", "question", "answer", "source_pages"])
        writer.writerow([
            datetime.now().isoformat(timespec="seconds"),
            question,
            answer,
            ",".join(str(p) for p in pages),
        ])


embed_model = load_embedding_model()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("pages"):
            st.caption(f"Source pages: {', '.join(str(p) for p in msg['pages'])}")

if prompt := st.chat_input("Ask a question about the student handbook..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching handbook..."):
            answer, pages = answer_question(prompt, embed_model=embed_model)
        st.markdown(answer)
        if pages:
            st.caption(f"Source pages: {', '.join(str(p) for p in pages)}")

    st.session_state.messages.append({"role": "assistant", "content": answer, "pages": pages})
    log_interaction(prompt, answer, pages)
