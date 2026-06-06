
import os
import re
from collections import Counter

import streamlit as st
from groq import Groq

try:
    from duckduckgo_search import DDGS
except Exception:
    DDGS = None


# -----------------------------
# Groq LLM
# -----------------------------
def get_groq_client():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return None
    return Groq(api_key=api_key)


def ask_groq(messages, model="llama-3.1-8b-instant"):
    client = get_groq_client()
    if client is None:
        return (
            "Groq API key is missing. Please set GROQ_API_KEY in Command Prompt.\n\n"
            "Example:\nset GROQ_API_KEY=your_api_key_here"
        )

    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.3,
            max_tokens=700
        )
        return response.choices[0].message.content
    except Exception as e:
        return "Groq Error: " + str(e)


# -----------------------------
# Simple RAG Tool
# -----------------------------
def read_uploaded_file(uploaded_file):
    name = uploaded_file.name.lower()
    data = uploaded_file.read()

    if name.endswith(".txt"):
        return data.decode("utf-8", errors="ignore")

    # For hackathon safety, TXT is fastest and most reliable.
    return "Please upload a .txt document for this demo."


def split_chunks(text, size=450):
    words = text.split()
    chunks = []
    for i in range(0, len(words), size):
        chunks.append(" ".join(words[i:i+size]))
    return chunks


def score_chunk(query, chunk):
    query_words = re.findall(r"[a-zA-Z]+", query.lower())
    chunk_words = re.findall(r"[a-zA-Z]+", chunk.lower())
    chunk_counter = Counter(chunk_words)

    score = 0
    for word in query_words:
        if len(word) > 2:
            score += chunk_counter[word]
    return score


def rag_retrieve(query, chunks, top_k=3):
    if not chunks:
        return ""

    scored = [(score_chunk(query, c), c) for c in chunks]
    scored.sort(reverse=True, key=lambda x: x[0])

    best = [c for score, c in scored[:top_k] if score > 0]

    if not best:
        best = chunks[:1]

    return "\n\n".join(best)


# -----------------------------
# Web Search Tool
# -----------------------------
def web_search(query, max_results=4):
    if DDGS is None:
        return "DuckDuckGo Search package is not available."

    try:
        results = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                title = r.get("title", "")
                body = r.get("body", "")
                href = r.get("href", "")
                results.append(f"Title: {title}\nSnippet: {body}\nURL: {href}")

        return "\n\n".join(results) if results else "No search results found."

    except Exception as e:
        return "Web Search Error: " + str(e)


# -----------------------------
# Intelligent Router
# -----------------------------
def detect_mode(query, document_available):
    q = query.lower()

    web_keywords = [
        "latest", "current", "today", "news", "recent", "now",
        "trending", "update", "live", "2026"
    ]

    document_keywords = [
        "document", "uploaded", "according", "policy", "leave",
        "attendance", "reimbursement", "work from home", "company",
        "who approves", "how many", "from file"
    ]

    if any(word in q for word in web_keywords):
        return "Web Search Mode"

    if document_available and any(word in q for word in document_keywords):
        return "RAG Mode"

    if document_available and len(q.split()) > 4:
        return "RAG Mode"

    return "General Chat Mode"


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="SmartAssist AI", page_icon="🤖", layout="wide")

st.title("🤖 SmartAssist AI")
st.caption("Intelligent Multi-Mode Conversational AI Agent using Groq, Web Search Tool, RAG Tool and Memory")

if "messages" not in st.session_state:
    st.session_state.messages = []

if "chunks" not in st.session_state:
    st.session_state.chunks = []

with st.sidebar:
    st.header("Controls")
    st.write("Running on one port: `localhost:8501`")

    uploaded_file = st.file_uploader("Upload document for RAG", type=["txt"])

    if uploaded_file is not None:
        text = read_uploaded_file(uploaded_file)
        st.session_state.chunks = split_chunks(text)
        st.success("Document uploaded successfully.")
        st.write("Chunks created:", len(st.session_state.chunks))

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

st.subheader("Chat")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

user_query = st.chat_input("Ask your question here...")

if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})

    with st.chat_message("user"):
        st.write(user_query)

    mode = detect_mode(user_query, len(st.session_state.chunks) > 0)

    with st.chat_message("assistant"):
        st.info("Selected Tool/Mode: " + mode)

        system_prompt = {
            "role": "system",
            "content": (
                "You are SmartAssist AI. Give clear and useful answers. "
                "Use the given context when available. Keep answers concise for hackathon demo."
            )
        }

        recent_memory = st.session_state.messages[-8:]

        if mode == "General Chat Mode":
            answer = ask_groq([system_prompt] + recent_memory)
            answer += "\n\nTool used: Groq LLM"

        elif mode == "Web Search Mode":
            results = web_search(user_query)
            prompt = {
                "role": "user",
                "content": (
                    "Answer the question using these web search results.\n\n"
                    f"Question: {user_query}\n\n"
                    f"Web Search Results:\n{results}"
                )
            }
            answer = ask_groq([system_prompt, prompt])
            answer += "\n\nTool used: Web Search Tool + Groq LLM"

        elif mode == "RAG Mode":
            context = rag_retrieve(user_query, st.session_state.chunks)
            prompt = {
                "role": "user",
                "content": (
                    "Answer using the retrieved document context below.\n\n"
                    f"Question: {user_query}\n\n"
                    f"Retrieved Context:\n{context}"
                )
            }
            answer = ask_groq([system_prompt, prompt])
            answer += "\n\nTool used: RAG Retrieval Tool + Groq LLM"

        else:
            answer = "Could not detect mode."

        st.write(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
