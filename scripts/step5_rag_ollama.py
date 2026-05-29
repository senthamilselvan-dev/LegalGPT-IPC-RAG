import streamlit as st
import faiss
import pickle
import numpy as np
import re
from sentence_transformers import SentenceTransformer
import ollama

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(page_title="IPC LegalGPT (Ollama RAG)", layout="wide")
st.title("⚖️ IPC LegalGPT")
st.caption("Local LLaMA-powered Legal Assistant")

# -----------------------------
# LOAD EMBEDDINGS + FAISS
# -----------------------------
@st.cache_resource
def load_all():
    model = SentenceTransformer("all-MiniLM-L6-v2")
    index = faiss.read_index("../data/faiss_index.bin")
    with open("../data/faiss_metadata.pkl", "rb") as f:
        metadata = pickle.load(f)
    return model, index, metadata

model, index, metadata = load_all()

# -----------------------------
# SESSION STATE INIT
# -----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "suggested_questions" not in st.session_state:
    st.session_state.suggested_questions = []

if "pending_query" not in st.session_state:
    st.session_state.pending_query = None

# -----------------------------
# HELPER: RAG RETRIEVAL
# -----------------------------
def retrieve_context(query_text):
    query_vector = model.encode([query_text]).astype("float32")
    D, I = index.search(query_vector, k=3)
    context = ""
    for idx in I[0]:
        section = metadata[idx]
        section_no = section.get("section_number", "N/A")
        text = section.get("chunk_text", "")
        context += f"IPC Section {section_no}:\n{text}\n\n"
    return context

# -----------------------------
# HELPER: FULL DETAILED ANSWER
# -----------------------------
def get_full_answer(query_text, context):
    response = ollama.chat(
        model="llama3",
        messages=[
            {
                "role": "system",
                "content": """
You are LegalGPT, an AI legal assistant specialized in the Indian Penal Code.

Always respond in the following structured format:

📜 Section Number:
IPC Section <number>

📌 Title:
<Title of the section>

📖 Explanation:
<Explain the legal meaning clearly>

⚖️ Punishment:
<Explain punishment>

📊 Legal Classification
Field | Information
Cognizable | Yes/No
Bailable | Yes/No
Triable By | Court authority

🧾 Example Scenario
Give a simple real-life example where this section applies.

📚 Related IPC Sections
Mention 3–4 related IPC sections with short explanation.

💡 Suggested Questions
Suggest 3–5 follow-up legal questions. List them on separate lines starting with a dash (-) or number (1.).

⚠️ Disclaimer
This information is for educational purposes and should not replace professional legal advice.

Rules:
- Use only the provided IPC context.
- Do not greet the user.
- Provide clear and structured legal information.
"""
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion:\n{query_text}"
            }
        ],
        options={"temperature": 0.2, "num_predict": 700}
    )
    return response["message"]["content"]

# -----------------------------
# HELPER: SHORT FOCUSED ANSWER
# -----------------------------
def get_short_answer(query_text, context):
    response = ollama.chat(
        model="llama3",
        messages=[
            {
                "role": "system",
                "content": """
You are LegalGPT, an AI legal assistant specialized in the Indian Penal Code.

For this follow-up question, give a SHORT and FOCUSED answer only.
- Answer in 3–6 sentences maximum.
- Do NOT repeat full section details or the full structured format.
- Be direct and clear.
- End with one brief disclaimer line.
"""
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nFollow-up Question:\n{query_text}"
            }
        ],
        options={"temperature": 0.2, "num_predict": 250}
    )
    return response["message"]["content"]

# -----------------------------
# HELPER: PARSE SUGGESTED QUESTIONS
# -----------------------------
def parse_suggested_questions(answer_text):
    questions = []
    # Find the Suggested Questions section
    match = re.search(r"💡 Suggested Questions(.*?)(?=⚠️|$)", answer_text, re.DOTALL)
    if match:
        block = match.group(1).strip()
        # Extract lines that look like questions
        for line in block.splitlines():
            line = line.strip()
            # Remove leading dash, number, or bullet
            line = re.sub(r"^[-•*\d]+[.)]\s*", "", line).strip()
            if len(line) > 10 and "?" in line:
                questions.append(line)
    return questions[:5]  # max 5

# -----------------------------
# PROCESS PENDING QUERY (from button click)
# -----------------------------
if st.session_state.pending_query:
    query = st.session_state.pending_query
    st.session_state.pending_query = None  # Clear it

    st.session_state.messages.append({"role": "user", "content": query})
    context = retrieve_context(query)
    answer = get_short_answer(query, context)
    st.session_state.messages.append({"role": "assistant", "content": answer, "short": True})
    st.session_state.suggested_questions = []  # Clear chips after follow-up
    st.rerun()

# -----------------------------
# DISPLAY CHAT HISTORY
# -----------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# -----------------------------
# SUGGESTED QUESTION BUTTONS
# -----------------------------
if st.session_state.suggested_questions:
    st.markdown("**💡 Suggested Questions – click to get a quick answer:**")
    cols = st.columns(len(st.session_state.suggested_questions))
    for i, sq in enumerate(st.session_state.suggested_questions):
        with cols[i]:
            if st.button(sq, key=f"sq_{i}"):
                st.session_state.pending_query = sq
                st.rerun()
    st.markdown("---")

# -----------------------------
# USER CHAT INPUT
# -----------------------------
query = st.chat_input("Ask a legal question...")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving IPC sections and generating answer..."):
            context = retrieve_context(query)
            answer = get_full_answer(query, context)

        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})

    # Parse and store suggested questions for button display
    suggested = parse_suggested_questions(answer)
    st.session_state.suggested_questions = suggested

    if suggested:
        st.rerun()  # Rerun to render buttons below the response
