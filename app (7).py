import psutil
import streamlit as st

from rag import DocIndex, answer, read_file

st.set_page_config(page_title="DocuMind", page_icon="📄")
st.title("📄 DocuMind")

if "index" not in st.session_state:
    st.session_state.index = DocIndex()
    st.session_state.history = []
    st.session_state.done = set()

with st.sidebar:
    files = st.file_uploader("Upload PDF or Word files", type=["pdf", "docx"], accept_multiple_files=True)
    if st.button("Process documents") and files:
        for f in files:
            if f.name not in st.session_state.done:
                with st.spinner(f"Indexing {f.name}..."):
                    st.session_state.index.add(f.name, read_file(f, f.name))
                st.session_state.done.add(f.name)
        st.success("Documents ready")
    st.caption(f"CPU {psutil.cpu_percent()}%  |  RAM {psutil.virtual_memory().percent}%")
    if st.button("Clear chat"):
        st.session_state.history = []

for q, a in st.session_state.history:
    st.chat_message("user").write(q)
    st.chat_message("assistant").write(a)

question = st.chat_input("Ask about your documents")
if question:
    st.chat_message("user").write(question)
    if not st.session_state.done:
        reply = "Please upload and process a document first."
    else:
        with st.spinner("Thinking..."):
            text, sources = answer(st.session_state.index, question, st.session_state.history)
        reply = text
        if sources:
            reply += "\n\n**Sources:** " + ", ".join(f"{d} (p.{p})" for d, p in sources)
    st.chat_message("assistant").write(reply)
    st.session_state.history.append((question, reply))
