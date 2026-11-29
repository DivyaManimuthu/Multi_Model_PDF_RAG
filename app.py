import streamlit as st
import time

from src.pdf_loader import load_pdfs
from src.text_splitter import split_documents
from src.embeddings import get_embeddings
from src.vector_store import create_vectorstore
from src.retriever import get_relevant_documents
from src.llm import ask_ollama, ask_gemini
import google.generativeai as genai

genai.configure(
   api_key=st.secrets["GOOGLE_API_KEY"]
)
# -----------------------------------
# Page Configuration
# -----------------------------------

st.set_page_config(
    page_title="Multi-Model PDF RAG",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Multi-Model PDF RAG Assistant")
st.markdown("""
<style>

.stApp{
    background-color:#0E1117;
}

h1,h2,h3,h4,p,label,span{
    color:white;
}

div[data-testid="stSidebar"]{
    background:#1A1D24;
}

.stButton>button{
    border-radius:10px;
}

</style>
""", unsafe_allow_html=True)

st.markdown(
    """
    ### 🤖 AI-powered PDF Question Answering System

    Upload one or more PDF documents and interact with them using:
    - 🔎 Semantic Search (FAISS)
    - 🧠 Llama3 / Mistral LLMs
    - 💬 Conversational Chat Memory
    - 📄 Source Citation
    """
)
# -----------------------------------
# Session State
# -----------------------------------

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
# -----------------------------------
# Sidebar
# -----------------------------------
st.markdown(
    """
    ## 🚀 Features

    ✅ Multi PDF Upload  
    ✅ AI Chat  
    ✅ FAISS Retrieval  
    ✅ Conversation Memory  
    ✅ Source References  

    ---
    """
)

with st.sidebar:

    st.header("📄 Upload PDFs")

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    st.divider()

    selected_model = st.selectbox(
    "Choose AI Model",
    [
        "Llama3",
        "Mistral",
        "Gemini"
    ]
)
    st.divider()

    # Clear Chat
    if st.button("🗑 Clear Chat"):
     st.session_state.messages = []
     st.session_state.chat_history = []
     st.rerun()

    # Process PDFs
    if st.button("📄 Process PDFs"):

        if uploaded_files:

            with st.spinner("Loading PDFs..."):
                documents = load_pdfs(uploaded_files)

            with st.spinner("Creating Chunks..."):
                chunks = split_documents(documents)

            with st.spinner("Loading Embeddings..."):
                embeddings = get_embeddings()

            with st.spinner("Creating Vector Database..."):
                st.session_state.vectorstore = create_vectorstore(
                    chunks,
                    embeddings
                )

            st.success("✅ PDFs processed successfully!")

        else:
            st.warning("⚠️ Please upload PDF files first.")

st.divider()

# -----------------------------------
# Chat Section
# -----------------------------------

st.header("💬 Chat with your PDFs")

# Display Previous Messages
for chat in st.session_state.chat_history:
    st.write("🧑 User:")
    st.write(chat["question"])

    st.write("🤖 AI:")
    st.write(chat["answer"])

    st.divider()

# Chat Input
question = st.chat_input(
    "Ask a question from your documents..."
)

if question:

    # Save User Message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    # Check if PDFs are processed
    
    if st.session_state.vectorstore:

        with st.spinner("Searching documents..."):

            docs = get_relevant_documents(
                st.session_state.vectorstore,
                question
            )

        context = ""
        sources = []

        for doc in docs:
            context += doc.page_content + "\n"
            sources.append(doc.metadata)
        # Previous conversation memory

        conversation = ""

        for chat in st.session_state.chat_history:
            conversation += f"""
        User: {chat['question']}
        Assistant: {chat['answer']}
        """
       # Add previous conversation context
            conversation = ""

        for chat in st.session_state.chat_history:
            conversation += f"""
User: {chat['question']}
Assistant: {chat['answer']}
"""

        if selected_model == "Gemini":

            answer = ask_gemini(
                conversation + "\n\nDocument Context:\n" + context,
                question
            )

        elif selected_model == "Mistral":

            answer = ask_ollama(
                conversation + "\n\nDocument Context:\n" + context,
                question,
                "mistral"
            )

        else:

            answer = ask_ollama(
                conversation + "\n\nDocument Context:\n" + context,
                question,
                "llama3"
            )

        st.success("AI Response Generated")

        with st.chat_message("assistant"):

            placeholder = st.empty()
        full_response = ""

        for word in answer.split():
            full_response += word + " "
            placeholder.markdown(full_response + "▌")
            time.sleep(0.03)

        placeholder.markdown(full_response)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer
            }
        )

        st.session_state.chat_history.append(
            {
                "question": question,
                "answer": answer
            }
        )

        st.subheader("📚 Answer Sources")

        for i, source in enumerate(sources, start=1):

           pdf_name = source.get("source", "Unknown PDF").split("\\")[-1]
           page = source.get("page", 0) + 1

        with st.expander(f"📄 {pdf_name}"):

            st.success(f"📄 PDF : {pdf_name}")

            st.info(f"📌 Page Number : {page}")

            st.caption(
            "This answer was generated using information retrieved from this page."
    )