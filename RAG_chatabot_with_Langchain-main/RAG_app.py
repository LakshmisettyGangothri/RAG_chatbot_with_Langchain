import streamlit as st
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader, Docx2txtLoader
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.chat_models import ChatOpenAI
import os

# ---------------------
# App Config
# ---------------------
st.set_page_config(page_title="RAG chatbot", page_icon="🤖", layout="wide")
st.title("🤖 RAG chatbot")

# ---------------------
# API Keys
# ---------------------
HUGGINGFACE_API_KEY = os.getenv("HUGGINGFACE_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not HUGGINGFACE_API_KEY or not OPENAI_API_KEY:
    st.error("⚠️ Please set your HuggingFace and OpenAI API keys as environment variables.")
    st.stop()

# ---------------------
# File uploader
# ---------------------
uploaded_files = st.file_uploader(
    "Select documents",
    type=["pdf", "txt", "docx", "csv"],
    accept_multiple_files=True
)

# ---------------------
# Vectorstore Handling
# ---------------------
def load_or_create_vectorstore(files):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vs_path = "vectorstore_index"

    if files:  # Create new vectorstore
        documents = []
        for file in files:
            if file.name.endswith(".pdf"):
                loader = PyPDFLoader(file)
            elif file.name.endswith(".txt"):
                loader = TextLoader(file)
            elif file.name.endswith(".csv"):
                loader = CSVLoader(file_path=file)
            elif file.name.endswith(".docx"):
                loader = Docx2txtLoader(file)
            else:
                st.warning(f"Unsupported file type: {file.name}")
                continue

            docs = loader.load()
            documents.extend(docs)

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        texts = text_splitter.split_documents(documents)

        vectorstore = FAISS.from_documents(texts, embeddings)
        vectorstore.save_local(vs_path)
        st.success("✅ Vectorstore created and saved successfully.")
        return vectorstore

    else:  # Try to load existing vectorstore
        try:
            vectorstore = FAISS.load_local(vs_path, embeddings, allow_dangerous_deserialization=True)
            st.info("📂 Loaded existing vectorstore.")
            return vectorstore
        except FileNotFoundError as e:
            st.error(f"An error occurred: {e}")   # ✅ safe string formatting
            return None

# ---------------------
# Chatbot
# ---------------------
vectorstore = load_or_create_vectorstore(uploaded_files)

if vectorstore:
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
    qa = ConversationalRetrievalChain.from_llm(
        ChatOpenAI(temperature=0, openai_api_key=OPENAI_API_KEY),
        retriever,
        memory=memory
    )

    st.subheader("💬 Chat with your documents")
    query = st.text_input("Ask a question:")
    if query:
        response = qa({"question": query})
        st.write("**Answer:**", response["answer"])
