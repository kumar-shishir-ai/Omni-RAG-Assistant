import os
import shutil
import tempfile
import json
import pandas as pd
import streamlit as st
from streamlit_lottie import st_lottie
from dotenv import load_dotenv
from sqlalchemy import create_engine

import pygame
from pygame import mixer
pygame.mixer.init()

from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.documents import Document

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    CSVLoader,
    WebBaseLoader,
    JSONLoader,
    UnstructuredWordDocumentLoader,
    UnstructuredPowerPointLoader,
    GitLoader,
    YoutubeLoader,
    SQLDatabaseLoader
)

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_classic.memory import ConversationBufferMemory
from langchain_classic.chains import ConversationalRetrievalChain

# -------------------- ENV --------------------
load_dotenv()
os.environ["GIT_PYTHON_GIT_EXECUTABLE"] = r"C:\Program Files\Git\cmd\git.exe"

# -------------------- STREAMLIT CONFIG --------------------
st.set_page_config(
    page_title="OmniRAG Assistant",
    page_icon="🧠",
    layout="centered"
)

def load_lottie_file(filepath: str):
    with open(filepath, "r") as f:
        return json.load(f)

lottie_coding = load_lottie_file("Chat.json")


st.markdown("""
<style>

/* =========================
   GLOBAL BACKGROUND
========================= */
.stApp {
    background: radial-gradient(circle at top left, #0f172a, #020617 60%);
    font-family: "Inter", "Segoe UI", sans-serif;
    color: #e5e7eb;
}

/* =========================
   TITLE & HEADER
========================= */
h1 {
    text-align: center;
    font-weight: 800;
    letter-spacing: 0.5px;
    color: #f8fafc;
}

.stCaption {
    text-align: center;
    color: #94a3b8;
    font-size: 14px;
    margin-bottom: 20px;
}

/* =========================
   GLASS CONTAINERS
========================= */
.block-container {
    background: rgba(15, 23, 42, 0.45);
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border-radius: 20px;
    border: 1px solid rgba(148, 163, 184, 0.12);
    padding: 30px;
}

/* =========================
   SIDEBAR (GLASS)
========================= */
section[data-testid="stSidebar"] {
    background: rgba(2, 6, 23, 0.6);
    backdrop-filter: blur(16px);
    border-right: 1px solid rgba(148, 163, 184, 0.12);
}

/* =========================
   CHAT MESSAGES
========================= */
[data-testid="stChatMessage"] {
    border-radius: 18px;
    padding: 14px 18px;
    margin-bottom: 14px;
    max-width: 80%;
    line-height: 1.6;
    backdrop-filter: blur(14px);
}

/* User Bubble */
[data-testid="stChatMessage"][aria-label="user"] {
    background: linear-gradient(
        135deg,
        rgba(37, 99, 235, 0.9),
        rgba(29, 78, 216, 0.9)
    );
    color: white;
    margin-left: auto;
    box-shadow: 0 8px 30px rgba(37, 99, 235, 0.35);
}

/* Assistant Bubble */
[data-testid="stChatMessage"][aria-label="assistant"] {
    background: rgba(15, 23, 42, 0.55);
    border: 1px solid rgba(148, 163, 184, 0.14);
    color: #e5e7eb;
    margin-right: auto;
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.35);
}

/* =========================
   CHAT INPUT (GLASS)
========================= */
textarea {
    background: rgba(2, 6, 23, 0.6) !important;
    color: #e5e7eb !important;
    border: 1px solid rgba(148, 163, 184, 0.18) !important;
    border-radius: 16px !important;
    padding: 14px !important;
    backdrop-filter: blur(14px);
}

/* =========================
   INPUT FIELDS
========================= */
input {
    background: rgba(2, 6, 23, 0.6) !important;
    color: #e5e7eb !important;
    border: 1px solid rgba(148, 163, 184, 0.18) !important;
    border-radius: 14px !important;
    padding: 10px !important;
}

/* =========================
   BUTTONS (PREMIUM)
========================= */
button {
    background: linear-gradient(
        135deg,
        #2563eb,
        #1d4ed8
    ) !important;
    color: white !important;
    border-radius: 14px !important;
    font-weight: 600 !important;
    border: none !important;
    padding: 8px 16px !important;
    box-shadow: 0 8px 28px rgba(37, 99, 235, 0.35);
}

button:hover {
    transform: translateY(-1px);
    box-shadow: 0 12px 36px rgba(37, 99, 235, 0.45);
}

/* =========================
   FILE UPLOADER (GLASS)
========================= */
[data-testid="stFileUploader"] {
    background: rgba(2, 6, 23, 0.55);
    border: 1px dashed rgba(148, 163, 184, 0.25);
    border-radius: 16px;
    padding: 14px;
    backdrop-filter: blur(14px);
}

/* =========================
   ALERTS
========================= */
.stAlert.success {
    background: rgba(5, 46, 22, 0.6);
    border: 1px solid rgba(34, 197, 94, 0.3);
    color: #bbf7d0;
    border-radius: 14px;
}

/* =========================
   SCROLLBAR (CLEAN)
========================= */
::-webkit-scrollbar {
    width: 6px;
}

::-webkit-scrollbar-thumb {
    background: rgba(148, 163, 184, 0.35);
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)




st.title("🧠 OmniRAG Assistant")
st.caption("Chat with PDFs, CSVs, TXTs, JSONs, DOCs, PPTs, GitHub, YouTube, SQL & Websites")

# -------------------- SESSION STATE --------------------
def init_state():
    defaults = {
        "messages": [],
        "conversation": None,
        "source_id": None,
        "persist_directory": None
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

# -------------------- MODELS --------------------
@st.cache_resource
def get_chat_model():
    return ChatGoogleGenerativeAI(
        model="gemini-flash-latest",
        api_key=os.getenv("GOOGLE_API_KEY"),
        streaming=False,
        max_retries=10  # Automatically retry if we hit rate limits
    )

@st.cache_resource
def get_embeddings():
    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001"
    )

# -------------------- VECTORSTORE --------------------
def create_vectorstore(docs, persist_dir):
    embeddings = get_embeddings()
    vectordb = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=persist_dir
    )
    return vectordb

# -------------------- TEXT SPLITTER --------------------
def split_docs(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    return splitter.split_documents(docs)

# -------------------- CONVERSATION --------------------
def build_conversation(vectordb):
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True
    )

    return ConversationalRetrievalChain.from_llm(
        llm=get_chat_model(),
        retriever=vectordb.as_retriever(search_kwargs={"k": 3}),
        memory=memory,
        verbose=False
    )

# -------------------- CLEANUP --------------------
def cleanup_db():
    d = st.session_state.persist_directory
    if d and os.path.exists(d):
        shutil.rmtree(d, ignore_errors=True)

# -------------------- LOADERS --------------------
def load_pdf(file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as f:
        f.write(file.getvalue())
        path = f.name
    docs = PyPDFLoader(path).load()
    os.unlink(path)
    return docs

def load_txt(file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as f:
        f.write(file.getvalue())
        path = f.name
    docs = TextLoader(path).load()
    os.unlink(path)
    return docs

def load_csv(file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as f:
        f.write(file.getvalue())
        path = f.name
    docs = CSVLoader(file_path=path).load()
    os.unlink(path)
    return docs

def load_json(file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".json") as f:
        f.write(file.getvalue())
        path = f.name
    docs = JSONLoader(path, jq_schema=".", text_content=False).load()
    os.unlink(path)
    return docs

def load_docx(file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".docx") as f:
        f.write(file.getvalue())
        path = f.name
    docs = UnstructuredWordDocumentLoader(path).load()
    os.unlink(path)
    return docs

def load_pptx(file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pptx") as f:
        f.write(file.getvalue())
        path = f.name
    docs = UnstructuredPowerPointLoader(path).load()
    os.unlink(path)
    return docs

def load_website(url):
    return WebBaseLoader(url).load()

def load_github(repo_url):
    return GitLoader(
        repo_path="./temp_repo",
        clone_url=repo_url
    ).load()

def load_youtube(video_url):
    return YoutubeLoader.from_youtube_url(
        video_url,
        add_video_info=False
    ).load()

def load_sql(db_uri, query):
    engine = create_engine(db_uri)
    return SQLDatabaseLoader(
        engine=engine,
        query=query
    ).load()

if "prev_source_type" not in st.session_state:
    st.session_state.prev_source_type = None
# -------------------- SIDEBAR --------------------
with st.sidebar:
    st.header("📂 Data Source")

    source_type = st.selectbox(
        "Choose Loader",
        [
            "PDF", "TXT", "CSV", "JSON",
            "DOCX", "PPTX",
            "Website",
            "GitHub Repo",
            "YouTube Video",
            "SQL Database"
        ]
    )

    # 🔊 Audio map (one sound per loader)
    SOUND_MAP = {
        "PDF": "pdf_file.wav",
        "TXT": "text_file.wav",
        "CSV": "csv_file.wav",
        "JSON": "json_file.wav",
        "DOCX": "word_doc.wav",
        "PPTX": "ppt_file.wav",
        "Website": "url_link.wav",
        "GitHub Repo": "git_url.wav",
        "YouTube Video": "youtube_url.wav",
        "SQL Database":"sql_data.wav"
    }

    # 🔊 Play sound ONLY when selection changes
    if source_type != st.session_state.prev_source_type:
        sound_file = SOUND_MAP.get(source_type)
        if sound_file and os.path.exists(sound_file):
            pygame.mixer.music.load(sound_file)
            pygame.mixer.music.play()
        st.session_state.prev_source_type = source_type



    st.divider()
    if st.button("🧹 Clear Chat"):
        pygame.mixer.music.load("button.wav")
        pygame.mixer.music.play()
        st.session_state.messages = []
        st.session_state.conversation = None
        cleanup_db()
        st.rerun()
    
    st.divider()
    st.divider()
    # Add lottie animation  
    st_lottie(lottie_coding,
          width=200,
          height=200,
          loop=True,
          quality="high"
          )

# -------------------- INPUT HANDLING --------------------
docs = None
source_id = None

if source_type in ["PDF", "TXT", "CSV", "JSON", "DOCX", "PPTX"]:
    file = st.file_uploader("Upload File")
    if file:
        source_id = file.name
        if source_type == "PDF":
            docs = load_pdf(file)
        elif source_type == "TXT":
            docs = load_txt(file)
        elif source_type == "CSV":
            docs = load_csv(file)
        elif source_type == "JSON":
            docs = load_json(file)
        elif source_type == "DOCX":
            docs = load_docx(file)
        elif source_type == "PPTX":
            docs = load_pptx(file)

elif source_type == "Website":
    url = st.text_input("Enter Website URL")
    if url:
        source_id = url
        docs = load_website(url)

elif source_type == "GitHub Repo":
    repo = st.text_input("Enter GitHub Repo URL")
    if repo:
        source_id = repo
        docs = load_github(repo)

elif source_type == "YouTube Video":
    yt = st.text_input("Enter YouTube URL")
    if yt:
        source_id = yt
        docs = load_youtube(yt)

elif source_type == "SQL Database":
    db_uri = st.text_input("SQLAlchemy DB URI")
    query = st.text_area("SQL Query", "SELECT * FROM table")
    if db_uri and query:
        source_id = db_uri + query
        docs = load_sql(db_uri, query)

# -------------------- PROCESS DATA --------------------
if docs and st.session_state.source_id != source_id:
    with st.spinner("Processing data..."):
        cleanup_db()
        chunks = split_docs(docs)
        persist_dir = "db_omnirag"

        vectordb = create_vectorstore(chunks, persist_dir)
        st.session_state.conversation = build_conversation(vectordb)
        st.session_state.source_id = source_id
        st.session_state.persist_directory = persist_dir
        st.session_state.messages = []

        st.success("✅ Data indexed successfully!")

# -------------------- CHAT UI --------------------
for msg in st.session_state.messages:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.write(msg.content)

if st.session_state.conversation:
    if prompt := st.chat_input("Ask anything from your data"):
        st.session_state.messages.append(HumanMessage(content=prompt))

        with st.chat_message("user"):
            st.write(prompt)

        with st.chat_message("assistant"):
            response = st.session_state.conversation({"question": prompt})
            answer = response["answer"]
            st.write(answer)

        st.session_state.messages.append(AIMessage(content=answer))