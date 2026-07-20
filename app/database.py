import os
import shutil
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma

DB_DIR = "./data/chroma_db"

def initialize_database():
    """Cleans up old database files to ensure a fresh index for testing."""
    if os.path.exists(DB_DIR):
        print("Cleaning up old database directory...")
        shutil.rmtree(DB_DIR)
    os.makedirs(DB_DIR, exist_ok=True)

def stream_chunks_to_database(chunks):
    """Embeds and saves a specific batch of text chunks to ChromaDB immediately,

    allowing Python to safely free up the RAM space afterward.
    """
    if not chunks:
        return
        
    embeddings = OllamaEmbeddings(
        model="nomic-embed-text",
        base_url="http://localhost:11434"
    )
    
    # This writes vectors straight to disk in chroma_db, clearing them from memory
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_DIR
    )
