import os
from dotenv import load_dotenv


load_dotenv()


DATA_DIR = os.getenv("DATA_DIR", "data")
QDRANT_PATH = os.getenv("QDRANT_PATH", "qdrant_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "company_docs")

LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2:3b")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "512"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))
SIMILARITY_TOP_K = int(os.getenv("SIMILARITY_TOP_K", "3"))