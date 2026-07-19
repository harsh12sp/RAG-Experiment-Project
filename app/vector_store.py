from qdrant_client import QdrantClient
from llama_index.vector_stores.qdrant import QdrantVectorStore

from app.config import (
    QDRANT_PATH,
    COLLECTION_NAME,
)


def get_qdrant_client():
    
    qdrant_client = QdrantClient(
        path=QDRANT_PATH
    )

    return qdrant_client


def get_vector_store():
    
    qdrant_client = get_qdrant_client()

    vector_store = QdrantVectorStore(
        client=qdrant_client,
        collection_name=COLLECTION_NAME,
    )

    return vector_store