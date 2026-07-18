import os
from dotenv import load_dotenv
from pathlib import Path
import shutil

from llama_index.core import (
    SimpleDirectoryReader,
    VectorStoreIndex,
    StorageContext,
    Settings,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
from qdrant_client import QdrantClient

load_dotenv()
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "company_docs")
QDRANT_PATH = os.getenv("QDRANT_PATH", "qdrant_db")
DATA_DIR = os.getenv("DATA_DIR", "data")

LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2:3b")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "512"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))
SIMILARITY_TOP_K = int(os.getenv("SIMILARITY_TOP_K", "3"))


def configure_llama_index():
    Settings.node_parser = SentenceSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    #768-dimensional embedding
    Settings.embed_model = OllamaEmbedding(
        model_name=EMBEDDING_MODEL  , 
        base_url=OLLAMA_BASE_URL,
    )

    Settings.llm = Ollama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        request_timeout=180.0,
    )


def get_vector_store():
    qdrant_client = QdrantClient(
        path=QDRANT_PATH
    )

    vector_store = QdrantVectorStore(
        client=qdrant_client,
        collection_name=COLLECTION_NAME,
    )

    return vector_store


def build_index():
    configure_llama_index()

    print("\nLoading documents...")
    qdrant_path = Path(QDRANT_PATH)
    if qdrant_path.exists():
        print(f"\nDeleting existing Qdrant DB: {QDRANT_PATH}")
        shutil.rmtree(qdrant_path)
        print("Existing Qdrant DB deleted.")
    # it will load all the documents from the data directory and store them in Qdrant
    # then it will create a vector index from the documents
    # loaded_documents will be a list of Document objects
    #document objects contain the text and metadata of the documents
    loaded_documents = SimpleDirectoryReader(
        input_dir=DATA_DIR
    ).load_data()

    print(f"Documents loaded: {len(loaded_documents)}")

    vector_store = get_vector_store()

    storage_context = StorageContext.from_defaults(
        vector_store=vector_store
    )

    print("Creating vector index...")
    # contains the searchable RAG structure connected to Qdrant. I am comparing with entity framework, where the index is like the DbContext and the vector store is like the database. The index is the interface to the database.
    knowledge_base  = VectorStoreIndex.from_documents(
        documents=loaded_documents,
        storage_context=storage_context,
    )

    print("Index created successfully.")
    print("Documents are now stored in Qdrant.")

    return knowledge_base


def load_existing_index():
    configure_llama_index()

    if not Path(QDRANT_PATH).exists():
        raise FileNotFoundError(
            "Qdrant database not found. Run option 1 first."
        )

    vector_store = get_vector_store()

    knowledge_base = VectorStoreIndex.from_vector_store(
        vector_store=vector_store
    )

    return knowledge_base


def ask_question(knowledge_base):
    rag_query_engine = knowledge_base.as_query_engine(
        similarity_top_k=SIMILARITY_TOP_K
    )

    while True:
        question = input("\nAsk a question or type 'exit': ").strip()

        if question.lower() == "exit":
            print("Goodbye.")
            break

        if not question:
            print("Question cannot be empty.")
            continue

        response = rag_query_engine.query(question)

        print("\nAnswer:")
        print("----------------------------------------")
        print(response)

        print("\nRetrieved Chunks:")
        print("----------------------------------------")

        for index, source_node in enumerate(response.source_nodes, start=1):
            node = source_node.node

            print(f"\nChunk {index}")
            print(f"Score: {source_node.score}")
            print(f"Metadata: {node.metadata}")
            print("Text:")
            print(node.text)


def main():
    while True:
        print("\nExperiment RAG")
        print("----------------------------------------")
        print("1. Build / Rebuild Index")
        print("2. Ask Questions Using Existing Index")
        print("3. Exit")

        choice = input("Enter your choice: ").strip()

        match choice:
            case "1":
                build_index()

            case "2":
                try:
                    knowledge_base = load_existing_index()
                    ask_question(knowledge_base)
                except Exception as error:
                    print(f"Failed to load existing index: {error}")

            case "3":
                print("Goodbye.")
                break

            case _:
                print("Invalid choice.")


if __name__ == "__main__":
    main()