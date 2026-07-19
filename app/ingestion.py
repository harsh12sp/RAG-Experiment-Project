import shutil
from pathlib import Path

from llama_index.core import (
    SimpleDirectoryReader,
    VectorStoreIndex,
    StorageContext,
)

from app.config import (
    DATA_DIR,
    QDRANT_PATH,
)

from app.llama_index_settings import configure_llama_index
from app.vector_store import get_vector_store


def delete_existing_qdrant_db():
 
    qdrant_path = Path(QDRANT_PATH)

    if qdrant_path.exists():
        print(f"\nDeleting existing Qdrant DB: {QDRANT_PATH}")
        shutil.rmtree(qdrant_path)
        print("Existing Qdrant DB deleted.")
    else:
        print("\nNo existing Qdrant DB found. Fresh build will start.")


def load_documents():
   

    print("\nLoading documents...")
    # it will load all the documents from the data directory and store them in Qdrant
    # then it will create a vector index from the documents
    # loaded_documents will be a list of Document objects
    #document objects contain the text and metadata of the documents
    loaded_documents = SimpleDirectoryReader(
        input_dir=DATA_DIR
    ).load_data()

    print(f"Documents loaded: {len(loaded_documents)}")

    return loaded_documents


def build_knowledge_base():
   

    configure_llama_index()

    print("\nStarting ingestion pipeline...")

    delete_existing_qdrant_db()

    loaded_documents = load_documents()

    vector_store = get_vector_store()

    storage_context = StorageContext.from_defaults(
        vector_store=vector_store
    )

    print("Creating vector index...")
    # contains the searchable RAG structure connected to Qdrant. I am comparing with entity framework, where the index is like the DbContext and the vector store is like the database. The index is the interface to the database.
   
    knowledge_base = VectorStoreIndex.from_documents(
        documents=loaded_documents,
        storage_context=storage_context,
    )

    print("Index created successfully.")
    print("Documents are now stored in Qdrant.")

    return knowledge_base