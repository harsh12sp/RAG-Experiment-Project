from pathlib import Path
from llama_index.core import PromptTemplate
from llama_index.core import VectorStoreIndex

from app.config import (
    QDRANT_PATH,
    SIMILARITY_TOP_K,
)

from app.llama_index_settings import configure_llama_index
from app.vector_store import get_vector_store


def load_existing_knowledge_base():
    
    configure_llama_index()

    if not Path(QDRANT_PATH).exists():
        raise FileNotFoundError(
            "Qdrant database not found. Run option 1 first to build the index."
        )

    vector_store = get_vector_store()

    knowledge_base = VectorStoreIndex.from_vector_store(
        vector_store=vector_store
    )

    return knowledge_base

def get_strict_rag_prompt():
    prompt = """
You are a careful RAG assistant.

Use only the context below to answer the question.

Important rules:
1. If the context contains multiple products, match the answer to the correct product heading.
2. Do not choose a product name just because it appears near the answer.
3. If the question asks "which product", answer with the product name whose description or Best For field matches the question.
4. If the answer is not found in the context, say: I don't know based on the provided documents.

Context:
---------------------
{context_str}
---------------------

Question:
{query_str}

Answer:
"""
    return PromptTemplate(prompt)


def ask_questions():
    
    knowledge_base = load_existing_knowledge_base()
#  print(f"\nUsing SIMILARITY_TOP_K: {SIMILARITY_TOP_K}")
    rag_query_engine = knowledge_base.as_query_engine(
        similarity_top_k=SIMILARITY_TOP_K,
        text_qa_template=get_strict_rag_prompt(),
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
            print(f"Score: {source_node.score:.4f}")
            print(f"Metadata: {node.metadata}")
            print("Text:")
            print(node.text)