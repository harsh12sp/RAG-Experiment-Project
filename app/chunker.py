import os
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain_ollama import OllamaEmbeddings

def split_markdown_stream(markdown_text, source_filename):
    """Processes raw markdown text strings, splits them by structural headers, 

    and applies semantic similarity thresholds completely within memory.
    """
    # Define layout boundaries based on standard document visual hierarchy
    headers_to_split_on = [
        ("#", "Section"),
        ("##", "Sub-Section"),
        ("###", "Topic"),
    ]
    md_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
    structural_chunks = md_splitter.split_text(markdown_text)

    # Initialize your local Ollama embedding engine
    ollama_embeddings = OllamaEmbeddings(
        model="nomic-embed-text",
        base_url="http://localhost:11434"
    )
    semantic_splitter = SemanticChunker(ollama_embeddings, breakpoint_threshold_type="percentile")

    final_chunks = []
    for chunk in structural_chunks:
        if len(chunk.page_content) < 400:
            # Inject tracking data so we still know what file this came from
            chunk.metadata["source"] = source_filename
            final_chunks.append(chunk)
            continue

        sub_docs = semantic_splitter.create_documents([chunk.page_content])
        for sub in sub_docs:
            sub.metadata.update(chunk.metadata)
            sub.metadata["source"] = source_filename
            final_chunks.append(sub)

    return final_chunks
