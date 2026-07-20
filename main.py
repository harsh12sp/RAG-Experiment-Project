import os
from app.parser import extract_layout_to_markdown_stream
from app.chunker import split_markdown_stream
from app.database import initialize_database, stream_chunks_to_database

def run_optimized_ingestion_pipeline():
    data_dir = "./data"
    if not os.path.exists(data_dir):
        print(f"Error: Directory {data_dir} does not exist.")
        return

    all_files = os.listdir(data_dir)
    source_files = [f for f in all_files if f.lower().endswith(('.pdf', '.txt'))]
    
    if not source_files:
        print("No raw source files found to process.")
        return

    # Prepare your local ChromaDB directory
    initialize_database()

    print(f"Beginning stream processing for {len(source_files)} file(s)...")

    for file_name in source_files:
        input_path = os.path.join(data_dir, file_name)
        
        try:
            print(f"Streaming layout extraction into RAM: {file_name}")
            raw_markdown_stream = extract_layout_to_markdown_stream(input_path)
            
            print(f"Slicing semantic nodes in memory: {file_name}")
            chunks = split_markdown_stream(raw_markdown_stream, file_name)
            
            print(f"Saving {len(chunks)} vectors to disk and clearing RAM...")
            stream_chunks_to_database(chunks)
            
            # Explicitly delete variables to signal Python to free the RAM space immediately
            del raw_markdown_stream
            del chunks
            print(f"Successfully processed and indexed: {file_name}\n")
            
        except Exception as e:
            print(f"Pipeline failure on file {file_name}: {str(e)}")

    print("Pipeline execution complete! All vectors are securely stored in ChromaDB.")

if __name__ == "__main__":
    run_optimized_ingestion_pipeline()
