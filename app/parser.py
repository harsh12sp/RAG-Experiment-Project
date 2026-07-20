import pymupdf4llm

def extract_layout_to_markdown_stream(input_path):
    """Auto-detects file extension and normalizes document layout directly into a string in RAM."""
    if input_path.lower().endswith('.pdf'):
        # Pass stream=True or process directly to string memory space
        markdown_text = pymupdf4llm.to_markdown(input_path)
    else:
        with open(input_path, "r", encoding="utf-8") as txt_file:
            markdown_text = txt_file.read()
            
    # No file writing happens here anymore
    return markdown_text
