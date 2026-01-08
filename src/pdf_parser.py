import fitz # PyMuPDF
from pathlib import Path
from typing import List

def extract_pdf_text_with_metadata(pdf_path): 
    """
    Extracts text paga-by page from a research paper PDF.
    Returns list of dicts with page-level metadata.
    """
    doc = fitz.open(pdf_path)
    pages = []

    for page_index in range(len(doc)):
        page = doc[page_index]
        text = page.get_text("text").replace('\n', ' ').strip()

        if text:  # Only include pages with text
            pages.append({
                "page_number": page_index + 1,
                "text": text,
                "source": Path(pdf_path).name
            })
    return pages

def parse_pdf_folder(pdf_dir):
    """
    Parse all PDFs in a folder.
    """
    all_docs = []

    for pdf_file in Path(pdf_dir).glob("*.pdf"):
        pages = extract_pdf_text_with_metadata(pdf_file)
        all_docs.extend(pages)

        for page in pages:
            all_docs.append({
                "page_number": page["page_number"],
                "text": page["text"],
                "source": page["source"]
            })
    return all_docs