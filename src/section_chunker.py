import re

SECTION_HEADERS = [
    "authors",
    "author information",
    "corresponding author",
    "abstract",
    "introduction",
    "related work",
    "methodology",
    "methods",
    "experimental setup",
    "results"
    "discussion",
    "conclusion",
    "future work",
    "references",
    "acknowledgments"
]

def detect_sections(text):
    """
    Detects the sections in the given text and chunks it accordingly.
    Returns a list of dicts with 'section_title' and 'section_text'.
    """
    text_lower = text.lower()

    for section in SECTION_HEADERS:
        #match section headers with optional numbering (e.g., "1. Introduction", "2 Methodology")
        pattern = rf"(?:^|\n)s*{section}\b"
        if re.search(pattern, text_lower):
            return section
        
    return "unknown"

def chunk_text (text, chunk_size=400, overlap=50):
    """ 
    Chunks text into smaller sections based on chunk_size and overlap.
    """
    words = text.split()
    chunks = []

    start = 0
    while start <len(words):
        end  = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

def section_aware_chunking(parsed_pages):
    """
    Chunk texts into overlapping chunks
    """
    chunked_docs = []
    current_section = "unknown"

    for page in parsed_pages:
        detected_sections = detect_sections(page["text"])
        if detected_sections != "unknown":
            current_section = detected_sections

        chunks = chunk_text(page["text"])

        for chunk in chunks:
            chunked_docs.append({
                "source": page["source"],
                "page_number": page["page_number"],
                "section": current_section,
                "chunk_text": chunk
            })
    return chunked_docs