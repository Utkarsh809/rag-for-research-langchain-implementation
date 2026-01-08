from src.pdf_parser import parse_pdf_folder
from src.section_chunker import section_aware_chunking
from src.embed_index import VectorStore
from src.rag_pipeline import RAGPipeline

docs = parse_pdf_folder("data/papers")
chunks = section_aware_chunking(docs)

store = VectorStore()
store.build_index(chunks)

rag_pipeline = RAGPipeline()

question = "What do I tell about this paper in short to explain anyone?"
retrieved_chunks = store.search(question, top_k=3)
prompt, citations = rag_pipeline.build_prompt(question, retrieved_chunks)
answer = rag_pipeline.generate_answer(prompt)
print("Question:", question)
print("Answer:", answer)

print("\nSources:")
for c in citations:
    print(f"- Source: {c['source']}, Page: {c['page_number']}, Section: {c['section']}")
