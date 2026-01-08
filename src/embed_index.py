from sentence_transformers import SentenceTransformer
import faiss
import numpy as np


class VectorStore:
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        """
        Initializes embedding model and FAISS index.
        """
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.metadata = []

    def build_index(self, chunked_docs):
        """
        Builds FAISS index from chunked documents.
        """
        texts = [doc["chunk_text"] for doc in chunked_docs]

        print("Generating embeddings...")
        embeddings = self.model.encode(texts, show_progress_bar=True)

        embeddings = np.array(embeddings).astype("float32")

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(embeddings)

        self.metadata = chunked_docs

        print(f"FAISS index built with {self.index.ntotal} vectors")

    def search(self, query, top_k=5):
        """
        Searches FAISS index for most relevant chunks.
        """
        query_embedding = self.model.encode([query])
        query_embedding = np.array(query_embedding).astype("float32")

        distances, indices = self.index.search(query_embedding, top_k)

        results = []
        for idx in indices[0]:
            results.append(self.metadata[idx])

        return results
