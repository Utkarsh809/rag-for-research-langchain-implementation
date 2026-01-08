from transformers import pipeline
import torch


def clean_text(text):
    return " ".join(text.split())


class RAGPipeline:
    def __init__(self):
        self.generator = pipeline(
            task="text2text-generation",
            model="google/flan-t5-large",   # safe for CPU
            device=0 if torch.cuda.is_available() else -1,
            max_new_tokens=256,
            temperature=0.2,
            do_sample=False
        )

    def build_prompt(self, question, retrieved_chunks):
        context_blocks = []
        citations = []

        for chunk in retrieved_chunks:
            context_blocks.append(clean_text(chunk["chunk_text"]))
            citations.append(chunk)

        context = "\n\n".join(context_blocks)

        prompt = f"""
You are an academic research assistant.

Answer the question using ONLY the information provided below.
Do NOT include URLs.
Do NOT include citations or references in the answer.
Answer in clear, plain English sentences.
If the answer is not explicitly stated, say:
"Not explicitly stated in the document."

Context:
{context}

Question:
{question}

Answer:
"""

        return prompt, citations

    def generate_answer(self, prompt):
        result = self.generator(prompt)
        return result[0]["generated_text"].strip()
