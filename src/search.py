import numpy as np

def cosine_similarity(vector_a, vector_b):

    dot_product = np.dot(vector_a, vector_b)

    norm_a = np.linalg.norm(vector_a)
    norm_b = np.linalg.norm(vector_b)

    similarity = dot_product / (norm_a * norm_b)

    return similarity

from sentence_transformers import SentenceTransformer
from pathlib import Path

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

folder = Path("data/documents")
files = folder.glob("*.txt")

document_data = {}

for file in files:
    text = file.read_text(encoding="utf-8")
    embedding = model.encode(text)

    document_data[file.name] = {
        "text": text,
        "embedding": embedding
    }

print("Documents loaded:", len(document_data))



query = "is rometly working there ?"

query_embedding = model.encode(query)


results = []

for filename, data in document_data.items():

    score = cosine_similarity(
        query_embedding,
        data["embedding"]
    )

    results.append((filename, score))

results.sort(key=lambda x: x[1], reverse=True)

top_k = 3

print("\nTop 3 results:")

for filename, score in results[:top_k]:
    print(filename, ":", score)