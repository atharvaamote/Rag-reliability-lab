import numpy as np
import pickle
from sentence_transformers import SentenceTransformer


# Load the embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


# Load original document embeddings
with open("document_embeddings.pkl", "rb") as file:
    document_data = pickle.load(file)


def cosine_similarity(vector_a, vector_b):

    dot_product = np.dot(vector_a, vector_b)

    norm_a = np.linalg.norm(vector_a)
    norm_b = np.linalg.norm(vector_b)

    return dot_product / (norm_a * norm_b)


def retrieve_documents(query, top_k=3):

    query_embedding = model.encode(query)

    results = []

    for filename, document in document_data.items():

        score = cosine_similarity(
            query_embedding,
            document["embedding"]
        )

        results.append({
            "filename": filename,
            "score": float(score)
        })

    results.sort(key=lambda x: x["score"], reverse=True)

    return results[:top_k]