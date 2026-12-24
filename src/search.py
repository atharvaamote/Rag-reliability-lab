
import numpy as np
import pickle
from sentence_transformers import SentenceTransformer


# Load the embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def cosine_similarity(vector_a, vector_b):

    dot_product = np.dot(vector_a, vector_b)

    norm_a = np.linalg.norm(vector_a)
    norm_b = np.linalg.norm(vector_b)

    similarity = dot_product / (norm_a * norm_b)

    return similarity


# Load saved chunk embeddings
with open("chunk_embeddings.pkl", "rb") as file:
    chunk_data = pickle.load(file)


def retrieve_documents(query, top_k=3):

    # Convert the query into an embedding
    query_embedding = model.encode(query)

    results = []

    # Compare query with every chunk
    for chunk in chunk_data:

        score = cosine_similarity(
            query_embedding,
            chunk["embedding"]
        )

        results.append({
            "chunk_id": chunk["chunk_id"],
            "filename": chunk["source"],
            "text": chunk["text"],
            "score": float(score)
        })

    # Sort by highest similarity
    results.sort(key=lambda x: x["score"], reverse=True)

    # Filter weak matches
    threshold = 0.40

    filtered_results = [
        doc for doc in results
        if doc["score"] >= threshold
    ]

    return filtered_results[:top_k]


# Test the retrieval function
if __name__ == "__main__":

    query = "Who approves emergency leave?"

    retrieved_docs = retrieve_documents(query)

    if not retrieved_docs:
        print("No relevant documents found.")
    else:
        for doc in retrieved_docs:
            print(
                "Chunk:", doc["chunk_id"],
                "| Source:", doc["filename"],
                "| Score:", round(doc["score"], 3)
            )
            print("Text:", doc["text"])
