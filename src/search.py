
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


# Load saved document embeddings
with open("document_embeddings.pkl", "rb") as file:
    document_data = pickle.load(file)


def retrieve_documents(query, top_k=3):

    # Convert the query into an embedding
    query_embedding = model.encode(query)

    results = []

    # Compare query with every document
    for filename, data in document_data.items():

        score = cosine_similarity(
            query_embedding,
            data["embedding"]
        )

        results.append({
            "filename": filename,
            "text": data["text"],
            "score": float(score)
        })

    # Sort by highest similarity
    results.sort(key=lambda x: x["score"], reverse=True)

    # Keep only documents above the similarity threshold
    threshold = 0.40

    filtered_results = [
        doc for doc in results
        if doc["score"] >= threshold
    ]

    # Return the top K qualifying documents
    return filtered_results[:top_k]



# Test the retrieval function
if __name__ == "__main__":

    query = "What is the company's maternity leave policy?"

    retrieved_docs = retrieve_documents(query)

    for doc in retrieved_docs:
        print(doc["filename"], ":", doc["score"])
