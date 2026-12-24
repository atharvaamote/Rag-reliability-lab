
import pickle
from sentence_transformers import SentenceTransformer
from chunking import chunks

# Load the embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

print("Model loaded successfully!")

chunk_data = []

# Generate an embedding for every chunk
for chunk in chunks:

    embedding = model.encode(chunk["text"])

    chunk_record = {
        "chunk_id": chunk["chunk_id"],
        "text": chunk["text"],
        "source": chunk["source"],
        "embedding": embedding
    }

    chunk_data.append(chunk_record)

    print(
        "Embedded Chunk:",
        chunk["chunk_id"],
        "| Source:",
        chunk["source"]
    )


# Save all chunk embeddings
with open("chunk_embeddings.pkl", "wb") as file:
    pickle.dump(chunk_data, file)

print("\nChunk embeddings saved successfully!")
print("Total embedded chunks:", len(chunk_data))
