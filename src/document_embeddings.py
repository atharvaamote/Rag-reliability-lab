from pathlib import Path
from sentence_transformers import SentenceTransformer
import pickle 



# Load the embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

print("Model loaded successfully!")

# Find all text documents
folder = Path("data/documents")
files = folder.glob("*.txt")

document_data = {}
# Read each document and generate its embedding
for file in files:
    text = file.read_text(encoding="utf-8")

    print("\nDocument:", file.name)

    embedding = model.encode(text)
    document_data[file.name] = {
    "text": text,
    "embedding": embedding
}

    print("Embedding dimensions:", embedding.shape)

with open("document_embeddings.pkl", "wb") as file:
    pickle.dump(document_data, file)

print("Embeddings saved successfully!")

print("\nTotal documents stored:", len(document_data))

print("\nSaving document embeddings...")