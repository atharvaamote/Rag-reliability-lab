from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

print("Model loaded successfully!")

sentence = "Employees receive 20 paid leaves annually."

embedding = model.encode(sentence)

print("Embedding:", embedding)
print("Dimensions:", embedding.shape)