from pathlib import Path
import re

# Find all text documents
folder = Path("data/documents")
files = folder.glob("*.txt")

chunks = []

# Read each document
for file in files:

    text = file.read_text(encoding="utf-8")

    # Remove blank lines and document title
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    text = " ".join(lines[1:])

    # Split document into sentences
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]

    # Create overlapping chunks
    for i in range(max(1, len(sentences) - 1)):

        chunk_text = " ".join(sentences[i:i + 2])

        chunk = {
            "chunk_id": len(chunks) + 1,
            "text": chunk_text,
            "source": file.name
        }

        chunks.append(chunk)


# Display generated chunks
print("Total chunks generated:", len(chunks))

for chunk in chunks:
    print("\nChunk ID:", chunk["chunk_id"])
    print("Source:", chunk["source"])
    print("Text:", chunk["text"])