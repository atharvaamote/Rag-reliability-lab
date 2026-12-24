
from google import genai
from dotenv import load_dotenv
from search import retrieve_documents
import os

# Load environment variables
load_dotenv()

# Initialize Gemini
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)


def rag_pipeline(query):

    # Step 1: Retrieve relevant documents
    retrieved_docs = retrieve_documents(query, top_k=3)
        # Stop if no relevant documents were found
    if not retrieved_docs:
        print("\nAnswer:")
        print("I don't have enough information to answer that.")

        print("\nSources:")
        print("No relevant documents found.")

        return
    # Step 2: Build context from retrieved documents
    context = ""

    for doc in retrieved_docs:
        context += f"\nSource: {doc['filename']}\n"
        context += doc["text"] + "\n"

    # Step 3: Build prompt
    prompt = f"""
    Answer the question using ONLY the provided context.

    If the answer is not available in the context,
    say "I don't have enough information to answer that."

    Context:
    {context}

    Question:
    {query}
    """

    # Step 4: Generate answer using Gemini
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    # Step 5: Display answer and sources
    print("\nAnswer:")
    print(response.text)

    print("\nSources:")
    for doc in retrieved_docs:
        print("-", doc["filename"])


# Run the RAG application
if __name__ == "__main__":
    question = input("Ask a question: ")
    rag_pipeline(question)
