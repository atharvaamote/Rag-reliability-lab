
from google import genai
from dotenv import load_dotenv
from search import retrieve_documents
import os

# Load environment variables
load_dotenv()

# Initialize Gemini
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "GEMINI_API_KEY is missing. Please check your .env file."
    )

client = genai.Client(api_key=api_key)


def rag_pipeline(query):

    # Step 1: Retrieve relevant documents
    try:
        retrieved_docs = retrieve_documents(query, top_k=3)

        # Display retrieved documents and similarity scores
        print("\nRetrieved documents:", [
            (doc["filename"], round(doc["score"], 3))
            for doc in retrieved_docs
        ])

    except Exception as error:
        print("\nError: Document retrieval failed.")
        print("Details:", error)
        return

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
    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt
        )

    except Exception as error:
        print("\nError: Failed to generate an answer using Gemini.")
        print("Details:", error)
        return

    # Step 5: Display answer and sources
    print("\nAnswer:")

    if response.text:
        print(response.text)
    else:
        print("Gemini returned an empty response. Please try again.")

    print("\nSources:")
    for doc in retrieved_docs:
        print("-", doc["filename"])


# Run the RAG application
if __name__ == "__main__":
    question = input("Ask a question: ").strip()

    if not question:
        print("\nPlease enter a question.")
    else:
        rag_pipeline(question)
