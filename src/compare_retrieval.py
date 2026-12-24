from baseline_search import retrieve_documents as baseline_retrieval
from search import retrieve_documents as chunk_retrieval


test_cases = [
    {
        "query": "What are my employee benefits?",
        "expected": ["employee_benefits.txt"]
    },
    {
        "query": "How many paid leaves do employees get?",
        "expected": ["leave_policy.txt"]
    },
    {
        "query": "Can employees work remotely?",
        "expected": ["remote_work_policy.txt"]
    },
    {
        "query": "What are the working hours?",
        "expected": ["work_timings.txt"]
    },
    {
        "query": "How long does a refund take?",
        "expected": ["refund_policy.txt"]
    }
]


def evaluate(retriever, label):

    total_precision = 0
    total_recall = 0
    total_mrr = 0

    top_k = 3

    print(f"\n========== {label} ==========")

    for test in test_cases:

        results = retriever(test["query"], top_k)

        retrieved = [doc["filename"] for doc in results]
        expected = test["expected"]

        # Remove duplicate source filenames
        unique_retrieved = list(dict.fromkeys(retrieved))

        relevant_found = len(set(unique_retrieved) & set(expected))

        precision = relevant_found / len(unique_retrieved) if unique_retrieved else 0
        recall = relevant_found / len(expected)

        reciprocal_rank = 0

        for rank, filename in enumerate(retrieved, start=1):
            if filename in expected:
                reciprocal_rank = 1 / rank
                break

        total_precision += precision
        total_recall += recall
        total_mrr += reciprocal_rank

        print("\nQuestion:", test["query"])
        print("Retrieved:", [
            (doc["filename"], round(doc["score"], 3))
            for doc in results
        ])
        print("Expected:", expected)
        print("Precision:", round(precision, 2))
        print("Recall:", round(recall, 2))
        print("Reciprocal Rank:", round(reciprocal_rank, 2))

    count = len(test_cases)

    print(f"\n========== {label} FINAL RESULTS ==========")
    print("Average Precision:", round(total_precision / count, 2))
    print("Average Recall:", round(total_recall / count, 2))
    print("Mean Reciprocal Rank:", round(total_mrr / count, 2))


evaluate(baseline_retrieval, "DOCUMENT-LEVEL RETRIEVAL")
evaluate(chunk_retrieval, "CHUNK-LEVEL RETRIEVAL")
