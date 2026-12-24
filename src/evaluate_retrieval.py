from search import retrieve_documents

# Questions and the documents we expect to retrieve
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

total_precision = 0
total_recall = 0
total_mrr = 0

top_k = 3

for test in test_cases:

    results = retrieve_documents(test["query"], top_k)

    retrieved = [doc["filename"] for doc in results]
    expected = test["expected"]

    relevant_found = len(set(retrieved) & set(expected))

    precision = relevant_found / len(retrieved)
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
    print("Precision@3:", round(precision, 2))
    print("Recall@3:", round(recall, 2))
    print("Reciprocal Rank:", round(reciprocal_rank, 2))


count = len(test_cases)

print("\n========== FINAL RESULTS ==========")
print("Average Precision@3:", round(total_precision / count, 2))
print("Average Recall@3:", round(total_recall / count, 2))
print("Mean Reciprocal Rank:", round(total_mrr / count, 2))