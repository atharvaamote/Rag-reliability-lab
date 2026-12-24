
from baseline_search import retrieve_documents as baseline_retrieval
from search import retrieve_documents as chunk_retrieval
import time

test_cases = [

    # Employee benefits
    {
        "query": "What are my employee benefits?",
        "expected": ["employee_benefits.txt"]
    },
    {
        "query": "Does the company provide health insurance?",
        "expected": ["employee_benefits.txt"]
    },
    {
        "query": "Are meal allowances provided to employees?",
        "expected": ["employee_benefits.txt"]
    },
    {
        "query": "Do employees receive performance bonuses?",
        "expected": ["employee_benefits.txt"]
    },

    # Leave policy
    {
        "query": "How many paid leaves do employees get?",
        "expected": ["leave_policy.txt"]
    },
    {
        "query": "How early should I apply for leave?",
        "expected": ["leave_policy.txt"]
    },
    {
        "query": "Who approves emergency leave?",
        "expected": ["leave_policy.txt"]
    },
    {
        "query": "How many paid leave days are available annually?",
        "expected": ["leave_policy.txt"]
    },

    # Remote work policy
    {
        "query": "Can employees work remotely?",
        "expected": ["remote_work_policy.txt"]
    },
    {
        "query": "How many days per week can I work from home?",
        "expected": ["remote_work_policy.txt"]
    },
    {
        "query": "Can I request additional remote working days?",
        "expected": ["remote_work_policy.txt"]
    },
    {
        "query": "Does working remotely require manager approval for extra days?",
        "expected": ["remote_work_policy.txt"]
    },

    # Work timings
    {
        "query": "What are the working hours?",
        "expected": ["work_timings.txt"]
    },
    {
        "query": "When does the workday start?",
        "expected": ["work_timings.txt"]
    },
    {
        "query": "When does the office close?",
        "expected": ["work_timings.txt"]
    },
    {
        "query": "How long is the lunch break?",
        "expected": ["work_timings.txt"]
    },

    # Refund policy
    {
        "query": "How long does a refund take?",
        "expected": ["refund_policy.txt"]
    },
    {
        "query": "What is the refund eligibility period?",
        "expected": ["refund_policy.txt"]
    },
    {
        "query": "Within how many days can I request a refund?",
        "expected": ["refund_policy.txt"]
    },
    {
        "query": "How many business days are required to process a refund?",
        "expected": ["refund_policy.txt"]
    }
]


def evaluate(retriever, label):

    total_precision = 0
    total_recall = 0
    total_mrr = 0
    total_latency = 0

    top_k = 3

    print(f"\n========== {label} ==========")

    for test in test_cases:

        start_time = time.perf_counter()

        results = retriever(test["query"], top_k)

        end_time = time.perf_counter()

        latency = (end_time - start_time) * 1000
        total_latency += latency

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
        print("Latency:", round(latency, 2), "ms")

    count = len(test_cases)

    print(f"\n========== {label} FINAL RESULTS ==========")
    print("Average Precision:", round(total_precision / count, 2))
    print("Average Recall:", round(total_recall / count, 2))
    print("Mean Reciprocal Rank:", round(total_mrr / count, 2))
    print("Average Latency:", round(total_latency / count, 2), "ms")


evaluate(baseline_retrieval, "DOCUMENT-LEVEL RETRIEVAL")
evaluate(chunk_retrieval, "CHUNK-LEVEL RETRIEVAL")
