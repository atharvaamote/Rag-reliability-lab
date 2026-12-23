from pathlib import Path
from sentence_transformers import SentenceTransformer

documents = {
    "leave_policy.txt": """
    TechNova Leave Policy

    Employees receive 20 paid leaves annually.
    Employees must apply for leave at least
    3 days in advance.
    Emergency leave requires manager approval.
    """,

    "refund_policy.txt": """
    TechNova Refund Policy

    Customers can request a refund within
    30 days of purchase.
    Refunds are processed within 7 business days.
    """,

    "employee_benefits.txt": """
    TechNova Employee Benefits

    Employees receive health insurance,
    meal allowances and annual performance bonuses.
    """,

    "work_timings.txt": """
    TechNova Work Timings

    Office hours are 9 AM to 6 PM.
    Employees receive a one-hour lunch break.
    """,

    "remote_work_policy.txt": """
    TechNova Remote Work Policy

    Employees can work remotely twice a week.
    Additional remote days require manager approval.
    """
}

folder = Path("data/documents")
folder.mkdir(parents=True, exist_ok=True)

for filename, content in documents.items():
    file_path = folder / filename
    file_path.write_text(content.strip(), encoding="utf-8")
    print(f"Created: {filename}")

print("All documents created successfully!")

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

folder = Path("data/documents")

files = folder.glob("*.text")

for file in files:
    text = file.read_text(encoding="utf-8")
    print(file.name)
    print(text)
    embedding = model.encode(text)
    print(embedding.shape)
    print("model loaded successfully")
    print("starting document processing")