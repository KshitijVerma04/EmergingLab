import faiss
import pickle
from sentence_transformers import SentenceTransformer

# -----------------------------
# CONFIG
# -----------------------------
BOOK_FILE_MAP = {
    "oxford_emergency_medicine": "oxford_medicine.pdf",
    "oxford_clinical_surgery": "oxford_surgery.pdf"
}

# -----------------------------
# LOAD VECTOR STORE
# -----------------------------
index = faiss.read_index("medical_index.faiss")

with open("medical_metadata.pkl", "rb") as f:
    metadata = pickle.load(f)

model = SentenceTransformer("all-MiniLM-L6-v2")

# -----------------------------
# SEARCH FUNCTION
# -----------------------------
def get_reference(diagnosis, top_k=1):
    query_vector = model.encode([diagnosis])
    distances, indices = index.search(query_vector, top_k)

    results = []
    for idx in indices[0]:
        m = metadata[idx]
        pdf_file = BOOK_FILE_MAP[m["book"]]

        results.append({
            "diagnosis": diagnosis,
            "book": m["book"],
            "page": m["page"],
            "pdf_link": f"books/{pdf_file}#page={m['page']}"
        })

    return results

# -----------------------------
# ---- SIMULATED ML MODEL OUTPUT ----
# YOU ONLY EDIT THIS PART
# -----------------------------
diagnoses = [
    "Appendicitis",
    "Dengue",
    "Peptic Ulcers"
]

# -----------------------------
# GENERATE HTML
# -----------------------------
html = """
<!DOCTYPE html>
<html>
<head>
    <title>Diagnosis → Textbook Reference Demo</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 40px; }
        .card {
            border: 1px solid #ccc;
            padding: 15px;
            margin-bottom: 15px;
            border-radius: 8px;
        }
        a { text-decoration: none; color: #0066cc; }
        a:hover { text-decoration: underline; }
    </style>
</head>
<body>

<h1>Diagnosis → Textbook Reference Demo</h1>
"""

for d in diagnoses:
    ref = get_reference(d)[0]
    html += f"""
    <div class="card">
        <h3>{d.title()}</h3>
        <p>
            <strong>Book:</strong> {ref['book']}<br>
            <strong>Page:</strong> {ref['page']}<br>
            <a href="{ref['pdf_link']}" target="_blank">
                Open textbook page
            </a>
        </p>
    </div>
    """

html += """
</body>
</html>
"""

with open("demo.html", "w", encoding="utf-8") as f:
    f.write(html)

print("Demo generated: demo.html")
