import faiss
import pickle
from sentence_transformers import SentenceTransformer

# Load vector index
index = faiss.read_index("medical_index.faiss")

# Load metadata
with open("medical_metadata.pkl", "rb") as f:
    metadata = pickle.load(f)

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

def search(query, top_k=5):
    # Convert query to vector
    query_vector = model.encode([query])

    # Search in FAISS
    distances, indices = index.search(query_vector, top_k)

    results = []
    for idx in indices[0]:
        results.append(metadata[idx])

    return results


# ---- TEST QUERY ----
query = "bowel obstruction differential diagnosis"
results = search(query)

print("\nQuery:", query)
print("\nTop results:\n")

for r in results:
    print(
        f"Book: {r['book']} | Page: {r['page']} | Chunk ID: {r['chunk_id']}"
    )
