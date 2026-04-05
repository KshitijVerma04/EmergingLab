import faiss
import pickle
from sentence_transformers import SentenceTransformer

# Load processed chunks
from extract_pages import all_pages   # we reuse what you already built

model = SentenceTransformer("all-MiniLM-L6-v2")

texts = [item["text"] for item in all_pages]
metadata = [
    {
        "book": item["book"],
        "page": item["page"],
        "chunk_id": item["chunk_id"]
    }
    for item in all_pages
]

print("Creating embeddings...")
embeddings = model.encode(texts, show_progress_bar=True)

dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# Save index and metadata
faiss.write_index(index, "medical_index.faiss")
with open("medical_metadata.pkl", "wb") as f:
    pickle.dump(metadata, f)

print("Vector store created successfully.")
