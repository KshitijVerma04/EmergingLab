from pypdf import PdfReader

# BOOKS dictionary:
# Internal book name ko actual PDF file path se map kar rahe hain.
# Ye internal name baad me metadata aur linking ke kaam aayega.
BOOKS = {
    "oxford_emergency_medicine": "books/oxford_medicine.pdf",
    "oxford_clinical_surgery": "books/oxford_surgery.pdf"
}

# Ye final list hogi jisme har chunk ka structured data store hoga.
# Har entry me book, page, chunk_id aur text rahega.
all_pages = []

# In keywords ko detect karke hum non-medical pages skip karenge.
# Jaise contents, index, etc. jo retrieval ke kaam ke nahi hote.
JUNK_KEYWORDS = ["contents", "index", "chapter"]

# Front matter pages (acknowledgements, preface, etc.)
# Inko bhi skip karna zaroori hai warna embeddings me noise aayega.
FRONT_MATTER_KEYWORDS = [
    "acknowledgements",
    "acknowledgments",
    "preface",
    "contributors",
    "editor",
    "introduction",
    "isbn"
]

# Ye function ek page ke text ko chhote logical chunks me todta hai.
# max_words = 250 ka matlab approx 250 words ka ek chunk.
# Large page ko chhote blocks me todne se semantic search better hota hai.
def chunk_text(text, max_words=250):
    words = text.split()
    chunks = []

    # 0 se start karke har 250 words ke baad next chunk create hoga
    for i in range(0, len(words), max_words):
        chunk = " ".join(words[i:i + max_words])
        chunks.append(chunk)

    return chunks


# Kuch books me initial pages roman numerals me hote hain (i, ii, iii, etc.)
# Ye usually preface ya introduction hote hain, medical content nahi.
# Is function ka kaam hai un pages ko detect karna.
def looks_like_roman_page(text):
    stripped = text.strip().lower()
    return stripped.startswith((
        "i ", "ii ", "iii ", "iv ", "v ",
        "vi ", "vii ", "viii ", "ix ", "x "
    ))


# Ab hum har book ko iterate kar rahe hain
for book_name, path in BOOKS.items():

    # PDF load kar rahe hain
    reader = PdfReader(path)

    # Har page ko enumerate karte hain
    # i = 0-based index hota hai, isliye actual PDF page ke liye i + 1 use karenge
    for i, page in enumerate(reader.pages):

        text = page.extract_text()

        # Agar page me readable text nahi hai to skip kar do
        if not text:
            continue

        lower = text.lower()

        # Agar page me contents/index type keywords mile to skip
        if any(word in lower for word in JUNK_KEYWORDS):
            continue

        # Front matter pages ko skip karna
        if any(word in lower for word in FRONT_MATTER_KEYWORDS):
            continue

        # Roman numeral starting pages ko bhi skip karna
        if looks_like_roman_page(text):
            continue

        # Ab clean page ko chunks me todte hain
        chunks = chunk_text(text)

        # Har chunk ko separate metadata ke saath store karte hain
        for idx, chunk in enumerate(chunks):
            all_pages.append({
                "book": book_name,             # Kaunsa textbook
                "page": i + 1,                 # Actual PDF viewer page number
                "chunk_id": f"{i+1}_{idx+1}",  # Unique identifier per chunk
                "text": chunk                  # Actual medical content
            })


# Basic verification output
# Total kitne chunks generate hue aur ek sample entry dekhne ke liye
print("Total extracted pages:", len(all_pages))
print("\n--- Sample entry ---")
print(all_pages[20])
