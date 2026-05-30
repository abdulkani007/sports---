from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

PDF_PATH = "expense_advisory.pdf"

print("Loading PDF...")

loader = PyPDFLoader(PDF_PATH)
pages = loader.load()

print(f"Loaded {len(pages)} pages")

# Split document
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

docs = text_splitter.split_documents(pages)

print(f"Created {len(docs)} chunks")

# Embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Generating embeddings and building FAISS index...")

db = FAISS.from_documents(docs, embedding_model)

print("FAISS index ready.")
print("-" * 60)

# Interactive search loop
while True:
    query = input("\nAsk a question (or type 'exit'): ").strip()

    if query.lower() == "exit":
        print("Goodbye!")
        break

    if not query:
        print("Please enter a valid question.")
        continue

    results = db.similarity_search_with_score(
        query,
        k=3
    )

    if not results:
        print("No relevant information found.")
        continue

    print("\nTop Matching Chunks")
    print("=" * 60)

    for i, (doc, score) in enumerate(results, start=1):
        print(f"\nResult #{i}")
        print(f"Distance Score: {score:.4f}")
        print("-" * 40)
        print(doc.page_content[:1000])