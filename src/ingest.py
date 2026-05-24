from langchain_community.document_loaders import TextLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_community.vectorstores import FAISS

# =========================
# LOAD DOCUMENT
# =========================
print("Loading knowledge base...")

loader = TextLoader(
    "data/knowledge.txt",
    encoding="utf-8"
)

documents = loader.load()

print(f"Loaded documents: {len(documents)}")

# =========================
# SPLIT DOCUMENTS
# =========================
print("Splitting documents...")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)

docs = text_splitter.split_documents(
    documents
)

print(f"Total chunks created: {len(docs)}")

# =========================
# CHECK EMPTY DOCS
# =========================
docs = [
    doc for doc in docs
    if doc.page_content.strip() != ""
]

print(f"Valid chunks: {len(docs)}")

# =========================
# EMBEDDINGS
# =========================
print("Creating embeddings...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# =========================
# CREATE VECTORSTORE
# =========================
print("Creating FAISS vector database...")

vectorstore = FAISS.from_documents(
    docs,
    embeddings
)

# =========================
# SAVE VECTORSTORE
# =========================
vectorstore.save_local(
    "vectorstore"
)

print("\nVector database created successfully.")