from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Load embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load vector DB
vectorstore = FAISS.load_local(
    "vectorstore",
    embeddings,
    allow_dangerous_deserialization=True
)


def chat_with_bot(user_input):

    docs = vectorstore.similarity_search(user_input, k=3)

    if not docs:
        return "I could not find relevant information in the knowledge base."

    # Build context
    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    # Clean professional response
    response = f"""
🧠 Answer:
Based on the knowledge base, here is the explanation:

{context}

📌 Sources:
- Retrieved from internal knowledge base (FAISS vector search)
"""

    return response