# Context-Aware RAG Chatbot

## 📌 Project Overview
This project is a Retrieval-Augmented Generation (RAG) based chatbot built using LangChain, FAISS, and HuggingFace embeddings. It allows users to ask questions based on a custom knowledge base.

---

## ⚙️ Tech Stack
- Python
- LangChain
- FAISS Vector Database
- Sentence Transformers
- Gradio

---

## 🚀 Features
- Document-based question answering
- Semantic search using embeddings
- Context-aware responses
- Simple chat UI

---

## 🧠 How it works
1. Documents are loaded from knowledge base
2. Text is split into chunks
3. Embeddings are generated
4. Stored in FAISS vector database
5. User query retrieves relevant chunks
6. Chatbot returns context-based answer

---

## ▶️ Run Project

### Install dependencies
pip install -r requirements.txt

### Build vector database
python -m src.ingest

### Run app
python app.py

---

## 📂 Dataset
Custom knowledge base stored in `data/knowledge.txt`

---

## 📌 Author
AI/ML Internship Project – DevelopersHub Corporation