# 🤖 RAG-Based Document Question Answering System

An end-to-end **Retrieval-Augmented Generation (RAG)** application that enables users to upload PDF documents and ask natural language questions based on document content.

The system uses:
- **Cohere LLMs** for conversational response generation
- **Cohere Embeddings** for semantic vector representation
- **Pinecone** for vector storage and similarity search
- **Streamlit** for an interactive frontend

---

# 🚀 Features

## 📄 PDF Document Processing
- Upload PDF documents through the Streamlit UI
- Extract text using PyMuPDF (`fitz`)
- Split large documents into semantic chunks

## 🧠 Semantic Search
- Generate embeddings using Cohere embedding models
- Store vectors in Pinecone vector database
- Retrieve contextually relevant document chunks

## 🔍 Intelligent Reranking
- Use Cohere Rerank API to improve retrieval relevance
- Return the most context-aware chunks before generation

## 💬 Conversational Question Answering
- Multi-turn document-based conversation
- Context-aware response generation
- Prompt-engineered responses with hallucination reduction

## 🖥️ Interactive Streamlit Interface
- Upload documents
- Enter API keys securely
- Ask questions interactively
- View retrieved document context

---

# 🏗️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Backend Development |
| Streamlit | Frontend Interface |
| Cohere | LLM + Embeddings + Reranking |
| Pinecone | Vector Database |
| PyMuPDF | PDF Text Extraction |

---

# 📂 Project Structure

```bash
RAG_Document_Question_Answering/
│
├── src/
│   ├── app.py
│   ├── chatbot.py
│   └── vectorstore.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

# ⚙️ Installation

## 1️⃣ Clone Repository

```bash
git clone https://github.com/Sakshu18/RAG-based-Document-Question-Answering-System.git

cd RAG_Document_Question_Answering
```

---

## 2️⃣ Create Virtual Environment

### Windows

```bash
python -m venv venv

venv\Scripts\activate
```

### Linux / MacOS

```bash
python3 -m venv venv

source venv/bin/activate
```

---

## 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 🔑 API Keys Setup

You need:
- Cohere API Key
- Pinecone API Key

## Cohere

Create API key from:

https://dashboard.cohere.com/api-keys

## Pinecone

Create API key from:

https://app.pinecone.io/

---

# ▶️ Run Application

```bash
cd src

streamlit run app.py
```

Application will open at:

```text
http://localhost:8501
```

---

# 🧪 How It Works

```text
PDF Upload
    ↓
Text Extraction
    ↓
Chunking
    ↓
Cohere Embeddings
    ↓
Pinecone Vector Storage
    ↓
Semantic Retrieval
    ↓
Cohere Reranking
    ↓
LLM Response Generation
```

---

# 🧠 Models Used

| Purpose | Model |
|---|---|
| Chat Model | command-a-03-2025 |
| Embedding Model | embed-english-v3.0 |
| Rerank Model | rerank-v4.0-pro |

---

# ✨ Example Questions

- Summarize this document
- What are the key topics discussed?
- Explain the database restructuring strategy
- What does SSOT mean?
- Give me the important points from this PDF

---

# 📸 Application Preview

The application allows users to:
- Upload PDF documents
- Process embeddings automatically
- Ask contextual questions
- Retrieve relevant document chunks
- Generate accurate AI-powered responses

<img width="1909" height="996" alt="RAG Demo" src="https://github.com/user-attachments/assets/8c508f3c-33fb-4b5f-a3d4-632c628c3922" />

---

# 🚧 Future Improvements

- Multi-PDF support
- Chat history export
- Authentication system
- Cloud deployment
- LangChain integration
- Citation-aware answers
- Hybrid search (BM25 + Vector Search)

---

# 👩‍💻 Author

**Sakshi Shah**

Computer Science Engineer | AI/ML Enthusiast

---

# 🤝 Contributing

Contributions are welcome.

Feel free to:
- Fork the repository
- Improve UI/UX
- Optimize retrieval pipelines
- Add support for more vector databases
- Enhance chatbot memory and reasoning

---

# 🙏 Acknowledgements

- Cohere AI
- Pinecone
- Streamlit
- PyMuPDF
