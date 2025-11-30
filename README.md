# 📘 BenefitChatbot – RAG-based Conversational Assistant

BenefitChatbot is a **Retrieval-Augmented Generation (RAG)** chatbot built with **LangChain** and **Groq LLMs**.  
It allows users to query social security documents (France 🇫🇷 & United States 🇺🇸) conversationally, with context-aware responses, multilingual support, and integrated feedback logging.

---

## 🚀 Features
- 📄 **Document ingestion**: Load and split PDF documents into chunks using `PDFMinerLoader` + `CharacterTextSplitter`.
- 🔍 **Vector search**: Store embeddings in **FAISS** for efficient retrieval.
- 🤖 **LLM integration**: Powered by **Groq’s LLaMA 3.1-8B-Instant** model.
- 🧠 **Context-aware retriever**: Reformulates queries based on chat history.
- 🎯 **Custom prompts**: Enforces rules (bullet-point answers, polite tone, language matching).
- 💬 **Conversational memory**: Maintains session history with `ChatMessageHistory`.
- 📝 **Feedback system**: Save feedback locally or log it to **LangSmith**.
- 🌍 **Multilingual support**: Answers in French or English depending on the query.

---

## 🛠️ Tech Stack
- **LangChain** (chains, retrievers, prompts, memory)
- **Groq LLMs** (`ChatGroq`)
- **FAISS** (vector database)
- **HuggingFace Embeddings** (`sentence-transformers/all-MiniLM-L6-v2`)
- **PDFMinerLoader** (document parsing)
- **LangSmith** (tracing + feedback)

---

---

## ⚙️ Setup Instructions

### 1. Clone the repository
```bash
git clone https://github.com/deepaksharma98/chatbot.git
cd chatbot

2. Create a virtual environment
python -m venv venv
source venv/bin/activate   # Mac/Linux
venv\Scripts\activate      # Windows

3. Install dependencies
pip install -r requirements.txt

4. Set environment variables
Create a .env file or set manually

export GROQ_API_KEY="your_groq_api_key"
export LANGCHAIN_API_KEY="your_langchain_api_key"   # optional
export LANGCHAIN_PROJECT="Benefitchatbot"
export LANGCHAIN_TRACING_V2="true"
export LANGCHAIN_ENDPOINT="https://api.smith.langchain.com"

5. Add your documents
Place PDFs in the data/ folder:
- social_security_rights_France.pdf
- Social_Security_United_States.pdf
Update paths in load_documents() if needed.

