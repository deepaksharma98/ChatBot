import os
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.history_aware_retriever import create_history_aware_retriever
from langchain.chains.retrieval import create_retrieval_chain
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PDFMinerLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import CharacterTextSplitter
from langsmith import traceable, Client


#ENVIRONMENT SETUP
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_ENDPOINT"] = "https://api.smith.langchain.com"
os.environ["LANGCHAIN_API_KEY"] = "Your API"   # optional
os.environ["LANGCHAIN_PROJECT"] = "Benefitchatbot"

os.environ["GROQ_API_KEY"] = "Your API"   # ✅ only Groq key is required


#LOAD & SPLIT DOCUMENTS
def load_documents():
    pdfs = [
        ("C:/Users/biswa/Downloads/social_security_rights_France.pdf", "France"),
        ("C:/Users/biswa/Downloads/Social_Security_United_States.pdf", "United States")
    ]

    splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    all_docs = []

    for path, country in pdfs:
        loader = PDFMinerLoader(path)
        docs = loader.load()
        split_docs = splitter.split_documents(docs)
        all_docs.extend(split_docs)

    return all_docs


docs = load_documents()


#VECTOR DB
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(docs, embeddings)


#LLM SETUP (Groq)
llm = ChatGroq(
    api_key=os.environ['GROQ_API_KEY'],
    model_name="llama-3.1-8b-instant"
)


#RETRIEVER & CONTEXT
retriever = vectorstore.as_retriever()

contextualize_q_system_prompt = """Given a chat history and the latest user question 
which might reference context in the chat history, reformulate it into a standalone question. 
Do NOT answer the question, only reformulate it if needed."""

contextualize_q_prompt = ChatPromptTemplate.from_messages([
    ("system", contextualize_q_system_prompt),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

history_aware_retriever = create_history_aware_retriever(
    llm, retriever, contextualize_q_prompt
)


#PROMPT TEMPLATE
qa_prompt_template = """You are an assistant for question-answering tasks. 
Use ONLY the information contained in the provided documents.

====================
RULES
====================
- Use only document content, never external info.
- If answer is not found, reply:
  "I'm afraid I do not have the capability to answer the query. Please let me know if I can help you with anything else."
- Do not include section names, page numbers, or file names unless explicitly asked.
- Always provide answers in bullet points.
- Match the language of the query (French → French, English → English).
- If greeted without a question, greet politely back.

====================
STYLE
====================
- Start with a helpful phrase: 
  "Sure, I can help you with that." OR "Of course, here’s what I found."
- Respond in clear, factual bullet points.
- Maintain polite, professional tone.

{context}
"""

qa_prompt = ChatPromptTemplate.from_messages([
    ("system", qa_prompt_template),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])


#RAG CHAIN
question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

store = {}


def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]


conversational_rag_chain = RunnableWithMessageHistory(
    rag_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
    output_messages_key="answer"
)


#FEEDBACK
langsmith_client = Client()
feedback_store = {}


def save_feedback_local(session_id: str, response: str, feedback: str):
    if session_id not in feedback_store:
        feedback_store[session_id] = []
    feedback_store[session_id].append({"response": response, "feedback": feedback})
    print(f"✅ Local Feedback saved: {feedback} for response -> {response[:60]}...")


def save_feedback_langsmith(run_id: str, feedback: str, comment: str = None):
    langsmith_client.create_feedback(
        run_id=run_id,
        key="user_feedback",
        value=feedback,
        comment=comment
    )
    print(f"✅ LangSmith Feedback logged: {feedback}")


#MAIN BACKEND FUNCTION
@traceable
def get_answer_from_backend_1(query, country, session_id="abc123"):
    if country == "France":
        query = query + " Answer only from social_security_rights_France.pdf. Reply only in French."
    else:
        query = query + " Answer only from Social_Security_United_States.pdf."

    conversation_response = conversational_rag_chain.invoke(
        {"input": query},
        config={"configurable": {"session_id": session_id}},
    )

    return conversation_response['answer']
