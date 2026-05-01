from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from dotenv import load_dotenv
load_dotenv()

from langchain_core.documents import Document

docs =[
    Document(page_content="""
LangChain acts as a **toolkit for connecting LLMs with data, tools, and workflows**. Instead of just prompting a model, it lets you build full applications such as:

* Chatbots with memory
* Document question-answering systems
* Autonomous agents that can use tools (APIs, databases, etc.)
* Retrieval-augmented generation (RAG) pipelines

---

## ⚙️ Core Concepts

### 1. Models

LangChain integrates with many LLM providers (like OpenAI, Anthropic, etc.), letting you switch models easily.

### 2. Prompts

It helps you structure and reuse prompts with templates, making outputs more consistent.

### 3. Chains

A **chain** is a sequence of steps combining prompts, models, and logic.
Example: user input → prompt → LLM → formatted output.

### 4. Memory

Adds **context persistence**, so apps can “remember” past interactions in conversations.

### 5. Tools & Agents

Agents can decide which tools to use dynamically. For example:

* Search the web
* Query a database
* Run code""", metadata={"source": "doc1.txt"}),
    Document(page_content="""Imagine building a chatbot that answers questions about your company’s documents:

1. Upload documents
2. Convert them into embeddings
3. Store them in a vector database
4. Use LangChain to retrieve relevant chunks
5. Feed them into an LLM for accurate answers

This is called **RAG (Retrieval-Augmented Generation)**—one of LangChain’s most popular patterns.

---

## 🧰 Tech Stack Around LangChain

* Vector DBs: Pinecone, FAISS, Weaviate
* LLM APIs: OpenAI, Anthropic
* Frameworks: Python, JavaScript
""", metadata={"source": "doc2.txt"}),
    Document(page_content="This is the third document.", metadata={"source": "doc3.txt"}),
]

embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vector_Store = Chroma.from_documents(
    documents= docs,
    embedding= embedding_model, 
    persist_directory="chroma-db"
    )
results = vector_Store.similarity_search("what is langchain", k=2)

for i, doc in enumerate(results):
    print(f"\nResult {i+1}:")
    print(doc.page_content)

retriver = vector_Store.as_retriever()
docs= retriver.invoke("what is langchain")
print(docs[0].page_content)