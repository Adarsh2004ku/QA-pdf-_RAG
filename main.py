import streamlit as st
from dotenv import load_dotenv
import os

load_dotenv()

# ---- LangChain imports ----
from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

# ---- UI ----
st.set_page_config(page_title="PDF RAG Chatbot")
st.title("📄 Chat with your PDF")

# ---- Upload PDF ----
uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file is not None:

    # ---- Save file only once ----
    if "file_uploaded" not in st.session_state:
        with open("temp.pdf", "wb") as f:
            f.write(uploaded_file.read())
        st.session_state.file_uploaded = True

    st.success("PDF uploaded successfully!")

    # ---- Build vector store ONLY ONCE ----
    if "vector_store" not in st.session_state:

        with st.spinner("Processing PDF... (only once) ⏳"):
            loader = PyPDFLoader("temp.pdf")
            docs = loader.load()

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=300,   # smaller = faster
                chunk_overlap=50
            )
            docs = splitter.split_documents(docs)

            # ---- FAST embeddings (no local model download) ----
            embedding_model = MistralAIEmbeddings()

            vector_store = Chroma.from_documents(
                documents=docs,
                embedding=embedding_model
            )

            st.session_state.vector_store = vector_store

    # ---- Retriever ----
    retriever = st.session_state.vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 2,              # faster
            "fetch_k": 5,
            "lambda_mult": 0.5
        }
    )

    # ---- LLM (cache it) ----
    if "llm" not in st.session_state:
        st.session_state.llm = ChatMistralAI(
            model="mistral-small-latest",
            temperature=0.7
        )

    llm = st.session_state.llm

    # ---- Prompt ----
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You MUST answer ONLY from the given context.\n"
         "If answer is not in context, say: 'I don't know'.\n\nContext:\n{context}"),
        ("human", "{question}")
    ])

    # ---- User Input ----
    query = st.text_input("Ask a question about your PDF:")

    if query:
        with st.spinner("Thinking... 🤔"):
            retrieved_docs = retriever.invoke(query)

            context = "\n\n".join([doc.page_content for doc in retrieved_docs])

            final_prompt = prompt.format_messages(
                context=context,
                question=query
            )

            response = llm.invoke(final_prompt)

        st.subheader("📌 Answer")
        st.write(response.content)

        # ---- Show sources ----
        with st.expander("📚 Sources"):
            for i, doc in enumerate(retrieved_docs):
                st.write(f"**Chunk {i+1}:** {doc.page_content[:300]}")