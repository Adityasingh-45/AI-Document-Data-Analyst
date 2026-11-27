
from dotenv import load_dotenv
load_dotenv()

import uuid

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq

from rag.document_loader import load_data




def build_retriever(file_path):

    documents = load_data(file_path)

    if not documents:
        raise ValueError("No content found in document.")

    print("Document loaded successfully!")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No document chunks created.")

    print(f"Total chunks created: {len(chunks)}")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_database = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=f"document_{uuid.uuid4().hex}",
        persist_directory="./chroma_db"
    )

    print("Vector database created successfully!")

    retriever = vector_database.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )

    return retriever


def answer_question(retriever, user_question, history):

    system_prompt = """
    You are an intelligent and helpful AI tutor.

    Answer questions ONLY using the provided document context.

    If the answer is not available in the document, respond:

    "I have no information about this in the provided document."

    Do not guess or use external knowledge.

    DOCUMENT CONTEXT:
    {context}
    """

    model = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.3
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="history"),
        ("user", "{user}")
    ])

    chain = prompt | model | StrOutputParser()

    retriever_docs = retriever.invoke(user_question)

    context = ""

    for doc in retriever_docs:
        context += doc.page_content + "\n\n"

    results = chain.invoke({
        "history": history,
        "user": user_question,
        "context": context
    })

    return results


def run_rag(file_path):

    retriever = build_retriever(file_path)

    history = []

    print("\nDocument Chatbot Activated!")

    while True:

        user = input("\nAsk your question (exit to stop): ")

        if user.lower() in ["exit", "break"]:
            print("Thanks for using the chatbot!")
            break

        results = answer_question(
            retriever,
            user,
            history
        )

        history.append(HumanMessage(content=user))
        history.append(AIMessage(content=results))

        print("\nAI Response:", results)
