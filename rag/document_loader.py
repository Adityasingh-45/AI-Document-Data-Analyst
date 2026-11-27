
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader
)


def load_data(file_path):

    if file_path.lower().endswith(".pdf"):
        data = PyPDFLoader(file_path)

    elif file_path.lower().endswith(".docx"):
        data = Docx2txtLoader(file_path)

    elif file_path.lower().endswith(".txt"):
        data = TextLoader(file_path, encoding="utf-8")

    else:
        raise ValueError("Unsupported document format")

    return data.load()
