from langchain_community.document_loaders import PyPDFLoader
import os

def load_pdfs(uploaded_files):

    documents = []

    os.makedirs("uploaded_pdfs", exist_ok=True)

    for uploaded_file in uploaded_files:

        file_path = os.path.join(
            "uploaded_pdfs",
            uploaded_file.name
        )

        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        loader = PyPDFLoader(file_path)

        documents.extend(loader.load())

    return documents
