import fitz  # PyMuPDF
import os

def extract_text_from_pdfs(data_dir='data'):
    documents = []
    for file_name in os.listdir(data_dir):
        if file_name.endswith('.pdf'):
            file_path = os.path.join(data_dir, file_name)
            with fitz.open(file_path) as pdf_doc:
                text = ''
                for page in pdf_doc:
                    text += page.get_text()
                documents.append(text)
    return documents
