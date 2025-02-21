from flask import Flask, request, jsonify, render_template
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import os
import fitz

# โหลดโมเดล SentenceTransformer
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

# ฟังก์ชันดึงข้อความจากไฟล์ PDF
def extract_text_from_pdfs(data_dir='data'):
    documents = []
    for file_name in os.listdir(data_dir):
        if file_name.endswith('.pdf'):
            file_path = os.path.join(data_dir, file_name)
            with fitz.open(file_path) as pdf_doc:
                text = ''
                for page in pdf_doc:
                    text += page.get_text()
                documents.extend(text.split("\n"))
    return [doc.strip() for doc in documents if doc.strip()]

# ฟังก์ชันสร้างดัชนี FAISS
def create_faiss_index(documents):
    embeddings = embedding_model.encode(documents)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings))
    return index

# ฟังก์ชันค้นหาข้อมูลจากดัชนี FAISS
def search(query_embedding, index, k=5):
    D, I = index.search(np.array([query_embedding]), k)
    return I, D

# ฟังก์ชันในการเลือกข้อความที่เกี่ยวข้องจากเอกสาร
def get_relevant_answer(query, relevant_docs):
    query_embedding = embedding_model.encode([query])[0]
    relevant_scores = []

    for doc in relevant_docs:
        doc_embedding = embedding_model.encode([doc])[0]
        cosine_sim = np.dot(query_embedding, doc_embedding) / (
            np.linalg.norm(query_embedding) * np.linalg.norm(doc_embedding)
        )
        relevant_scores.append(cosine_sim)

    best_index = np.argmax(relevant_scores)
    return relevant_docs[best_index]

# สร้างดัชนีจากเอกสารในโฟลเดอร์ data
documents = extract_text_from_pdfs('data')
index = create_faiss_index(documents)

# สร้างแอป Flask และตั้งค่าเส้นทาง Static
app = Flask(__name__, static_folder='static', template_folder='templates')

# เส้นทางหลักสำหรับหน้าแรก
@app.route('/')
def home():
    return render_template('index.html')

# เส้นทางสำหรับ API แชท
@app.route('/chat', methods=['POST'])
def chat():
    query = request.json['query']
    
    query_embedding = embedding_model.encode([query])[0]
    indices, _ = search(query_embedding, index, k=5)
    
    relevant_docs = [documents[i] for i in indices[0]]
    print("Relevant Documents:", relevant_docs)
    
    best_answer = get_relevant_answer(query, relevant_docs)
    
    return jsonify({'answer': best_answer})

if __name__ == '__main__':
    app.run(port=5000, debug=True)
