from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import os

# โหลดโมเดล SentenceTransformer
model = SentenceTransformer('all-MiniLM-L6-v2')

def create_embeddings(documents, index_file='embeddings/faiss_index.bin'):
    # ตรวจสอบว่าโฟลเดอร์ 'embeddings' มีอยู่หรือไม่ ถ้าไม่มีก็สร้างใหม่
    os.makedirs('embeddings', exist_ok=True)

    # แปลงข้อความเป็นเวกเตอร์
    embeddings = model.encode(documents)
    dimension = embeddings.shape[1]

    # สร้างดัชนี FAISS สำหรับการค้นหาเวกเตอร์
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings))

    # บันทึกดัชนี FAISS ลงไฟล์
    faiss.write_index(index, index_file)
    print(f"FAISS index created and saved to {index_file}")

# ทดสอบการทำงาน
if __name__ == '__main__':
    documents = ["ทดสอบเอกสาร 1", "ข้อมูล AI และ Machine Learning", "การพัฒนา Chatbot ด้วย RAG"]
    create_embeddings(documents)
