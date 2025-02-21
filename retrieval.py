import faiss
import numpy as np

index_file = 'embeddings/faiss_index.bin'
index = faiss.read_index(index_file)

def search(query_embedding, k=5):
    distances, indices = index.search(np.array([query_embedding]), k)
    return indices[0], distances[0]
