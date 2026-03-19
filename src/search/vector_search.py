import faiss
import numpy as np
import os
import pandas as pd

class VectorSearch:
    def __init__(self, dimension):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)  # Inner Product (for Cosine Similarity if normalized)
        # self.index = faiss.IndexFlatL2(dimension)  # L2 distance

    def build_index(self, embeddings):
        # Normalize for cosine similarity
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)
        print(f"FAISS index built with {self.index.ntotal} vectors.")

    def search(self, query_vector, k=5):
        # Normalize query vector
        faiss.normalize_L2(query_vector)
        distances, indices = self.index.search(query_vector, k)
        return distances[0], indices[0]

    def save_index(self, filepath):
        faiss.write_index(self.index, filepath)
        print(f"FAISS index saved to {filepath}")

    def load_index(self, filepath):
        self.index = faiss.read_index(filepath)
        print(f"FAISS index loaded from {filepath}")

if __name__ == "__main__":
    # Test path
    embeddings_file = r"C:\Users\Vaibhav\Desktop\test\models\embeddings.npy"
    index_file = r"C:\Users\Vaibhav\Desktop\test\models\faiss.index"
    
    if os.path.exists(embeddings_file):
        embeddings = np.load(embeddings_file).astype('float32')
        dimension = embeddings.shape[1]
        
        vs = VectorSearch(dimension)
        vs.build_index(embeddings)
        vs.save_index(index_file)
    else:
        print(f"Error: {embeddings_file} not found. Run embedder first.")
