import os
import sys
import pandas as pd
import numpy as np

# Add src to python path
sys.path.append(os.path.join(os.getcwd(), 'src'))

from preprocessing.preprocessor import Preprocessor
from embeddings.embedder import Embedder
from search.vector_search import VectorSearch
from search.keyword_search import KeywordSearch

def main():
    raw_path = r"C:\Users\Vaibhav\Desktop\test\data\raw\subreddits_sample.csv"
    proc_path = r"C:\Users\Vaibhav\Desktop\test\data\processed\subreddits_processed.csv"
    embed_path = r"C:\Users\Vaibhav\Desktop\test\models\embeddings.npy"
    index_path = r"C:\Users\Vaibhav\Desktop\test\models\faiss.index"
    bm25_path = r"C:\Users\Vaibhav\Desktop\test\models\bm25.pkl"

    print("--- Phase 2: Preprocessing ---")
    pre = Preprocessor()
    df = pre.process_csv(raw_path, proc_path)
    
    print("\n--- Phase 3: Embedding Engine ---")
    emb = Embedder()
    texts = df['cleaned_text'].astype(str).tolist()
    embeddings = emb.generate_embeddings(texts)
    emb.save_embeddings(df, embeddings, r"C:\Users\Vaibhav\Desktop\test\models")
    
    print("\n--- Phase 4: Vector Search (FAISS) ---")
    vs = VectorSearch(dimension=embeddings.shape[1])
    vs.build_index(embeddings.astype('float32'))
    vs.save_index(index_path)
    
    print("\n--- Phase 5: Keyword Search (BM25) ---")
    tokenized_corpus = [doc.split() for doc in df['cleaned_text'].astype(str).tolist()]
    ks = KeywordSearch(tokenized_corpus)
    ks.save_model(bm25_path)
    
    print("\nBootstrapping Complete. Engine is ready for Phase 7: API Layer.")

if __name__ == "__main__":
    main()
