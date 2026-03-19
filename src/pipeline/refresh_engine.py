import os
import sys
import pandas as pd
import numpy as np
import logging

# Add src to path
sys.path.append(os.path.join(os.getcwd(), 'src'))

from preprocessing.preprocessor import Preprocessor
from embeddings.embedder import Embedder
from search.vector_search import VectorSearch
from search.keyword_search import KeywordSearch

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s: %(message)s')
log = logging.getLogger("refresh_engine")

def run_full_refresh(raw_input_path=None):
    """
    Combined pipeline to update the Recommendation Engine with NEW data.
    Works for both Option A (Big Data) and Option B (Live API).
    """
    if raw_input_path is None:
        # Check both potential sources
        live_api_path = r"C:\Users\Vaibhav\Desktop\test\data\raw\subreddits_live_api.csv"
        big_data_path = r"C:\Users\Vaibhav\Desktop\test\data\raw\subreddits_merged.csv"
        
        if os.path.exists(live_api_path):
            raw_input_path = live_api_path
        elif os.path.exists(big_data_path):
            raw_input_path = big_data_path
        else:
            log.error("No raw data found! Run either 'fetch_real_data.py' or 'big_data_processor.py' first.")
            return

    proc_path = r"C:\Users\Vaibhav\Desktop\test\data\processed\subreddits_processed.csv"
    model_dir = r"C:\Users\Vaibhav\Desktop\test\models"
    
    log.info(f"--- 🛠 Phase 1: Preprocessing {os.path.basename(raw_input_path)} ---")
    pre = Preprocessor()
    df = pre.process_csv(raw_input_path, proc_path)
    
    log.info("--- 🧠 Phase 2: Generating Semantic Embeddings (AI Training) ---")
    emb = Embedder()
    texts = df['cleaned_text'].astype(str).tolist()
    embeddings = emb.generate_embeddings(texts)
    emb.save_embeddings(df, embeddings, model_dir)
    
    log.info("--- ⚡ Phase 3: Building FAISS Search Index ---")
    vs = VectorSearch(dimension=embeddings.shape[1])
    vs.build_index(embeddings.astype('float32'))
    vs.save_index(os.path.join(model_dir, "faiss.index"))
    
    log.info("--- 🔍 Phase 4: Building BM25 Keyword Model ---")
    tokenized_corpus = [doc.split() for doc in df['cleaned_text'].astype(str).tolist()]
    ks = KeywordSearch(tokenized_corpus)
    ks.save_model(os.path.join(model_dir, "bm25.pkl"))
    
    log.info("--- ✅ REFRESH COMPLETE: The engine is now updated with new data! ---")
    print("\nRestart your uvicorn server to see the changes.")

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else None
    run_full_refresh(path)
