from rank_bm25 import BM25Okapi
import pandas as pd
import pickle
import os

class KeywordSearch:
    def __init__(self, corpus=None):
        if corpus is not None:
            self.bm25 = BM25Okapi(corpus)
            self.corpus_size = len(corpus)

    def search(self, tokenized_query, n=5):
        # Returns a list of scores for all documents
        scores = self.bm25.get_scores(tokenized_query)
        return scores

    def save_model(self, filepath):
        with open(filepath, 'wb') as f:
            pickle.dump(self.bm25, f)
        print(f"BM25 model saved to {filepath}")

    def load_model(self, filepath):
        with open(filepath, 'rb') as f:
            self.bm25 = pickle.load(f)
        print(f"BM25 model loaded from {filepath}")

if __name__ == "__main__":
    # Test path
    input_file = r"C:\Users\Vaibhav\Desktop\test\data\processed\subreddits_processed.csv"
    model_file = r"C:\Users\Vaibhav\Desktop\test\models\bm25.pkl"
    
    if os.path.exists(input_file):
        df = pd.read_csv(input_file)
        tokenized_corpus = [doc.split() for doc in df['cleaned_text'].astype(str).tolist()]
        
        ks = KeywordSearch(tokenized_corpus)
        ks.save_model(model_file)
    else:
        print(f"Error: {input_file} not found. Run preprocessor first.")
        
def tokenize_query(query):
    # Simple tokenization matching preprocessor
    return query.lower().split()
