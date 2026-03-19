from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import pandas as pd
import numpy as np
import os
import uvicorn

# Import components
from src.preprocessing.preprocessor import Preprocessor
from src.embeddings.embedder import Embedder
from src.search.vector_search import VectorSearch
from src.search.keyword_search import KeywordSearch
from src.ranking.hybrid_ranker import HybridRanker

app = FastAPI(title="Subreddit Recommendation Engine", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Globals for the engine
ENGINE = {
    "metadata": None,
    "embedder": None,
    "vector_search": None,
    "keyword_search": None,
    "hybrid_ranker": None,
    "clicks": {}, # Phase 8: {query: {subreddit_name: count}}
    "cache": {},  # Phase 9: {query: results}
    "profiles": {} # Phase 11: {user_id: [sub1_idx, sub2_idx...]}
}

# Paths (Relative for portability)
PROCESS_PATH = os.path.join("data", "processed", "subreddits_processed.csv")
EMBED_PATH = os.path.join("models", "embeddings.npy")
INDEX_PATH = os.path.join("models", "faiss.index")
BM25_PATH = os.path.join("models", "bm25.pkl")

@app.on_event("startup")
async def load_engine():
    print("Initializing Subreddit Recommendation Engine...")
    
    # Load metadata
    if not os.path.exists(PROCESS_PATH):
        raise Exception(f"Processed metadata not found at {PROCESS_PATH}. Run preprocessor first.")
    
    metadata = pd.read_csv(PROCESS_PATH)
    ENGINE["metadata"] = metadata
    
    # Load embeddings for personalization and recommendations
    if os.path.exists(EMBED_PATH):
        ENGINE["embeddings"] = np.load(EMBED_PATH).astype('float32')
    else:
        ENGINE["embeddings"] = None
    
    # Load embedder
    embedder = Embedder()
    ENGINE["embedder"] = embedder
    
    # Load / Build Vector Search
    if os.path.exists(INDEX_PATH):
        vs = VectorSearch(dimension=384) # Default for all-MiniLM-L6-v2
        vs.load_index(INDEX_PATH)
        ENGINE["vector_search"] = vs
    else:
        print("Vector index not found. Building from embeddings...")
        if ENGINE["embeddings"] is not None:
            vs = VectorSearch(dimension=ENGINE["embeddings"].shape[1])
            vs.build_index(ENGINE["embeddings"])
            ENGINE["vector_search"] = vs
        else:
            raise Exception(f"Embeddings not found at {EMBED_PATH}. Run embedder first.")
            
    # Load / Build Keyword Search
    ks = KeywordSearch()
    if os.path.exists(BM25_PATH):
        ks.load_model(BM25_PATH)
        ENGINE["keyword_search"] = ks
    else:
        print("Keyword model not found. Building from metadata...")
        tokenized_corpus = [doc.split() for doc in metadata['cleaned_text'].astype(str).tolist()]
        ks = KeywordSearch(tokenized_corpus)
        ENGINE["keyword_search"] = ks
        
    # Initialize Hybrid Ranker
    ENGINE["hybrid_ranker"] = HybridRanker(ENGINE["vector_search"], ENGINE["keyword_search"], ENGINE["metadata"])
    print("Engine ready.")

class Subreddit(BaseModel):
    display_name: str
    title: str
    subscribers: int
    score: float
    semantic_score: float = 0
    keyword_score: float = 0
    engagement_score: float = 0

class ClickData(BaseModel):
    query: str
    subreddit: str
    user_id: str = "guest"

# Simple Query Expansion (Phase 11)
EXPANSIONS = {
    "coding": ["programming", "developer", "software", "code"],
    "ai": ["machine learning", "neural networks", "deep learning", "artificial intelligence"],
    "tech": ["technology", "gadgets", "innovation"]
}

def expand_query(query):
    query_lower = query.lower()
    expanded = [query_lower]
    for key, values in EXPANSIONS.items():
        if key in query_lower:
            expanded.extend(values)
    return " ".join(list(set(expanded)))

def get_user_vector(user_id):
    """
    Phase 11: Compute user embedding/profile based on interaction history.
    """
    if user_id not in ENGINE["profiles"] or ENGINE["embeddings"] is None:
        return None
    
    indices = ENGINE["profiles"][user_id]
    if not indices:
        return None
        
    # Average of clicked subreddit embeddings
    user_vec = np.mean(ENGINE["embeddings"][indices], axis=0)
    # Normalize
    user_vec = user_vec / (np.linalg.norm(user_vec) + 1e-10)
    return user_vec.reshape(1, -1)

@app.get("/search", response_model=list[Subreddit])
def search_subreddits(q: str = Query(..., min_length=1), k: int = 10, user_id: str = "guest", use_cache: bool = True):
    """
    Hybrid search for subreddits based on a query.
    Phase 9: Includes query caching.
    Phase 11: Includes simple query expansion and User Personalization.
    Phase 8: Includes click-based feedback boosting.
    """
    if not ENGINE["hybrid_ranker"]:
        raise HTTPException(status_code=500, detail="Engine not initialized.")
    
    cache_key = f"{q}_{user_id}"
    
    # 1. Check Cache
    if use_cache and cache_key in ENGINE["cache"]:
        return ENGINE["cache"][cache_key]
        
    # 2. Query Expansion (Phase 11)
    expanded_q = expand_query(q)
    
    # 3. Generate query embedding
    query_vector = ENGINE["embedder"].generate_embeddings([expanded_q])
    
    # 4. Perform ranking (Get top 100 to allow for personalization re-ranking)
    results_df = ENGINE["hybrid_ranker"].rank(q, query_vector, top_n=max(k*2, 100))
    
    # 5. Personalization (Phase 11)
    user_vector = get_user_vector(user_id)
    if user_vector is not None:
        def personalize_score(row):
            sub_name = row['display_name']
            sub_idx = ENGINE["metadata"][ENGINE["metadata"]['display_name'] == sub_name].index[0]
            sub_embedding = ENGINE["embeddings"][sub_idx].reshape(1, -1)
            # Cosine similarity to user profile
            pers_score = np.dot(user_vector, sub_embedding.T)[0][0]
            # Add weight for personalization (0.2)
            return row['score'] + (0.2 * pers_score)
            
        results_df['score'] = results_df.apply(personalize_score, axis=1)

    # 6. Feedback Boosting (Phase 8) - Shared across guests (Global CTR)
    if q in ENGINE["clicks"]:
        click_data = ENGINE["clicks"][q]
        def boost_score(row):
            sub_name = row['display_name']
            if sub_name in click_data:
                return row['score'] + (0.1 * click_data[sub_name])
            return row['score']
        
        results_df['score'] = results_df.apply(boost_score, axis=1)

    results_df = results_df.sort_values(by='score', ascending=False)
    final_results = results_df.head(k).to_dict(orient="records")
    
    # 7. Store in Cache
    ENGINE["cache"][cache_key] = final_results
    
    return final_results

@app.post("/click")
def register_click(data: ClickData):
    """
    Phase 8: Track global clicks.
    Phase 11: Update User Profiles.
    """
    q = data.query
    sub = data.subreddit
    uid = data.user_id
    
    # Update global click CTR
    if q not in ENGINE["clicks"]:
        ENGINE["clicks"][q] = {}
    if sub not in ENGINE["clicks"][q]:
        ENGINE["clicks"][q][sub] = 0
    ENGINE["clicks"][q][sub] += 1
    
    # Update User Profile (Phase 11)
    if uid not in ENGINE["profiles"]:
        ENGINE["profiles"][uid] = []
    
    sub_meta = ENGINE["metadata"][ENGINE["metadata"]['display_name'] == sub]
    if not sub_meta.empty:
        ENGINE["profiles"][uid].append(sub_meta.index[0])
    
    # Clear cache for this query since the ranking will change
    # We clear based on query, we'd need more complex strategy for specific user_id
    # But for simplicity, we clear everything starting with q
    ENGINE["cache"] = {k: v for k, v in ENGINE["cache"].items() if not k.startswith(f"{q}_")}
        
    return {"status": "success", "query": q, "clicked": sub, "user": uid}

@app.get("/recommend", response_model=list[Subreddit])
def recommend_subreddits(subreddit: str = Query(..., min_length=1), k: int = 10):
    """
    Recommend subreddits similar to a given subreddit.
    """
    if not ENGINE["metadata"] is not None:
         raise HTTPException(status_code=500, detail="Engine not initialized.")
         
    # Find the subreddit metadata
    sub_meta = ENGINE["metadata"][ENGINE["metadata"]['display_name'].str.lower() == subreddit.lower()]
    if sub_meta.empty:
        raise HTTPException(status_code=404, detail="Subreddit not found.")
        
    idx = sub_meta.index[0]
    
    # For content-based recommendation, we can just use the vector search with its embedding
    # Get all embeddings
    embeddings = np.load(EMBED_PATH).astype('float32')
    sub_vector = embeddings[idx].reshape(1, -1)
    
    # We use search but skip the first one (itself)
    results = ENGINE["hybrid_ranker"].rank(sub_meta.iloc[0]['display_name'], sub_vector, top_n=k+1)
    
    # Filter out itself
    results = results[results['display_name'].str.lower() != subreddit.lower()]
    
    return results.head(k).to_dict(orient="records")

@app.get("/", response_class=HTMLResponse)
def get_frontend():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.get("/health")
def health_check():
    return {"status": "healthy", "engine": "Subreddit Recommendation Engine"}

if __name__ == "__main__":
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
