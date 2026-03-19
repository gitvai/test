import numpy as np
import pandas as pd

class HybridRanker:
    def __init__(self, vector_search, keyword_search, metadata_df):
        self.vector_search = vector_search
        self.keyword_search = keyword_search
        self.metadata_df = metadata_df

    def rrf(self, rank_lists, k=60):
        """
        Reciprocal Rank Fusion: RRFscore(d) = sum(1 / (k + rank(d, r)))
        """
        scores = {}
        for rank_list in rank_lists:
            # Each rank_list is a list of indices in order of relevance
            for rank, idx in enumerate(rank_list):
                if idx not in scores:
                    scores[idx] = 0
                scores[idx] += 1.0 / (k + rank + 1)
        
        # Sort and return
        sorted_indices = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
        return sorted_indices, [scores[idx] for idx in sorted_indices]

    def rank(self, query, query_vector, top_n=10, semantic_weight=0.65, keyword_weight=0.20, engagement_weight=0.15):
        # 1. Semantic search (FAISS)
        # Get more than top_n to allow for re-ranking
        semantic_scores, semantic_idx = self.vector_search.search(query_vector, k=min(50, len(self.metadata_df)))
        
        # 2. Keyword scoring (BM25)
        tokenized_query = query.lower().split()
        bm25_scores = self.keyword_search.search(tokenized_query)
        
        # 3. Combine scores for the top candidates
        # We'll look at the union of top semantic and top keyword results
        keyword_idx = np.argsort(bm25_scores)[::-1][:50]
        candidate_indices = list(set(semantic_idx.tolist()) | set(keyword_idx.tolist()))
        
        final_results = []
        
        # Min-Max Normalize BM25 and Engagement for combination
        max_bm25 = np.max(bm25_scores) if np.max(bm25_scores) > 0 else 1.0
        max_subs = np.log1p(self.metadata_df['subscribers'].max())
        
        for idx in candidate_indices:
            # Semantic Score (already normalized to 0-1 if using Cosine/Normalized IP)
            # Find the score in semantic_scores if it exists
            s_score = 0
            if idx in semantic_idx:
                s_pos = np.where(semantic_idx == idx)[0][0]
                s_score = semantic_scores[s_pos]
            
            # Keyword Score (Normalized BM25)
            k_score = bm25_scores[idx] / max_bm25
            
            # Engagement Score (Log Subscribers Normalized)
            subs = self.metadata_df.iloc[idx]['subscribers']
            e_score = np.log1p(subs) / max_subs
            
            # Final Weighted Formula
            total_score = (semantic_weight * s_score) + \
                          (keyword_weight * k_score) + \
                          (engagement_weight * e_score)
            
            final_results.append({
                'index': idx,
                'score': total_score,
                'semantic_score': s_score,
                'keyword_score': k_score,
                'engagement_score': e_score
            })
            
        # Sort by total score
        final_results = sorted(final_results, key=lambda x: x['score'], reverse=True)[:top_n]
        
        # Prepare output dataframe
        top_indices = [res['index'] for res in final_results]
        results_df = self.metadata_df.iloc[top_indices].copy()
        results_df['score'] = [res['score'] for res in final_results]
        results_df['semantic_score'] = [res['semantic_score'] for res in final_results]
        results_df['keyword_score'] = [res['keyword_score'] for res in final_results]
        results_df['engagement_score'] = [res['engagement_score'] for res in final_results]
        
        return results_df[['display_name', 'title', 'subscribers', 'score', 'semantic_score', 'keyword_score', 'engagement_score']]

if __name__ == "__main__":
    print("Hybrid Ranker defined.")
