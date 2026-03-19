import praw
import pandas as pd
import os
import requests
from dotenv import load_dotenv

# Load credentials from .env
load_dotenv()

def fetch_from_pushshift(query="machine learning", limit=100):
    """
    Option C: Fetching historical data using the Pushshift API.
    As requested: https://api.pushshift.io/reddit/search/comment/
    """
    print(f"--- 📮 Fetching historical metadata from Pushshift for: {query} ---")
    url = f"https://api.pushshift.io/reddit/search/comment/?q={query}&size={limit}"
    
    try:
        response = requests.get(url)
        if response.status_code != 200:
            print(f"--- ⚠️ Pushshift API Error: {response.status_code} (Might require Auth) ---")
            return []
            
        data = response.json().get('data', [])
        results = []
        for item in data:
            results.append({
                "display_name": item.get('subreddit'),
                "title": f"Historical Match: {query}",
                "public_description": item.get('body', '')[:200],
                "subscribers": 0, # Pushshift doesn't always provide live subscriber counts
                "over18": False
            })
        return results
    except Exception as e:
        print(f"--- ⚠️ Pushshift exception: {e} ---")
        return []

def fetch_top_subreddits(limit=1000, category="popular"):
    """
    Option B: Real-time, manageable data collection via Reddit API.
    Fetches the top subreddits in the 'popular' category.
    """
    client_id = os.getenv("REDDIT_CLIENT_ID")
    client_secret = os.getenv("REDDIT_CLIENT_SECRET")
    
    if not client_id or not client_secret:
        print("--- ❌ Error: Reddit API credentials missing ---")
        print("Please set REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET in your .env file.")
        return None
        
    reddit = praw.Reddit(
        client_id=client_id,
        client_secret=client_secret,
        user_agent=os.getenv("REDDIT_USER_AGENT", "Subreddit Recommendation Engine v1.0")
    )
    
    data = []
    print(f"--- 🚀 Fetching top {limit} subreddits ({category}) ---")
    
    try:
        # PRAW fetcher
        if category == "popular":
            iterator = reddit.subreddits.popular(limit=limit)
        elif category == "new":
            iterator = reddit.subreddits.new(limit=limit)
        else:
            iterator = reddit.subreddits.default(limit=limit)
            
        for i, sub in enumerate(iterator):
            # We want communities with actual descriptions for better AI matching
            desc = sub.public_description or sub.description or ""
            if len(desc) < 20: continue # Skip very empty subreddits
                
            data.append({
                "display_name": sub.display_name,
                "title": sub.title,
                "public_description": desc,
                "subscribers": sub.subscribers,
                "over18": sub.over18,
                "created_utc": sub.created_utc
            })
            
            if (i+1) % 100 == 0:
                print(f"✅ Progress: Fetched {i+1} subreddits...")
                
    except Exception as e:
        print(f"--- ⚠️ API Error: {e} ---")
        if len(data) == 0: return None
        
    df = pd.DataFrame(data)
    # Deduplicate
    df = df.drop_duplicates(subset=["display_name"])
    
    output_path = r"C:\Users\Vaibhav\Desktop\test\data\raw\subreddits_live_api.csv"
    df.to_csv(output_path, index=False)
    print(f"--- ✅ Successfully saved {len(df)} subreddits to {output_path} ---")
    return output_path

if __name__ == "__main__":
    # Recommended to fetch ~2000 for a good search variety
    fetch_top_subreddits(limit=2000)
