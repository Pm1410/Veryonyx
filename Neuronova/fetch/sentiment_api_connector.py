import requests
import pandas as pd
from datetime import datetime
import os

os.chdir(r"/home/prateek/Code/personal/Veryonyx/Neuronova")

SAVE_PATH = "data/processed/sentiment_scores.csv"

def fetch_fear_greed_index():
    """
    Fetches the Bitcoin Fear & Greed Index from alternative.me API.
    Returns a normalized float [0, 1] where 1 = extreme greed.
    """
    try:
        response = requests.get("https://api.alternative.me/fng/?limit=1&format=json")
        data = response.json()["data"][0]
        score = int(data["value"])
        normalized = score / 100.0
        return {
            "timestamp": datetime.utcnow(),
            "score": normalized,
            "text": data["value_classification"]
        }
    except Exception as e:
        print(f"Error fetching sentiment: {e}")
        return None

def save_sentiment_score(score_dict):
    """
    Appends the sentiment score to CSV file.
    """
    if score_dict:
        df = pd.DataFrame([{
            "timestamp": score_dict["timestamp"],
            "score": score_dict["score"],
            "text": score_dict["text"]
        }])
        if os.path.exists(SAVE_PATH):
            df.to_csv(SAVE_PATH, mode='a', header=False, index=False)
        else:
            df.to_csv(SAVE_PATH, index=False)
        print(f"✅ Sentiment saved: {score_dict['score']} ({score_dict['text']})")

def run_sentiment_fetcher():
    score = fetch_fear_greed_index()
    save_sentiment_score(score)

if __name__ == "__main__":
    run_sentiment_fetcher()
