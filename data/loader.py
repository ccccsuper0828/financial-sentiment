"""
Data Loader Module
==================
Loads and merges data from three sources:
  1. FinancialPhraseBank (local .txt files)
  2. all-data.csv (Kaggle dataset)
  3. HuggingFace supplementary dataset (Daniel-ML/sentiment-analysis-for-financial-news-v2)
"""

import os
import pandas as pd
import numpy as np
from collections import Counter
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def load_financial_phrase_bank(agreement_level="75Agree"):
    """
    Load FinancialPhraseBank dataset at the specified agreement level.
    
    Args:
        agreement_level: One of "AllAgree", "75Agree", "66Agree", "50Agree"
    
    Returns:
        pd.DataFrame with columns ['text', 'sentiment']
    """
    filepath = os.path.join(config.DATA_DIR, f"Sentences_{agreement_level}.txt")
    
    if not os.path.exists(filepath):
        print(f"[WARNING] File not found: {filepath}")
        return pd.DataFrame(columns=["text", "sentiment"])
    
    texts, sentiments = [], []
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if "@" in line:
                # Format: sentence@sentiment
                parts = line.rsplit("@", 1)
                if len(parts) == 2:
                    texts.append(parts[0].strip())
                    sentiments.append(parts[1].strip().lower())
    
    df = pd.DataFrame({"text": texts, "sentiment": sentiments})
    print(f"[INFO] Loaded FinancialPhraseBank ({agreement_level}): {len(df)} samples")
    print(f"       Distribution: {dict(Counter(df['sentiment']))}")
    return df


def load_all_data_csv():
    """
    Load the all-data.csv file (Kaggle sentiment analysis for financial news).
    
    Returns:
        pd.DataFrame with columns ['text', 'sentiment']
    """
    if not os.path.exists(config.ALL_DATA_CSV):
        print(f"[WARNING] File not found: {config.ALL_DATA_CSV}")
        return pd.DataFrame(columns=["text", "sentiment"])
    
    df = pd.read_csv(
        config.ALL_DATA_CSV,
        names=["sentiment", "text"],
        encoding="utf-8",
        encoding_errors="replace",
    )
    df["sentiment"] = df["sentiment"].str.strip().str.lower()
    df["text"] = df["text"].astype(str).str.strip()
    
    print(f"[INFO] Loaded all-data.csv: {len(df)} samples")
    print(f"       Distribution: {dict(Counter(df['sentiment']))}")
    return df


def load_hf_supplement():
    """
    Load supplementary dataset from HuggingFace:
    Daniel-ML/sentiment-analysis-for-financial-news-v2
    
    Returns:
        pd.DataFrame with columns ['text', 'sentiment']
    """
    try:
        from datasets import load_dataset
        ds = load_dataset("Daniel-ML/sentiment-analysis-for-financial-news-v2")
        
        rows = []
        for split in ds:
            split_data = ds[split]
            for item in split_data:
                # Adapt column names as needed
                text = item.get("text") or item.get("sentence") or item.get("news") or ""
                label = item.get("label") or item.get("sentiment") or ""
                
                # Map numeric labels if necessary
                if isinstance(label, int):
                    label_map = {0: "negative", 1: "neutral", 2: "positive"}
                    label = label_map.get(label, "neutral")
                
                rows.append({"text": str(text).strip(), "sentiment": str(label).strip().lower()})
        
        df = pd.DataFrame(rows)
        print(f"[INFO] Loaded HuggingFace supplement: {len(df)} samples")
        print(f"       Distribution: {dict(Counter(df['sentiment']))}")
        return df
    
    except Exception as e:
        print(f"[WARNING] Could not load HuggingFace dataset: {e}")
        return pd.DataFrame(columns=["text", "sentiment"])


def load_all_data(use_hf=None):
    """
    Load and merge all data sources with deduplication.
    
    Args:
        use_hf: Whether to include HuggingFace supplement. Defaults to config.USE_HF_SUPPLEMENT
    
    Returns:
        pd.DataFrame with columns ['text', 'sentiment', 'source']
    """
    if use_hf is None:
        use_hf = config.USE_HF_SUPPLEMENT
    
    dfs = []
    
    # Source 1: FinancialPhraseBank (use 75% agreement for balance of quality and quantity)
    df_fpb = load_financial_phrase_bank("75Agree")
    df_fpb["source"] = "FinancialPhraseBank"
    dfs.append(df_fpb)
    
    # Source 2: all-data.csv
    df_csv = load_all_data_csv()
    df_csv["source"] = "all-data.csv"
    dfs.append(df_csv)
    
    # Source 3: HuggingFace supplement
    if use_hf:
        df_hf = load_hf_supplement()
        df_hf["source"] = "HuggingFace"
        dfs.append(df_hf)
    
    # Merge
    df_all = pd.concat(dfs, ignore_index=True)
    
    # Clean up: ensure valid sentiments only
    valid_sentiments = {"positive", "neutral", "negative"}
    df_all = df_all[df_all["sentiment"].isin(valid_sentiments)].reset_index(drop=True)
    
    # Drop duplicates based on text
    before_dedup = len(df_all)
    df_all = df_all.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
    after_dedup = len(df_all)
    
    print(f"\n[INFO] === Merged Dataset ===")
    print(f"       Total before dedup: {before_dedup}")
    print(f"       Total after dedup:  {after_dedup}")
    print(f"       Distribution: {dict(Counter(df_all['sentiment']))}")
    print(f"       Sources: {dict(Counter(df_all['source']))}")
    
    return df_all
