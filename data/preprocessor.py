"""
Text Preprocessor Module
========================
Handles text cleaning and tokenization for financial news sentiment analysis.
"""

import re
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.model_selection import train_test_split

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class TextPreprocessor:
    """
    Lightweight text preprocessor for financial news.
    
    Note: We do NOT aggressively remove stopwords or lemmatize because
    FinBERT (our backbone) benefits from the original sentence structure.
    We only do minimal cleaning.
    """
    
    # Financial domain patterns
    CURRENCY_PATTERN = re.compile(r'(EUR|USD|GBP|JPY|CNY)\s*[\d,.]+')
    PERCENTAGE_PATTERN = re.compile(r'[\d,.]+\s*%')
    NUMBER_PATTERN = re.compile(r'\b\d+[\d,.]*\b')
    
    @staticmethod
    def clean_text(text):
        """
        Minimal text cleaning that preserves financial context.
        """
        if not isinstance(text, str):
            return ""
        
        # Remove URLs
        text = re.sub(r'http\S+|www\.\S+', '', text)
        
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)
        
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    @staticmethod
    def extract_financial_features(text):
        """
        Extract binary financial features from text for auxiliary input.
        
        Returns:
            dict with feature flags
        """
        features = {
            "has_currency": bool(TextPreprocessor.CURRENCY_PATTERN.search(text)),
            "has_percentage": bool(TextPreprocessor.PERCENTAGE_PATTERN.search(text)),
            "has_numbers": bool(TextPreprocessor.NUMBER_PATTERN.search(text)),
            "has_increase_words": bool(re.search(
                r'\b(increase|rise|grew|growth|gain|up|higher|surge|improve|profit)\b', 
                text, re.IGNORECASE
            )),
            "has_decrease_words": bool(re.search(
                r'\b(decrease|fall|fell|decline|drop|down|lower|loss|cut|reduce)\b', 
                text, re.IGNORECASE
            )),
            "text_length": len(text.split()),
        }
        return features
    
    @staticmethod
    def process_dataframe(df):
        """
        Process the merged dataframe: clean text and add features.
        
        Args:
            df: DataFrame with columns ['text', 'sentiment']
        
        Returns:
            Processed DataFrame
        """
        df = df.copy()
        
        # Clean text
        df["clean_text"] = df["text"].apply(TextPreprocessor.clean_text)
        
        # Remove empty
        df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)
        
        # Add numerical label
        df["label"] = df["sentiment"].map(config.LABEL2ID)
        
        # Extract financial features
        features = df["clean_text"].apply(TextPreprocessor.extract_financial_features)
        feature_df = pd.DataFrame(features.tolist())
        df = pd.concat([df, feature_df], axis=1)
        
        return df
    
    @staticmethod
    def split_data(df, test_size=None, val_size=None, seed=None):
        """
        Stratified train/val/test split.
        
        Returns:
            (train_df, val_df, test_df)
        """
        test_size = test_size or config.TEST_SIZE
        val_size = val_size or config.VAL_SIZE
        seed = seed or config.RANDOM_SEED
        
        # First split: train+val vs test
        train_val_df, test_df = train_test_split(
            df, test_size=test_size, random_state=seed,
            stratify=df["label"]
        )
        
        # Second split: train vs val
        relative_val_size = val_size / (1 - test_size)
        train_df, val_df = train_test_split(
            train_val_df, test_size=relative_val_size, random_state=seed,
            stratify=train_val_df["label"]
        )
        
        train_df = train_df.reset_index(drop=True)
        val_df = val_df.reset_index(drop=True)
        test_df = test_df.reset_index(drop=True)
        
        print(f"[INFO] Data split: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
        for split_name, split_df in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
            dist = dict(Counter(split_df["sentiment"]))
            print(f"       {split_name}: {dist}")
        
        return train_df, val_df, test_df
