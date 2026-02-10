"""
PyTorch Dataset Module
======================
Custom Dataset and DataLoader creation for the sentiment model.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from transformers import AutoTokenizer
from collections import Counter

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class FinSentimentDataset(Dataset):
    """
    PyTorch Dataset for financial sentiment analysis.
    Tokenizes text using the FinBERT tokenizer and returns tensors.
    """
    
    def __init__(self, texts, labels, tokenizer=None, max_length=None):
        """
        Args:
            texts: list of text strings
            labels: list of integer labels
            tokenizer: HuggingFace tokenizer (loads default if None)
            max_length: max sequence length for tokenization
        """
        self.texts = texts
        self.labels = labels
        self.max_length = max_length or config.MAX_SEQ_LENGTH
        
        if tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(config.BACKBONE_MODEL)
        else:
            self.tokenizer = tokenizer
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = int(self.labels[idx])
        
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
            return_attention_mask=True,
        )
        
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.long),
        }


def create_dataloaders(train_df, val_df, test_df, tokenizer=None, 
                       batch_size=None, num_workers=0):
    """
    Create DataLoaders for train, validation, and test sets.
    
    Args:
        train_df, val_df, test_df: DataFrames with 'clean_text' and 'label' columns
        tokenizer: HuggingFace tokenizer
        batch_size: batch size (defaults to config.BATCH_SIZE)
        num_workers: number of data loading workers
    
    Returns:
        (train_loader, val_loader, test_loader)
    """
    batch_size = batch_size or config.BATCH_SIZE
    
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(config.BACKBONE_MODEL)
    
    train_dataset = FinSentimentDataset(
        texts=train_df["clean_text"].tolist(),
        labels=train_df["label"].tolist(),
        tokenizer=tokenizer,
    )
    val_dataset = FinSentimentDataset(
        texts=val_df["clean_text"].tolist(),
        labels=val_df["label"].tolist(),
        tokenizer=tokenizer,
    )
    test_dataset = FinSentimentDataset(
        texts=test_df["clean_text"].tolist(),
        labels=test_df["label"].tolist(),
        tokenizer=tokenizer,
    )
    
    # === Weighted sampling to handle class imbalance ===
    label_counts = Counter(train_df["label"].tolist())
    total_train = len(train_df)
    class_weights = {c: total_train / count for c, count in label_counts.items()}
    sample_weights = [class_weights[l] for l in train_df["label"].tolist()]
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=total_train,
        replacement=True,
    )
    
    print(f"[INFO] Class imbalance handling: WeightedRandomSampler")
    print(f"       Class counts: {dict(sorted(label_counts.items()))}")
    print(f"       Class weights: { {config.ID2LABEL[c]: f'{w:.2f}' for c, w in sorted(class_weights.items())} }")
    
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, sampler=sampler,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    
    print(f"[INFO] DataLoaders created: batch_size={batch_size}")
    print(f"       Train batches: {len(train_loader)}, Val batches: {len(val_loader)}, Test batches: {len(test_loader)}")
    
    return train_loader, val_loader, test_loader
