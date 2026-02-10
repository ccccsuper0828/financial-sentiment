"""
FinBERT Encoder Module
======================
Domain-specific BERT backbone pre-trained on financial text.
Provides contextual embeddings for downstream classification.
"""

import torch
import torch.nn as nn
from transformers import AutoModel

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class FinBERTEncoder(nn.Module):
    """
    FinBERT encoder with selective layer freezing.
    
    ProsusAI/finbert is a BERT-base model further pre-trained on a large 
    financial communication corpus (TRC2-financial), making it especially 
    suitable for financial sentiment analysis.
    """
    
    def __init__(self, model_name=None, freeze_layers=None):
        super().__init__()
        model_name = model_name or config.BACKBONE_MODEL
        freeze_layers = freeze_layers if freeze_layers is not None else config.FREEZE_BACKBONE_LAYERS
        
        self.bert = AutoModel.from_pretrained(model_name, output_attentions=True)
        self.hidden_size = self.bert.config.hidden_size
        
        # Freeze embedding and first N transformer layers
        if freeze_layers > 0:
            for param in self.bert.embeddings.parameters():
                param.requires_grad = False
            for i in range(min(freeze_layers, len(self.bert.encoder.layer))):
                for param in self.bert.encoder.layer[i].parameters():
                    param.requires_grad = False
            
            trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
            total = sum(p.numel() for p in self.parameters())
            print(f"[INFO] FinBERT: Frozen {freeze_layers}/{len(self.bert.encoder.layer)} layers")
            print(f"       Trainable params: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")
    
    def forward(self, input_ids, attention_mask):
        """
        Args:
            input_ids: (batch_size, seq_len)
            attention_mask: (batch_size, seq_len)
        
        Returns:
            last_hidden_state: (batch_size, seq_len, hidden_size)
            cls_output: (batch_size, hidden_size)
            attentions: tuple of (batch_size, num_heads, seq_len, seq_len)
        """
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=True,
        )
        
        last_hidden_state = outputs.last_hidden_state   # (B, L, H)
        cls_output = last_hidden_state[:, 0, :]          # (B, H)
        attentions = outputs.attentions                   # tuple of (B, heads, L, L)
        
        return last_hidden_state, cls_output, attentions
