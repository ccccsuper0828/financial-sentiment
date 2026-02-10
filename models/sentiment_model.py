"""
Full Model Assembly: FinSentiment-MoE
=====================================
Combines all components into the complete model:

  Input Text
      │
      ▼
  ┌─────────────────┐
  │  FinBERT Encoder │  (domain-specific pre-trained backbone)
  │  (partial freeze)│
  └────────┬────────┘
           │
           ▼
  ┌─────────────────────────┐
  │ Multi-Scale Feature      │
  │ Extraction               │
  │  • CLS token             │
  │  • Attention Pooling     │
  │  • Max Pooling           │
  │  → Gated Fusion          │
  └────────┬────────────────┘
           │
           ▼
  ┌─────────────────────────┐
  │ Mixture of Experts Head  │
  │  • Router Network        │
  │  • Top-K Expert Selection│
  │  • Weighted Combination  │
  │  → Classification        │
  └────────┬────────────────┘
           │
           ▼
   Sentiment Logits + 
   Attention Weights (for CoT)
"""

import torch
import torch.nn as nn

from .finbert_encoder import FinBERTEncoder
from .multi_scale_attention import MultiScaleFeatureExtractor
from .moe_head import MoEClassificationHead

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class FinSentimentMoEModel(nn.Module):
    """
    FinSentiment-MoE: Financial Sentiment Analysis with 
    Multi-Scale Attention and Mixture of Experts.
    
    Architecture Innovations:
    1. FinBERT backbone — domain-specific pre-training on financial text
    2. Multi-Scale Feature Extraction — captures sentence-level features 
       from multiple perspectives (CLS, attention pool, max pool)
    3. Gated Fusion — learns optimal combination of feature views
    4. Mixture of Experts — sparse expert routing for specialized processing
    5. Attention-based interpretability — provides token-level importance 
       for Chain-of-Thought reasoning
    """
    
    def __init__(self, model_name=None, freeze_layers=None, 
                 num_experts=None, top_k=None):
        super().__init__()
        
        # Backbone encoder
        self.encoder = FinBERTEncoder(
            model_name=model_name,
            freeze_layers=freeze_layers,
        )
        
        hidden_dim = self.encoder.hidden_size
        
        # Multi-scale feature extraction
        self.feature_extractor = MultiScaleFeatureExtractor(hidden_dim=hidden_dim)
        
        # MoE classification head
        self.moe_head = MoEClassificationHead(
            input_dim=hidden_dim,
            num_experts=num_experts,
            top_k=top_k,
        )
    
    def forward(self, input_ids, attention_mask):
        """
        Args:
            input_ids: (B, L) token IDs
            attention_mask: (B, L) attention mask
        
        Returns:
            dict with:
                - logits: (B, C) classification logits
                - gate_probs: (B, E) expert gating probabilities
                - load_balance_loss: scalar auxiliary loss
                - attention_weights: (B, L) token attention weights
                - bert_attentions: tuple of BERT attention matrices
        """
        # Encode with FinBERT
        hidden_states, cls_output, bert_attentions = self.encoder(
            input_ids, attention_mask
        )
        
        # Multi-scale feature extraction
        fused_features, attn_weights = self.feature_extractor(
            hidden_states, cls_output, attention_mask
        )
        
        # MoE classification
        logits, gate_probs, lb_loss = self.moe_head(fused_features)
        
        return {
            "logits": logits,
            "gate_probs": gate_probs,
            "load_balance_loss": lb_loss,
            "attention_weights": attn_weights,
            "bert_attentions": bert_attentions,
        }
    
    def count_parameters(self):
        """Count trainable and total parameters."""
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return trainable, total
