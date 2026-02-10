"""
Multi-Scale Feature Extraction Module
======================================
Extracts features at multiple scales from BERT hidden states:
  1. CLS token (global sentence representation)
  2. Learnable Attention Pooling (weighted average of all tokens)
  3. Max Pooling (captures strongest activations)

These are fused via a learned gating mechanism.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class AttentionPooling(nn.Module):
    """Learnable attention-weighted pooling over token embeddings."""
    
    def __init__(self, hidden_dim):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )
    
    def forward(self, hidden_states, attention_mask):
        """
        Args:
            hidden_states: (B, L, H)
            attention_mask: (B, L)
        Returns:
            pooled: (B, H)
            weights: (B, L) — attention weights for interpretability
        """
        # Compute attention scores
        scores = self.attention(hidden_states).squeeze(-1)  # (B, L)
        
        # Mask padding tokens
        scores = scores.masked_fill(attention_mask == 0, float("-inf"))
        weights = F.softmax(scores, dim=-1)  # (B, L)
        
        # Weighted sum
        pooled = torch.bmm(weights.unsqueeze(1), hidden_states).squeeze(1)  # (B, H)
        
        return pooled, weights


class MultiScaleFeatureExtractor(nn.Module):
    """
    Extracts and fuses features from multiple pooling strategies.
    
    Innovation: Instead of just using CLS token, we combine three 
    complementary views of the sentence and learn their optimal fusion.
    """
    
    def __init__(self, hidden_dim=None, dropout=None):
        super().__init__()
        hidden_dim = hidden_dim or config.HIDDEN_DIM
        dropout = dropout or config.DROPOUT
        
        self.attention_pool = AttentionPooling(hidden_dim)
        
        # Gating mechanism to fuse three feature views
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.output_dim = hidden_dim
    
    def forward(self, hidden_states, cls_output, attention_mask):
        """
        Args:
            hidden_states: (B, L, H) from BERT
            cls_output: (B, H) CLS token output
            attention_mask: (B, L)
        
        Returns:
            fused: (B, H) — fused multi-scale feature vector
            attn_weights: (B, L) — attention weights for CoT reasoning
        """
        # Strategy 1: CLS token
        feat_cls = cls_output  # (B, H)
        
        # Strategy 2: Attention pooling
        feat_attn, attn_weights = self.attention_pool(hidden_states, attention_mask)  # (B, H)
        
        # Strategy 3: Max pooling (mask padding before max)
        mask_expanded = attention_mask.unsqueeze(-1).expand_as(hidden_states)
        hidden_masked = hidden_states.masked_fill(mask_expanded == 0, float("-inf"))
        feat_max = hidden_masked.max(dim=1).values  # (B, H)
        
        # Concatenate and fuse with gating
        concat = torch.cat([feat_cls, feat_attn, feat_max], dim=-1)  # (B, 3H)
        fused = self.gate(concat)  # (B, H)
        fused = self.layer_norm(fused + feat_cls)  # residual connection with CLS
        
        return fused, attn_weights
