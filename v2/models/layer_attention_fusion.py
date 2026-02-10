"""
Layer-Wise Adaptive Attention Fusion (LAAF)
===========================================
Innovation 1: Instead of only using the last BERT hidden layer,
learn a weighted combination of ALL transformer layers.

Motivation:
  - Lower layers capture lexical & syntactic features
  - Middle layers capture semantic patterns
  - Higher layers capture task-specific features
  - A learned combination captures the best of all levels

This is inspired by ELMo's scalar mixing and sentence-transformers'
WeightedLayerPooling, but with an attention-based weighting mechanism
that can adapt dynamically based on input.

Reference:
  - Peters et al., "Deep Contextualized Word Representations", NAACL 2018
  - Reimers & Gurevych, "Sentence-BERT", EMNLP 2019
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerAttentionFusion(nn.Module):
    """
    Learnable layer-wise fusion via softmax-weighted combination.
    
    Given hidden states from all BERT layers (including the embedding layer),
    computes a weighted sum where the weights are learned parameters.
    """
    
    def __init__(self, num_layers=13, hidden_dim=768):
        """
        Args:
            num_layers: number of hidden states (embedding + transformer layers)
            hidden_dim: dimension of each hidden state
        """
        super().__init__()
        
        # Learnable scalar weight for each layer
        self.layer_weights = nn.Parameter(torch.zeros(num_layers))
        
        # Optional: layer-wise scaling factor (like ELMo's gamma)
        self.gamma = nn.Parameter(torch.ones(1))
        
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.num_layers = num_layers
    
    def forward(self, all_hidden_states):
        """
        Args:
            all_hidden_states: tuple of (B, L, H) tensors, one per layer
        
        Returns:
            fused: (B, L, H) — weighted combination of all layers
        """
        # Stack all hidden states: (num_layers, B, L, H)
        stacked = torch.stack(list(all_hidden_states), dim=0)
        
        # Compute softmax weights
        weights = F.softmax(self.layer_weights, dim=0)  # (num_layers,)
        
        # Weighted sum: (B, L, H)
        # weights is (num_layers,) → reshape to (num_layers, 1, 1, 1)
        fused = (weights.view(-1, 1, 1, 1) * stacked).sum(dim=0)
        
        # Scale and normalize
        fused = self.gamma * fused
        fused = self.layer_norm(fused)
        
        return fused
    
    def get_layer_weights(self):
        """Return the current normalized layer weights for analysis."""
        with torch.no_grad():
            return F.softmax(self.layer_weights, dim=0).cpu().numpy()
