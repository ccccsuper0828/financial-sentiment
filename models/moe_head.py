"""
Mixture of Experts (MoE) Classification Head
=============================================
Implements a sparse Mixture of Experts layer for the classification head.

Each expert specializes in different aspects of financial sentiment:
  - Expert handling positive financial indicators (profit growth, etc.)
  - Expert handling negative signals (losses, layoffs, etc.)
  - Expert handling neutral/factual statements
  - Expert handling complex/ambiguous cases

A learned gating network routes each sample to the top-K most relevant experts.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class SwiGLU(nn.Module):
    """SwiGLU activation function (used in LLaMA, PaLM, etc.)."""
    
    def __init__(self, dim):
        super().__init__()
        self.W = nn.Linear(dim, dim, bias=False)
        self.V = nn.Linear(dim, dim, bias=False)
    
    def forward(self, x):
        return F.silu(self.W(x)) * self.V(x)


class Expert(nn.Module):
    """
    Single expert: a small feed-forward network with SwiGLU activation.
    """
    
    def __init__(self, input_dim, hidden_mult=None, dropout=None):
        super().__init__()
        hidden_mult = hidden_mult or config.EXPERT_HIDDEN_MULT
        dropout = dropout or config.DROPOUT
        
        hidden_dim = input_dim * hidden_mult
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            SwiGLU(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, input_dim),
        )
    
    def forward(self, x):
        return self.net(x)


class MoEClassificationHead(nn.Module):
    """
    Mixture of Experts classification head with top-K routing.
    
    Innovation points:
      1. Sparse expert routing — only top-K experts are activated per sample
      2. Load balancing loss — encourages even utilization of all experts
      3. Expert diversity — each expert learns to specialize through competition
    """
    
    def __init__(self, input_dim=None, num_experts=None, top_k=None, 
                 num_classes=None, dropout=None):
        super().__init__()
        input_dim = input_dim or config.HIDDEN_DIM
        num_experts = num_experts or config.NUM_EXPERTS
        top_k = top_k or config.TOP_K_EXPERTS
        num_classes = num_classes or config.NUM_CLASSES
        dropout = dropout or config.DROPOUT
        
        self.num_experts = num_experts
        self.top_k = top_k
        
        # Gating / Router network
        self.router = nn.Linear(input_dim, num_experts)
        
        # Expert networks
        self.experts = nn.ModuleList([
            Expert(input_dim) for _ in range(num_experts)
        ])
        
        # Final classifier
        self.classifier = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Dropout(dropout),
            nn.Linear(input_dim, num_classes),
        )
    
    def forward(self, x):
        """
        Args:
            x: (B, D) — input feature vector
        
        Returns:
            logits: (B, num_classes) — classification logits
            gate_probs: (B, num_experts) — gating probabilities for analysis
            load_balance_loss: scalar — auxiliary loss for expert load balancing
        """
        batch_size = x.size(0)
        
        # Router computes gate scores
        gate_logits = self.router(x)                          # (B, E)
        gate_probs = F.softmax(gate_logits, dim=-1)           # (B, E)
        
        # Select top-K experts
        topk_vals, topk_idx = torch.topk(gate_probs, self.top_k, dim=-1)  # (B, K)
        
        # Normalize top-K weights
        topk_weights = topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-8)  # (B, K)
        
        # Compute expert outputs (sparse computation)
        expert_output = torch.zeros_like(x)  # (B, D)
        for k in range(self.top_k):
            expert_indices = topk_idx[:, k]   # (B,)
            weights = topk_weights[:, k:k+1]  # (B, 1)
            
            # Process each expert
            for expert_id in range(self.num_experts):
                mask = (expert_indices == expert_id)
                if mask.any():
                    expert_input = x[mask]
                    expert_out = self.experts[expert_id](expert_input)
                    expert_output[mask] += weights[mask] * expert_out
        
        # Add residual connection
        combined = x + expert_output  # (B, D)
        
        # Classify
        logits = self.classifier(combined)  # (B, C)
        
        # Compute load balancing loss (encourages equal expert usage)
        # fraction of tokens routed to each expert
        expert_usage = gate_probs.mean(dim=0)  # (E,)
        # ideal uniform distribution
        target_usage = torch.ones_like(expert_usage) / self.num_experts
        load_balance_loss = F.mse_loss(expert_usage, target_usage)
        
        return logits, gate_probs, load_balance_loss
