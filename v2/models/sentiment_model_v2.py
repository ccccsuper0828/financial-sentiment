"""
FinSentiment-MoE V2: Full Model Assembly
=========================================
Enhanced architecture with three innovations:

  Input Text
      │
      ▼
  ┌──────────────────────────────┐
  │  FinBERT Encoder V2          │
  │  • output ALL hidden states  │
  │  • Layer-Wise Attention      │
  │    Fusion (LAAF)             │   ← Innovation 1
  │  • partial freeze            │
  └───────────┬──────────────────┘
              │
              ▼
  ┌──────────────────────────────┐
  │  Multi-Scale Feature          │
  │  Extraction (same as V1)      │
  │  • CLS token                  │
  │  • Attention Pooling          │
  │  • Max Pooling                │
  │  → Gated Fusion               │
  └───────────┬──────────────────┘
              │
       ┌──────┴──────┐
       │              │
       ▼              ▼
  ┌─────────┐  ┌──────────────┐
  │ MoE Head│  │ Projection   │
  │(same V1)│  │ Head (128-d) │  ← Innovation 2 (SupCon)
  └────┬────┘  └──────┬───────┘
       │              │
       ▼              ▼
    Logits      Projected Features
                 (for SupCon Loss)

  Training: forward x2 → R-Drop KL loss  ← Innovation 3
"""

import torch
import torch.nn as nn
from transformers import AutoModel

# V2 internal modules
from .layer_attention_fusion import LayerAttentionFusion

# Reuse original modules (unchanged)
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from models.multi_scale_attention import MultiScaleFeatureExtractor
from models.moe_head import MoEClassificationHead

from v2 import config_v2


class FinBERTEncoderV2(nn.Module):
    """
    FinBERT encoder V2 with Layer-Wise Adaptive Attention Fusion.
    
    Key difference from V1:
      - Outputs ALL hidden states (not just the last layer)
      - Applies learnable layer fusion to combine all 13 layers
      - Returns fused representation that captures multi-level linguistic features
    """
    
    def __init__(self, model_name=None, freeze_layers=None):
        super().__init__()
        model_name = model_name or config_v2.BACKBONE_MODEL
        freeze_layers = freeze_layers if freeze_layers is not None else config_v2.FREEZE_BACKBONE_LAYERS
        
        self.bert = AutoModel.from_pretrained(
            model_name,
            output_attentions=True,
            output_hidden_states=True,  # ← Key difference: output ALL layers
        )
        self.hidden_size = self.bert.config.hidden_size
        
        # Innovation 1: Layer-Wise Attention Fusion
        num_hidden = self.bert.config.num_hidden_layers + 1  # +1 for embedding layer
        self.layer_fusion = LayerAttentionFusion(
            num_layers=num_hidden,
            hidden_dim=self.hidden_size,
        )
        
        # Freeze lower layers (same strategy as V1)
        if freeze_layers > 0:
            for param in self.bert.embeddings.parameters():
                param.requires_grad = False
            for i in range(min(freeze_layers, len(self.bert.encoder.layer))):
                for param in self.bert.encoder.layer[i].parameters():
                    param.requires_grad = False
            
            trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
            total = sum(p.numel() for p in self.parameters())
            print(f"[INFO] FinBERT V2: Frozen {freeze_layers}/{len(self.bert.encoder.layer)} layers")
            print(f"       Trainable params: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")
            print(f"       Layer Attention Fusion: {num_hidden} layers → learned weighted sum")
    
    def forward(self, input_ids, attention_mask):
        """
        Returns:
            fused_hidden: (B, L, H) — layer-fused hidden states
            cls_output:   (B, H)    — CLS token from fused representation
            attentions:   tuple of (B, heads, L, L) — attention matrices
        """
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=True,
            output_hidden_states=True,
        )
        
        all_hidden_states = outputs.hidden_states   # tuple of 13 × (B, L, H)
        attentions = outputs.attentions              # tuple of 12 × (B, heads, L, L)
        
        # Apply layer fusion (Innovation 1)
        fused_hidden = self.layer_fusion(all_hidden_states)  # (B, L, H)
        cls_output = fused_hidden[:, 0, :]                    # (B, H)
        
        return fused_hidden, cls_output, attentions


class FinSentimentMoEModelV2(nn.Module):
    """
    FinSentiment-MoE V2: Financial Sentiment Analysis with
    Layer-Wise Fusion + Multi-Scale Attention + MoE + Contrastive Learning.
    
    Innovations over V1:
      1. LAAF — fuses ALL BERT layers via learned attention weights
      2. Projection Head — maps features to a 128-d space for SupCon loss
      3. Model supports R-Drop (dual forward pass) at the training level
    """
    
    def __init__(self, model_name=None, freeze_layers=None,
                 num_experts=None, top_k=None):
        super().__init__()
        
        # V2 Encoder with Layer Fusion
        self.encoder = FinBERTEncoderV2(
            model_name=model_name,
            freeze_layers=freeze_layers,
        )
        
        hidden_dim = self.encoder.hidden_size
        
        # Multi-scale feature extraction (reuse from V1)
        self.feature_extractor = MultiScaleFeatureExtractor(hidden_dim=hidden_dim)
        
        # MoE classification head (reuse from V1)
        self.moe_head = MoEClassificationHead(
            input_dim=hidden_dim,
            num_experts=num_experts,
            top_k=top_k,
        )
        
        # Innovation 2: Projection head for Supervised Contrastive Learning
        proj_dim = config_v2.SUPCON_PROJ_DIM
        self.projection_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, proj_dim),
        )
    
    def forward(self, input_ids, attention_mask):
        """
        Args:
            input_ids:      (B, L) token IDs
            attention_mask:  (B, L) attention mask
        
        Returns:
            dict with:
                - logits:             (B, C) classification logits
                - fused_features:     (B, proj_dim) projected features for SupCon
                - gate_probs:         (B, E) expert gating probabilities
                - load_balance_loss:  scalar auxiliary loss
                - attention_weights:  (B, L) token attention weights
                - bert_attentions:    tuple of BERT attention matrices
        """
        # Encode with FinBERT V2 (layer fusion)
        hidden_states, cls_output, bert_attentions = self.encoder(
            input_ids, attention_mask
        )
        
        # Multi-scale feature extraction
        fused_features, attn_weights = self.feature_extractor(
            hidden_states, cls_output, attention_mask
        )
        
        # MoE classification
        logits, gate_probs, lb_loss = self.moe_head(fused_features)
        
        # Projection for contrastive learning
        projected = self.projection_head(fused_features)
        
        return {
            "logits": logits,
            "fused_features": projected,        # For SupCon (Innovation 2)
            "raw_features": fused_features,     # Pre-projection features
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
    
    def get_layer_weights(self):
        """Return learned layer fusion weights for analysis."""
        return self.encoder.layer_fusion.get_layer_weights()
