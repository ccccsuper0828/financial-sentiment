"""
V2 Configuration
================
Extends original config with innovation-specific hyperparameters.

Innovation 1 — Layer-Wise Adaptive Attention Fusion (LAAF)
Innovation 2 — Supervised Contrastive Learning (SupCon)
Innovation 3 — R-Drop Regularization
"""

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *  # Inherit ALL original config

# ========================== Innovation 1: Layer-Wise Attention Fusion ==========================
LAYER_FUSION_ENABLED = True
# BERT-base has 12 transformer layers + 1 embedding layer = 13 hidden states
NUM_BERT_HIDDEN_LAYERS = 13

# ========================== Innovation 2: Supervised Contrastive Learning ==========================
SUPCON_ENABLED = True
SUPCON_TEMPERATURE = 0.07   # temperature for contrastive similarity
SUPCON_WEIGHT = 0.1         # λ for SupCon loss in total loss
SUPCON_PROJ_DIM = 128       # projection head output dimension

# ========================== Innovation 3: R-Drop Regularization ==========================
RDROP_ENABLED = True
RDROP_ALPHA = 1.0           # α for symmetric KL divergence loss
