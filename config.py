"""
FinSentiment-MoE-CoT: Financial News Sentiment Analysis
=======================================================
Global configuration and hyperparameters for the project.

Architecture: FinBERT + Multi-Scale Attention + Mixture-of-Experts + Chain-of-Thought
"""

import os
import torch

# ========================== Paths ==========================
# Google Colab / Drive path
PROJECT_ROOT = "/content/drive/MyDrive/financialsentiment/financialsentiment"
DATA_DIR = os.path.join(PROJECT_ROOT, "FinancialPhraseBank")
ALL_DATA_CSV = os.path.join(PROJECT_ROOT, "all-data.csv")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
FIGURE_DIR = os.path.join(OUTPUT_DIR, "figures")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)

# ========================== Device ==========================
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

# ========================== Label Mapping ==========================
LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
NUM_CLASSES = 3

# ========================== Model ==========================
# FinBERT backbone (ProsusAI/finbert is a BERT model pre-trained on financial text)
BACKBONE_MODEL = "ProsusAI/finbert"
HIDDEN_DIM = 768            # FinBERT hidden dimension
FREEZE_BACKBONE_LAYERS = 8  # Freeze first N transformer layers (out of 12)

# Multi-Scale Attention
USE_MULTI_SCALE = True
POOL_STRATEGIES = ["cls", "attention", "max"]  # feature extraction strategies

# Mixture of Experts
NUM_EXPERTS = 4
TOP_K_EXPERTS = 2
EXPERT_HIDDEN_MULT = 2
MOE_LOAD_BALANCE_WEIGHT = 0.01  # auxiliary loss for load balancing

# ========================== Training Defaults ==========================
MAX_SEQ_LENGTH = 128
BATCH_SIZE = 32
LEARNING_RATE = 2e-5
NUM_EPOCHS = 15
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
DROPOUT = 0.1

# Loss function: "cross_entropy", "focal", "label_smoothing"
LOSS_FUNCTION = "focal"
FOCAL_ALPHA = 1.0
FOCAL_GAMMA = 2.0
LABEL_SMOOTHING = 0.1

# ========================== Data ==========================
TEST_SIZE = 0.15
VAL_SIZE = 0.10
RANDOM_SEED = 42
USE_HF_SUPPLEMENT = True  # whether to load HuggingFace supplementary dataset

# ========================== Chain-of-Thought ==========================
COT_ENABLED = True
COT_TOP_K_TOKENS = 10     # number of top-attention tokens to highlight
COT_CONFIDENCE_THRESHOLD = 0.7  # threshold for high-confidence predictions

# ========================== Experiment Grid ==========================
# For ablation studies required by the assignment
EXPERIMENT_LEARNING_RATES = [1e-3, 1e-4, 1e-5, 1e-6]
EXPERIMENT_BATCH_SIZES = [8, 16, 32, 64, 128]
EXPERIMENT_LOSS_FUNCTIONS = ["cross_entropy", "focal"]
EXPERIMENT_EPOCHS = 10  # reduced epochs for grid experiments
