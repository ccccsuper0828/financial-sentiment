# Financial Sentiment Analysis with FinBERT-MoE-CoT

> **Deep Learning-Based Financial News Sentiment Classification & Monitoring System**

A modular, research-grade sentiment analysis system for financial news, built with **FinBERT + Multi-Scale Attention + Mixture of Experts (MoE) + Chain-of-Thought Reasoning**. Includes an enhanced **V2** variant with three additional innovations: Layer-Wise Adaptive Attention Fusion, Supervised Contrastive Learning, and R-Drop Regularization.

---

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [V1 vs V2 Comparison](#v1-vs-v2-comparison)
- [Datasets](#datasets)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Module Details](#module-details)
  - [Data Pipeline](#data-pipeline)
  - [Model Architecture (V1)](#model-architecture-v1)
  - [V2 Innovations](#v2-innovations)
  - [Training](#training)
  - [Evaluation & Visualization](#evaluation--visualization)
  - [Chain-of-Thought Reasoning](#chain-of-thought-reasoning)
- [Experiment Design](#experiment-design)
- [Configuration](#configuration)
- [Results](#results)
- [References](#references)

---

## Architecture Overview

### V1 — Base Architecture

```
Input Text
    │
    ▼
┌───────────────────────────┐
│  FinBERT Encoder          │  ProsusAI/finbert (financial domain pre-trained)
│  • Partial layer freeze   │  Freeze first 8/12 transformer layers
│    (8/12 layers frozen)   │
└───────────┬───────────────┘
            │
            ▼
┌───────────────────────────┐
│  Multi-Scale Feature      │  Three complementary pooling strategies:
│  Extraction               │    1. CLS token (global representation)
│  • CLS + Attn Pool + Max  │    2. Attention Pooling (learned token weighting)
│  → Gated Fusion           │    3. Max Pooling (strongest activations)
│                           │  Fused via learned gating mechanism
└───────────┬───────────────┘
            │
            ▼
┌───────────────────────────┐
│  Mixture of Experts Head  │  4 SwiGLU experts, Top-2 routing
│  • Router Network         │  Load balancing loss for even utilization
│  • Top-K Expert Selection │  Residual connection to input features
│  → Classification         │
└───────────┬───────────────┘
            │
            ▼
  Sentiment Logits (negative / neutral / positive)
  + Attention Weights (for Chain-of-Thought reasoning)
```

### V2 — Enhanced Architecture (3 Innovations)

```
Input Text
    │
    ▼
┌─────────────────────────────────────┐
│  FinBERT Encoder V2                 │
│  • output ALL 13 hidden states      │
│  • Layer-Wise Adaptive Attention    │  ← Innovation 1: LAAF
│    Fusion (13 layers → learned      │
│    weighted sum via softmax)        │
└───────────┬─────────────────────────┘
            │
            ▼
┌─────────────────────────────────────┐
│  Multi-Scale Feature Extraction     │  (same as V1)
│  + Gated Fusion                     │
└───────────┬─────────────────────────┘
            │
      ┌─────┴─────┐
      │            │
      ▼            ▼
┌──────────┐ ┌─────────────────┐
│ MoE Head │ │ Projection Head │  ← Innovation 2: SupCon
│ (same V1)│ │ (768 → 128-d)   │
└────┬─────┘ └──────┬──────────┘
     │              │
     ▼              ▼
  Logits     Projected Features
             (for SupCon Loss)

Training: forward ×2 → R-Drop KL Loss   ← Innovation 3: R-Drop
```

**V2 Total Loss:**

$$\mathcal{L}_{total} = \mathcal{L}_{cls} + \alpha \cdot \mathcal{L}_{RDrop} + \beta \cdot \mathcal{L}_{SupCon} + \gamma \cdot \mathcal{L}_{balance}$$

Where:
- $\mathcal{L}_{cls}$: Class-weighted Focal Loss (average of two forward passes)
- $\mathcal{L}_{RDrop}$: Symmetric KL divergence between two forward passes ($\alpha = 1.0$)
- $\mathcal{L}_{SupCon}$: Supervised Contrastive Loss on projected features ($\beta = 0.1, \tau = 0.07$)
- $\mathcal{L}_{balance}$: MoE load balancing loss ($\gamma = 0.01$)

---

## V1 vs V2 Comparison

| Feature | V1 (Base) | V2 (Enhanced) |
|---------|-----------|---------------|
| BERT Layers | Last layer only | All 13 layers (LAAF) |
| Feature Space | Classification only | + Contrastive embedding space |
| Regularization | Dropout only | Dropout + R-Drop KL consistency |
| Loss Function | Focal Loss | Focal + SupCon + R-Drop + LB |
| Class Imbalance | Focal + Weighted Sampler | Same + enhanced feature separation |
| Entry Notebook | `main.ipynb` | `main_v2.ipynb` |

---

## Datasets

This project uses three complementary datasets for financial news sentiment analysis:

### 1. FinancialPhraseBank
- **Description**: 4,846 English financial news sentences annotated by 16 domain experts
- **Source**: [Malo et al. (2014)](https://huggingface.co/datasets/financial_phrasebank)
- **Local path**: `FinancialPhraseBank/`
- **Format**: `sentence@sentiment` in `.txt` files (50%, 66%, 75%, 100% agreement levels)
- **Agreement level used**: 75% (balance of quality and quantity)
- **Download**: https://huggingface.co/datasets/financial_phrasebank

### 2. all-data.csv (Kaggle Financial News Sentiment)
- **Description**: Additional financial news sentences with sentiment labels
- **Source**: [Kaggle Sentiment Analysis for Financial News](https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news)
- **Local path**: `all-data.csv`
- **Format**: CSV with columns `[sentiment, text]`
- **Download**: https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news

### 3. HuggingFace Supplementary Dataset
- **Description**: Extended financial news sentiment dataset
- **Source**: [Daniel-ML/sentiment-analysis-for-financial-news-v2](https://huggingface.co/datasets/Daniel-ML/sentiment-analysis-for-financial-news-v2)
- **Access**: Loaded via `datasets` library
- **Download**: https://huggingface.co/datasets/Daniel-ML/sentiment-analysis-for-financial-news-v2

```python
from datasets import load_dataset
ds = load_dataset("Daniel-ML/sentiment-analysis-for-financial-news-v2")
```

### Labels
All three datasets are normalized to the same 3-class schema:
| Label | ID | Description |
|-------|----|-------------|
| negative | 0 | Negative financial sentiment |
| neutral | 1 | Neutral/factual statement |
| positive | 2 | Positive financial sentiment |

### Data Processing Pipeline
1. **Load** all three sources → merge with source tracking
2. **Deduplicate** on text content
3. **Clean** (remove URLs, HTML tags, normalize whitespace)
4. **Stratified split**: 75% train / 10% validation / 15% test
5. **WeightedRandomSampler** for training data (over-samples minority classes)

---

## Project Structure

```
financialsentiment/
│
├── main.ipynb                          # V1 Entry point (Jupyter Notebook)
├── main_v2.ipynb                       # V2 Entry point (Jupyter Notebook)
├── config.py                           # Global configuration & hyperparameters
├── requirements.txt                    # Python dependencies
├── README.md                           # This file
│
├── data/                               # Data pipeline
│   ├── __init__.py
│   ├── loader.py                       # Load & merge 3 data sources
│   ├── preprocessor.py                 # Text cleaning & stratified split
│   └── dataset.py                      # PyTorch Dataset & DataLoader (+ WeightedRandomSampler)
│
├── models/                             # V1 Model components
│   ├── __init__.py
│   ├── finbert_encoder.py              # FinBERT backbone with layer freezing
│   ├── multi_scale_attention.py        # Attention Pooling + Multi-Scale Feature Extraction
│   ├── moe_head.py                     # SwiGLU Experts + Top-K Router
│   ├── focal_loss.py                   # Focal Loss + Label Smoothing + class weights
│   └── sentiment_model.py              # Full V1 model assembly
│
├── v2/                                 # V2 Sub-project (3 innovations)
│   ├── __init__.py
│   ├── config_v2.py                    # V2 config (inherits from config.py)
│   ├── models/
│   │   ├── __init__.py
│   │   ├── layer_attention_fusion.py   # Innovation 1: LAAF module
│   │   ├── contrastive_loss.py         # Innovation 2: Supervised Contrastive Loss
│   │   └── sentiment_model_v2.py       # V2 model assembly (encoder V2 + projection head)
│   └── training/
│       ├── __init__.py
│       ├── trainer_v2.py               # Innovation 3: R-Drop training loop
│       └── experiments_v2.py           # V2 ablation experiments
│
├── training/                           # V1 Training
│   ├── __init__.py
│   ├── trainer.py                      # Training loop with AdamW + OneCycleLR + early stopping
│   └── experiments.py                  # Ablation: loss function / learning rate / batch size
│
├── evaluation/                         # Metrics & visualization
│   ├── __init__.py
│   ├── metrics.py                      # Accuracy, F1, AUC, confusion matrix, per-class reports
│   └── visualizer.py                   # Training curves, ablation plots, prediction tables
│
├── reasoning/                          # Chain-of-Thought reasoning
│   ├── __init__.py
│   └── chain_of_thought.py            # Attention + lexicon → interpretable explanations
│
├── utils/                              # Utilities
│   ├── __init__.py
│   └── helpers.py                      # Seed setting, device info
│
├── FinancialPhraseBank/                # Dataset (local)
│   ├── Sentences_50Agree.txt
│   ├── Sentences_66Agree.txt
│   ├── Sentences_75Agree.txt
│   └── Sentences_AllAgree.txt
│
└── outputs/                            # Generated outputs
    ├── checkpoints/                    # Saved model weights (.pt)
    └── figures/                        # Training curves, confusion matrices, etc.
```

---

## Quick Start

### Option A: Run on Google Colab (Recommended)

1. **Upload the project** to Google Drive at:
   ```
   /content/drive/MyDrive/financialsentiment/financialsentiment/
   ```

2. **Open the notebook** in Colab:
   - V1 (base): `main.ipynb`
   - V2 (with innovations): `main_v2.ipynb`

3. **Run all cells** — the notebook will:
   - Mount Google Drive
   - Install dependencies
   - Load & preprocess data
   - Build & train the model
   - Evaluate and generate all required figures
   - Run ablation experiments
   - Generate Chain-of-Thought reasoning

### Option B: Run Locally

```bash
# Clone the repository
git clone git@github.com:ccccsuper0828/financial-sentiment.git
cd financial-sentiment

# Install dependencies
pip install -r requirements.txt

# Open the notebook
jupyter notebook main.ipynb     # V1
jupyter notebook main_v2.ipynb  # V2
```

> **Note**: Update `PROJECT_ROOT` in `config.py` to your local path if running locally.

### Hardware Requirements
- **GPU**: Recommended (NVIDIA T4 / A100 on Colab)
- **Memory**: ~8GB GPU RAM for batch_size=32
- **Training time**: ~15 min/epoch on T4 (V1), ~25 min/epoch on T4 (V2, due to R-Drop dual forward)

---

## Module Details

### Data Pipeline

| Module | Description |
|--------|-------------|
| `data/loader.py` | Loads FinancialPhraseBank, all-data.csv, HuggingFace dataset → merged DataFrame with deduplication |
| `data/preprocessor.py` | Minimal text cleaning (preserve financial context for FinBERT), feature extraction (currency, percentages, sentiment keywords), stratified split |
| `data/dataset.py` | PyTorch `Dataset` wrapping tokenized text + `WeightedRandomSampler` for class-balanced training batches |

### Model Architecture (V1)

| Component | Module | Description |
|-----------|--------|-------------|
| **FinBERT Encoder** | `models/finbert_encoder.py` | `ProsusAI/finbert` — BERT-base further pre-trained on financial text (TRC2-financial). First 8/12 layers frozen to preserve financial knowledge while fine-tuning upper layers. |
| **Multi-Scale Attention** | `models/multi_scale_attention.py` | Extracts CLS token, learned attention-pooled features, and max-pooled features. Fuses them via a 2-layer gating network with LayerNorm, GELU, and residual connection to CLS. |
| **MoE Classification** | `models/moe_head.py` | 4 SwiGLU experts, Top-2 router selection. Each expert is a 2-layer FFN with SwiGLU activation (as used in LLaMA). Load balancing loss ensures even expert utilization. |
| **Loss Functions** | `models/focal_loss.py` | Focal Loss (γ=2.0, with class weights), CrossEntropy, Label Smoothing. Factory function `get_loss_function()` for easy switching. |
| **Full Model** | `models/sentiment_model.py` | Assembles encoder → feature extraction → MoE head. Returns logits + attention weights + gate probabilities. |

### V2 Innovations

#### Innovation 1: Layer-Wise Adaptive Attention Fusion (LAAF)
**File**: `v2/models/layer_attention_fusion.py`

Instead of only using the last BERT layer, LAAF learns a softmax-weighted combination of all 13 hidden states (embedding layer + 12 transformer layers). This captures multi-level linguistic features:
- **Lower layers**: Lexical & syntactic features
- **Middle layers**: Semantic patterns
- **Upper layers**: Task-specific features

Inspired by ELMo's scalar mixing (Peters et al., NAACL 2018) and WeightedLayerPooling from sentence-transformers.

```python
# Learnable layer weights + scaling factor
weights = softmax(layer_weights)  # (13,)
fused = γ * Σ(weights[i] * hidden_states[i]) + LayerNorm
```

After training, the learned layer weights can be visualized to see which BERT layers the model finds most informative for financial sentiment.

#### Innovation 2: Supervised Contrastive Learning (SupCon)
**File**: `v2/models/contrastive_loss.py`

A **Projection Head** (768 → 128) maps features to a contrastive embedding space. The SupCon loss explicitly:
- **Pulls together** embeddings of the same sentiment class
- **Pushes apart** embeddings of different classes

This directly addresses the Positive-Neutral boundary confusion observed in V1.

Reference: Khosla et al., "Supervised Contrastive Learning", NeurIPS 2020.

#### Innovation 3: R-Drop Regularization
**File**: `v2/training/trainer_v2.py`

Each training sample is **forwarded twice** through the model (with different dropout masks). The symmetric KL divergence between the two output distributions is minimized as an auxiliary loss. This forces the model to produce consistent predictions regardless of dropout randomness, significantly improving generalization.

Reference: Wu et al., "R-Drop: Regularized Dropout for Neural Networks", NeurIPS 2021.

### Training

| Module | Description |
|--------|-------------|
| `training/trainer.py` | V1 trainer: AdamW optimizer with separate LR for backbone (0.1×) vs head, OneCycleLR scheduler, gradient clipping, early stopping (patience=5), best model checkpointing |
| `training/experiments.py` | V1 ablation experiments: loss function / learning rate / batch size |
| `v2/training/trainer_v2.py` | V2 trainer: everything from V1 + R-Drop dual forward + SupCon loss + auxiliary loss logging |
| `v2/training/experiments_v2.py` | V2 ablation experiments (same grid, different model+trainer) |

### Evaluation & Visualization

| Module | Description |
|--------|-------------|
| `evaluation/metrics.py` | Accuracy, Precision/Recall/F1 (macro & weighted), AUC-ROC, per-class metrics, `get_predictions()` for batch inference |
| `evaluation/visualizer.py` | Training curves, confusion matrix, ROC curves, hyperparameter comparison plots, expert utilization heatmaps, first-100 prediction tables |

### Chain-of-Thought Reasoning

**File**: `reasoning/chain_of_thought.py`

For each prediction, generates a structured 4-step explanation:

1. **Key Token Identification**: Extract top-K tokens by attention weight
2. **Sentiment Lexicon Analysis**: Map key tokens to a financial sentiment lexicon (positive/negative/neutral keyword dictionaries)
3. **Financial Indicator Analysis**: Detect percentages, currency amounts, comparison language
4. **Expert Routing Analysis**: Show which MoE expert was selected and with what weight
5. **Conclusion**: Synthesize all evidence into a human-readable judgment

---

## Experiment Design

The following ablation studies are included (required by the assignment):

### 1. Training Curves (Requirement 1)
Training loss, training accuracy, and test accuracy vs. epochs for the main model.

### 2. Loss Function Comparison (Requirement 2)
CrossEntropy vs. Focal Loss — training loss, training accuracy, test accuracy vs. epochs.

### 3. Learning Rate Comparison (Requirement 3)
Learning rates: `[1e-3, 1e-4, 1e-5, 1e-6]` — two figures (loss curves & accuracy curves).

### 4. Batch Size Comparison (Requirement 4)
Batch sizes: `[8, 16, 32, 64, 128]` — two figures (loss curves & accuracy curves).

### 5. First 100 Predictions (Requirement 5)
Visualize predicted labels, actual labels, and input text for the first 100 test samples.

All experiments use reduced epochs (10) for efficiency while maintaining informative comparisons.

---

## Configuration

Key hyperparameters in `config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `BACKBONE_MODEL` | `ProsusAI/finbert` | Pre-trained model |
| `FREEZE_BACKBONE_LAYERS` | 8 | Frozen BERT layers (out of 12) |
| `NUM_EXPERTS` | 4 | Number of MoE experts |
| `TOP_K_EXPERTS` | 2 | Experts selected per sample |
| `MAX_SEQ_LENGTH` | 128 | Maximum token length |
| `BATCH_SIZE` | 32 | Training batch size |
| `LEARNING_RATE` | 2e-5 | Peak learning rate |
| `NUM_EPOCHS` | 15 | Maximum training epochs |
| `LOSS_FUNCTION` | `focal` | Default loss function |
| `FOCAL_GAMMA` | 2.0 | Focal loss focusing parameter |

V2 additional hyperparameters in `v2/config_v2.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `RDROP_ALPHA` | 1.0 | R-Drop KL divergence weight |
| `SUPCON_WEIGHT` | 0.1 | SupCon loss weight |
| `SUPCON_TEMPERATURE` | 0.07 | Contrastive learning temperature |
| `SUPCON_PROJ_DIM` | 128 | Projection head output dimension |

---

## Results

### V1 Baseline Performance

| Metric | Score |
|--------|-------|
| Overall Accuracy | 89.85% |
| Macro F1 | 89.18% |
| Negative Accuracy | 92.39% |
| Neutral Accuracy | 92.59% |
| Positive Accuracy | 82.93% |

### Class Imbalance Handling
The dataset has imbalanced class distribution (Neutral >> Positive > Negative). We address this through:
1. **Stratified splitting** — preserves class ratios in train/val/test
2. **WeightedRandomSampler** — over-samples minority classes in training batches
3. **Class-weighted Focal Loss** — assigns higher penalty to minority class errors
4. **SupCon Loss (V2)** — forces cleaner embedding space boundaries between classes

---

## References

1. Araci, D. (2019). [FinBERT: Financial Sentiment Analysis with Pre-Trained Language Models](https://arxiv.org/abs/1908.10063)
2. Lin, T. et al. (2017). [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002) (ICCV 2017)
3. Shazeer, N. et al. (2017). [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538)
4. Peters, M. et al. (2018). [Deep Contextualized Word Representations](https://arxiv.org/abs/1802.05365) (NAACL 2018) — ELMo / layer fusion
5. Khosla, P. et al. (2020). [Supervised Contrastive Learning](https://arxiv.org/abs/2004.11362) (NeurIPS 2020) — SupCon
6. Wu, L. et al. (2021). [R-Drop: Regularized Dropout for Neural Networks](https://arxiv.org/abs/2106.14448) (NeurIPS 2021) — R-Drop
7. Malo, P. et al. (2014). [Good Debt or Bad Debt: Detecting Semantic Orientations in Economic Texts](https://arxiv.org/abs/1307.5336) — FinancialPhraseBank dataset

---

## License

This project is for academic purposes (CDS525 Group Project).
