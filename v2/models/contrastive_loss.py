"""
Supervised Contrastive Learning Loss
=====================================
Innovation 2: Explicitly pulls same-class embeddings together
and pushes different-class embeddings apart in the feature space.

This directly addresses the Positive-Neutral boundary confusion observed
in V1 (32 out of 205 Positive samples misclassified as Neutral).

By forcing the model to learn discriminative embeddings where:
  - Positive samples cluster together
  - Neutral samples cluster together
  - Negative samples cluster together
the classification head has cleaner decision boundaries.

Reference:
  Khosla et al., "Supervised Contrastive Learning", NeurIPS 2020
  https://arxiv.org/abs/2004.11362
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SupConLoss(nn.Module):
    """
    Supervised Contrastive Loss.
    
    For each anchor, all samples from the same class are positives,
    and all samples from different classes are negatives.
    
    L = -1/|P(i)| * Σ_{p∈P(i)} log[ exp(z_i · z_p / τ) / Σ_{a≠i} exp(z_i · z_a / τ) ]
    
    where P(i) is the set of indices of samples with the same label as i,
    τ is the temperature, and z are L2-normalized feature vectors.
    """
    
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature
    
    def forward(self, features, labels):
        """
        Args:
            features: (B, D) feature vectors (will be L2-normalized internally)
            labels: (B,) integer class labels
        
        Returns:
            scalar contrastive loss
        """
        device = features.device
        batch_size = features.shape[0]
        
        # Need at least 2 samples
        if batch_size <= 1:
            return torch.tensor(0.0, device=device, requires_grad=True)
        
        # L2 normalize features
        features = F.normalize(features, dim=1)
        
        # Compute pairwise cosine similarity / temperature
        similarity = torch.matmul(features, features.T) / self.temperature  # (B, B)
        
        # Create positive-pair mask: same class = 1, different class = 0
        labels_col = labels.contiguous().view(-1, 1)
        pos_mask = torch.eq(labels_col, labels_col.T).float()  # (B, B)
        
        # Self-contrast mask: diagonal = 1
        self_mask = torch.eye(batch_size, device=device)
        
        # Remove self from positive pairs
        pos_mask = pos_mask - self_mask  # Same class but not self
        
        # Check: if any sample has no positive pair, skip it
        has_positives = pos_mask.sum(dim=1) > 0
        if not has_positives.any():
            return torch.tensor(0.0, device=device, requires_grad=True)
        
        # Numerical stability: subtract max from logits
        logits_max, _ = similarity.max(dim=1, keepdim=True)
        logits = similarity - logits_max.detach()
        
        # Denominator: sum of exp(similarity) for all pairs except self
        exp_logits = torch.exp(logits) * (1 - self_mask)
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-8)
        
        # Mean log-probability over positive pairs
        num_positives = pos_mask.sum(dim=1).clamp(min=1.0)
        mean_log_prob_pos = (pos_mask * log_prob).sum(dim=1) / num_positives
        
        # Only include samples that have positive pairs
        loss = -(mean_log_prob_pos * has_positives.float()).sum() / has_positives.float().sum().clamp(min=1.0)
        
        return loss
