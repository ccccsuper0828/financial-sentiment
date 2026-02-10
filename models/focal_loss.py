"""
Loss Functions Module
=====================
Implements multiple loss functions for comparison:
  1. CrossEntropy Loss (baseline)
  2. Focal Loss (handles class imbalance, from Lin et al. 2017)
  3. Label Smoothing CrossEntropy Loss (regularization)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class FocalLoss(nn.Module):
    """
    Focal Loss for multi-class classification with per-class weights.
    
    Focal Loss down-weights well-classified examples and focuses training on 
    hard misclassified examples. Combined with class weights, it provides
    a strong solution for class imbalance in our financial sentiment dataset.
    
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    
    Reference: Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017
    """
    
    def __init__(self, alpha=None, gamma=None, class_weights=None, reduction="mean"):
        super().__init__()
        self.alpha = alpha or config.FOCAL_ALPHA
        self.gamma = gamma or config.FOCAL_GAMMA
        self.reduction = reduction
        # class_weights: a tensor of shape (C,) giving per-class weight
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights)
        else:
            self.class_weights = None
    
    def forward(self, logits, targets):
        """
        Args:
            logits: (B, C) raw scores
            targets: (B,) class indices
        """
        weight = self.class_weights  # None or (C,)
        ce_loss = F.cross_entropy(logits, targets, weight=weight, reduction="none")
        pt = torch.exp(-ce_loss)  # probability of correct class
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


class LabelSmoothingCrossEntropy(nn.Module):
    """
    CrossEntropy with label smoothing for regularization.
    
    Instead of using hard labels (0 or 1), we use soft labels:
      y_smooth = (1 - epsilon) * y_hard + epsilon / num_classes
    """
    
    def __init__(self, smoothing=None):
        super().__init__()
        self.smoothing = smoothing or config.LABEL_SMOOTHING
    
    def forward(self, logits, targets):
        """
        Args:
            logits: (B, C)
            targets: (B,)
        """
        num_classes = logits.size(-1)
        log_probs = F.log_softmax(logits, dim=-1)
        
        # Create smoothed one-hot target
        with torch.no_grad():
            smooth_target = torch.zeros_like(log_probs)
            smooth_target.fill_(self.smoothing / (num_classes - 1))
            smooth_target.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)
        
        loss = (-smooth_target * log_probs).sum(dim=-1).mean()
        return loss


def compute_class_weights(labels):
    """
    Compute inverse-frequency class weights from label list.
    Classes with fewer samples get higher weight.
    
    Args:
        labels: list/array of integer labels
    Returns:
        torch.FloatTensor of shape (num_classes,)
    """
    from collections import Counter
    import numpy as np
    counts = Counter(labels)
    total = sum(counts.values())
    weights = torch.zeros(config.NUM_CLASSES)
    for c, n in counts.items():
        weights[c] = total / (config.NUM_CLASSES * n)
    # Normalize so mean weight = 1
    weights = weights / weights.mean()
    return weights


def get_loss_function(loss_type=None, class_weights=None):
    """
    Factory function to create loss functions.
    
    Args:
        loss_type: "cross_entropy", "focal", or "label_smoothing"
        class_weights: optional tensor (C,) for class-balanced weighting
    
    Returns:
        loss function (nn.Module)
    """
    loss_type = loss_type or config.LOSS_FUNCTION
    
    if loss_type == "cross_entropy":
        return nn.CrossEntropyLoss(weight=class_weights)
    elif loss_type == "focal":
        return FocalLoss(class_weights=class_weights)
    elif loss_type == "label_smoothing":
        return LabelSmoothingCrossEntropy()
    else:
        raise ValueError(f"Unknown loss function: {loss_type}")
