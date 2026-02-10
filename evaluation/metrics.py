"""
Evaluation Metrics Module
=========================
Computes classification metrics and generates reports.
"""

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score
)
from tqdm import tqdm

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def compute_metrics(y_true, y_pred, y_proba=None):
    """
    Compute comprehensive classification metrics.
    
    Args:
        y_true: array of true labels (int)
        y_pred: array of predicted labels (int)
        y_proba: (optional) array of prediction probabilities (B, C)
    
    Returns:
        dict with all metrics
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }
    
    # Per-class metrics
    for label_name, label_id in config.LABEL2ID.items():
        mask = np.array(y_true) == label_id
        if mask.sum() > 0:
            metrics[f"accuracy_{label_name}"] = accuracy_score(
                np.array(y_true)[mask], np.array(y_pred)[mask]
            )
    
    # AUC if probabilities available
    if y_proba is not None:
        try:
            metrics["auc_macro"] = roc_auc_score(
                y_true, y_proba, multi_class="ovr", average="macro"
            )
        except Exception:
            metrics["auc_macro"] = None
    
    # Confusion matrix
    metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()
    
    return metrics


def print_report(y_true, y_pred, y_proba=None):
    """Print a formatted classification report."""
    target_names = [config.ID2LABEL[i] for i in range(config.NUM_CLASSES)]
    
    print("\n" + "="*50)
    print("CLASSIFICATION REPORT")
    print("="*50)
    
    metrics = compute_metrics(y_true, y_pred, y_proba)
    print(f"\nOverall Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro F1:         {metrics['f1_macro']:.4f}")
    print(f"Weighted F1:      {metrics['f1_weighted']:.4f}")
    
    if metrics.get("auc_macro") is not None:
        print(f"Macro AUC:        {metrics['auc_macro']:.4f}")
    
    print("\nPer-class accuracy:")
    for label_name in config.LABEL2ID:
        key = f"accuracy_{label_name}"
        if key in metrics:
            print(f"  {label_name:>10}: {metrics[key]:.4f}")
    
    print("\nDetailed Report:")
    print(classification_report(y_true, y_pred, target_names=target_names, digits=4))
    
    print("Confusion Matrix:")
    cm = confusion_matrix(y_true, y_pred)
    print(f"{'':>12} {'Pred Neg':>10} {'Pred Neu':>10} {'Pred Pos':>10}")
    for i, label in enumerate(target_names):
        print(f"{label:>12} {cm[i][0]:>10} {cm[i][1]:>10} {cm[i][2]:>10}")
    
    return metrics


@torch.no_grad()
def get_predictions(model, data_loader, device=None):
    """
    Get predictions from model on a data loader.
    
    Returns:
        y_true, y_pred, y_proba (numpy arrays)
    """
    device = device or config.DEVICE
    model.eval()
    model.to(device)
    
    all_preds = []
    all_labels = []
    all_probs = []
    all_attn_weights = []
    all_gate_probs = []
    
    for batch in tqdm(data_loader, desc="Predicting", leave=False):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"]
        
        outputs = model(input_ids, attention_mask)
        logits = outputs["logits"]
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        preds = logits.argmax(dim=-1).cpu().numpy()
        
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.numpy().tolist())
        all_probs.append(probs)
        
        # Store attention weights and gate probs for CoT
        if outputs.get("attention_weights") is not None:
            all_attn_weights.append(outputs["attention_weights"].cpu().numpy())
        if outputs.get("gate_probs") is not None:
            all_gate_probs.append(outputs["gate_probs"].cpu().numpy())
    
    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_proba = np.concatenate(all_probs, axis=0)
    
    extra = {}
    if all_attn_weights:
        extra["attention_weights"] = np.concatenate(all_attn_weights, axis=0)
    if all_gate_probs:
        extra["gate_probs"] = np.concatenate(all_gate_probs, axis=0)
    
    return y_true, y_pred, y_proba, extra
