"""
V2 Training Module with R-Drop Regularization
==============================================
Innovation 3: R-Drop — Regularized Dropout.

Key idea: Forward the same input TWICE through the model (with different
dropout masks). Then minimize the symmetric KL divergence between the
two output distributions. This forces the model to be consistent
regardless of which neurons are dropped, dramatically improving
generalization.

Combined training loss:
  L_total = L_cls + α · L_rdrop + β · L_supcon + γ · L_load_balance

Where:
  L_cls       = (FocalLoss(logits1, y) + FocalLoss(logits2, y)) / 2
  L_rdrop     = (KL(p1 || p2) + KL(p2 || p1)) / 2
  L_supcon    = SupConLoss(projected_features, y)
  L_load_bal  = (lb_loss1 + lb_loss2) / 2

Reference:
  Wu et al., "R-Drop: Regularized Dropout for Neural Networks", NeurIPS 2021
"""

import os
import time
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from tqdm import tqdm

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from models.focal_loss import get_loss_function, compute_class_weights
from v2.models.contrastive_loss import SupConLoss
from v2 import config_v2


class SentimentTrainerV2:
    """
    V2 Training engine with three innovations integrated:
      1. Layer-Wise Fusion — handled at the model level
      2. SupCon Loss — auxiliary contrastive loss on projected features
      3. R-Drop — dual forward + symmetric KL divergence regularization
    """
    
    def __init__(self, model, train_loader, val_loader, test_loader=None,
                 loss_type=None, lr=None, weight_decay=None,
                 num_epochs=None, device=None, experiment_name="v2_default",
                 rdrop_alpha=None, supcon_weight=None, supcon_temperature=None):
        
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.device = device or config_v2.DEVICE
        self.num_epochs = num_epochs or config_v2.NUM_EPOCHS
        self.experiment_name = experiment_name
        
        # Move model to device
        self.model = self.model.to(self.device)
        
        # === Innovation configs ===
        self.rdrop_enabled = config_v2.RDROP_ENABLED
        self.rdrop_alpha = rdrop_alpha if rdrop_alpha is not None else config_v2.RDROP_ALPHA
        
        self.supcon_enabled = config_v2.SUPCON_ENABLED
        self.supcon_weight = supcon_weight if supcon_weight is not None else config_v2.SUPCON_WEIGHT
        
        # Supervised Contrastive Loss
        temperature = supcon_temperature or config_v2.SUPCON_TEMPERATURE
        self.supcon_criterion = SupConLoss(temperature=temperature)
        
        # Load balancing loss weight
        self.lb_weight = config_v2.MOE_LOAD_BALANCE_WEIGHT
        
        # Compute class weights from training data
        train_labels = [batch["label"].item() if hasattr(batch["label"], "item")
                        else batch["label"]
                        for batch in train_loader.dataset]
        class_weights = compute_class_weights(train_labels).to(self.device)
        print(f"[INFO] Class weights: {dict(zip(config_v2.ID2LABEL.values(), [f'{w:.3f}' for w in class_weights.tolist()]))}")
        
        # Classification loss (with class weights)
        self.criterion = get_loss_function(loss_type, class_weights=class_weights)
        
        # Optimizer: separate learning rates for backbone vs head
        lr = lr or config_v2.LEARNING_RATE
        weight_decay = weight_decay or config_v2.WEIGHT_DECAY
        
        backbone_params = []
        head_params = []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if "encoder" in name:
                backbone_params.append(param)
            else:
                head_params.append(param)
        
        self.optimizer = AdamW([
            {"params": backbone_params, "lr": lr * 0.1},
            {"params": head_params, "lr": lr},
        ], weight_decay=weight_decay)
        
        # LR scheduler
        total_steps = len(train_loader) * self.num_epochs
        self.scheduler = OneCycleLR(
            self.optimizer,
            max_lr=[lr * 0.1, lr],
            total_steps=total_steps,
            pct_start=config_v2.WARMUP_RATIO,
            anneal_strategy="cos",
        )
        
        # Logging
        self.history = {
            "train_loss": [], "train_acc": [],
            "val_loss": [], "val_acc": [],
            "test_acc": [], "learning_rates": [],
            "rdrop_loss": [], "supcon_loss": [],
        }
        
        # Best model tracking
        self.best_val_acc = 0.0
        self.best_model_state = None
        self.patience_counter = 0
        self.patience = 5
        
        # Print innovation status
        print(f"[INFO] V2 Innovations:")
        print(f"       Layer-Wise Attention Fusion: ✓ (in model)")
        print(f"       R-Drop (α={self.rdrop_alpha}): {'✓' if self.rdrop_enabled else '✗'}")
        print(f"       SupCon (β={self.supcon_weight}, τ={temperature}): {'✓' if self.supcon_enabled else '✗'}")
    
    def _compute_rdrop_loss(self, logits1, logits2):
        """
        Compute symmetric KL divergence between two forward passes.
        
        L_rdrop = (KL(p1 || p2) + KL(p2 || p1)) / 2
        """
        p = F.log_softmax(logits1, dim=-1)
        q = F.log_softmax(logits2, dim=-1)
        
        kl1 = F.kl_div(p, q, reduction='batchmean', log_target=True)
        kl2 = F.kl_div(q, p, reduction='batchmean', log_target=True)
        
        return (kl1 + kl2) / 2
    
    def train_epoch(self):
        """Run one training epoch with R-Drop and SupCon."""
        self.model.train()
        total_loss = 0.0
        total_rdrop = 0.0
        total_supcon = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc="Training", leave=False)
        for batch in pbar:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["label"].to(self.device)
            
            # === Forward pass 1 ===
            outputs1 = self.model(input_ids, attention_mask)
            logits1 = outputs1["logits"]
            lb_loss1 = outputs1["load_balance_loss"]
            
            if self.rdrop_enabled:
                # === Forward pass 2 (different dropout mask) ===
                outputs2 = self.model(input_ids, attention_mask)
                logits2 = outputs2["logits"]
                lb_loss2 = outputs2["load_balance_loss"]
                
                # Classification loss: average of two passes
                cls_loss = (self.criterion(logits1, labels) + 
                           self.criterion(logits2, labels)) / 2
                
                # R-Drop loss: symmetric KL divergence
                rdrop_loss = self._compute_rdrop_loss(logits1, logits2)
                
                # Load balance loss: average of two passes
                lb_loss = (lb_loss1 + lb_loss2) / 2
            else:
                cls_loss = self.criterion(logits1, labels)
                rdrop_loss = torch.tensor(0.0, device=self.device)
                lb_loss = lb_loss1
            
            # SupCon loss (on projected features from first forward)
            if self.supcon_enabled:
                supcon_loss = self.supcon_criterion(
                    outputs1["fused_features"], labels
                )
            else:
                supcon_loss = torch.tensor(0.0, device=self.device)
            
            # === Total loss ===
            loss = (cls_loss 
                    + self.rdrop_alpha * rdrop_loss 
                    + self.supcon_weight * supcon_loss 
                    + self.lb_weight * lb_loss)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            self.scheduler.step()
            
            # Statistics
            total_loss += cls_loss.item() * labels.size(0)
            total_rdrop += rdrop_loss.item() * labels.size(0)
            total_supcon += supcon_loss.item() * labels.size(0)
            preds = logits1.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            
            pbar.set_postfix(
                loss=f"{cls_loss.item():.4f}",
                rdrop=f"{rdrop_loss.item():.4f}",
                supcon=f"{supcon_loss.item():.4f}",
                acc=f"{correct/total:.4f}"
            )
        
        avg_loss = total_loss / total
        avg_acc = correct / total
        avg_rdrop = total_rdrop / total
        avg_supcon = total_supcon / total
        return avg_loss, avg_acc, avg_rdrop, avg_supcon
    
    @torch.no_grad()
    def evaluate(self, data_loader, desc="Evaluating"):
        """Evaluate on a data loader."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for batch in tqdm(data_loader, desc=desc, leave=False):
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["label"].to(self.device)
            
            outputs = self.model(input_ids, attention_mask)
            logits = outputs["logits"]
            
            loss = self.criterion(logits, labels)
            total_loss += loss.item() * labels.size(0)
            
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
        
        return total_loss / total, correct / total
    
    def train(self):
        """
        Full training loop with R-Drop, SupCon, validation, and early stopping.
        """
        print(f"\n{'='*60}")
        print(f"Training: {self.experiment_name}")
        print(f"Device: {self.device}")
        print(f"Epochs: {self.num_epochs}")
        print(f"Loss: {self.criterion.__class__.__name__}"
              f" + R-Drop(α={self.rdrop_alpha})"
              f" + SupCon(β={self.supcon_weight})")
        trainable, total = self.model.count_parameters()
        print(f"Parameters: {trainable:,} trainable / {total:,} total")
        print(f"{'='*60}\n")
        
        for epoch in range(self.num_epochs):
            start_time = time.time()
            
            # Train
            train_loss, train_acc, rdrop_loss, supcon_loss = self.train_epoch()
            
            # Validate
            val_loss, val_acc = self.evaluate(self.val_loader, desc="Validating")
            
            # Test
            test_acc = 0.0
            if self.test_loader is not None:
                _, test_acc = self.evaluate(self.test_loader, desc="Testing")
            
            # Current LR
            current_lr = self.optimizer.param_groups[-1]["lr"]
            
            # Log
            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)
            self.history["test_acc"].append(test_acc)
            self.history["learning_rates"].append(current_lr)
            self.history["rdrop_loss"].append(rdrop_loss)
            self.history["supcon_loss"].append(supcon_loss)
            
            elapsed = time.time() - start_time
            print(f"Epoch {epoch+1:>2}/{self.num_epochs} | "
                  f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
                  f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | "
                  f"Test Acc: {test_acc:.4f} | "
                  f"RDrop: {rdrop_loss:.4f} SupCon: {supcon_loss:.4f} | "
                  f"LR: {current_lr:.2e} | Time: {elapsed:.1f}s")
            
            # Best model & early stopping
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_model_state = copy.deepcopy(self.model.state_dict())
                self.patience_counter = 0
                print(f"  ★ New best validation accuracy: {val_acc:.4f}")
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.patience:
                    print(f"\n[INFO] Early stopping at epoch {epoch+1}")
                    break
        
        # Restore best model
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            print(f"\n[INFO] Restored best model (val_acc={self.best_val_acc:.4f})")
        
        return self.history
    
    def save_model(self, path=None):
        """Save model checkpoint."""
        if path is None:
            path = os.path.join(config_v2.CHECKPOINT_DIR, f"{self.experiment_name}_best.pt")
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "history": self.history,
            "best_val_acc": self.best_val_acc,
        }, path)
        print(f"[INFO] Model saved to {path}")
    
    def load_model(self, path):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.history = checkpoint.get("history", self.history)
        print(f"[INFO] Model loaded from {path}")
