"""
Training Module
===============
Training loop with logging, validation, and early stopping.
Records all metrics for visualization.
"""

import os
import time
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, OneCycleLR
from tqdm import tqdm

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from models.focal_loss import get_loss_function, compute_class_weights


class SentimentTrainer:
    """
    Training engine for the FinSentiment-MoE model.
    
    Supports:
    - Multiple loss functions
    - Learning rate scheduling with warm-up
    - Early stopping with patience
    - Comprehensive metric logging
    - Model checkpointing
    """
    
    def __init__(self, model, train_loader, val_loader, test_loader=None,
                 loss_type=None, lr=None, weight_decay=None, 
                 num_epochs=None, device=None, experiment_name="default"):
        
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.device = device or config.DEVICE
        self.num_epochs = num_epochs or config.NUM_EPOCHS
        self.experiment_name = experiment_name
        
        # Move model to device
        self.model = self.model.to(self.device)
        
        # Compute class weights from training data for class-balanced loss
        train_labels = [batch["label"].item() if hasattr(batch["label"], "item") 
                        else batch["label"] 
                        for batch in train_loader.dataset]
        class_weights = compute_class_weights(train_labels).to(self.device)
        print(f"[INFO] Class weights: {dict(zip(config.ID2LABEL.values(), [f'{w:.3f}' for w in class_weights.tolist()]))}")
        
        # Loss function (with class weights)
        self.criterion = get_loss_function(loss_type, class_weights=class_weights)
        self.lb_weight = config.MOE_LOAD_BALANCE_WEIGHT
        
        # Optimizer: separate learning rates for backbone vs head
        lr = lr or config.LEARNING_RATE
        weight_decay = weight_decay or config.WEIGHT_DECAY
        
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
            {"params": backbone_params, "lr": lr * 0.1},   # lower LR for backbone
            {"params": head_params, "lr": lr},              # higher LR for head
        ], weight_decay=weight_decay)
        
        # Learning rate scheduler
        total_steps = len(train_loader) * self.num_epochs
        self.scheduler = OneCycleLR(
            self.optimizer,
            max_lr=[lr * 0.1, lr],
            total_steps=total_steps,
            pct_start=config.WARMUP_RATIO,
            anneal_strategy="cos",
        )
        
        # Logging
        self.history = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
            "test_acc": [],
            "learning_rates": [],
        }
        
        # Best model tracking
        self.best_val_acc = 0.0
        self.best_model_state = None
        self.patience_counter = 0
        self.patience = 5
    
    def train_epoch(self):
        """Run one training epoch."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc="Training", leave=False)
        for batch in pbar:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["label"].to(self.device)
            
            # Forward pass
            outputs = self.model(input_ids, attention_mask)
            logits = outputs["logits"]
            lb_loss = outputs["load_balance_loss"]
            
            # Compute loss
            cls_loss = self.criterion(logits, labels)
            loss = cls_loss + self.lb_weight * lb_loss
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            self.scheduler.step()
            
            # Statistics
            total_loss += cls_loss.item() * labels.size(0)
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            
            pbar.set_postfix(loss=f"{cls_loss.item():.4f}", acc=f"{correct/total:.4f}")
        
        avg_loss = total_loss / total
        avg_acc = correct / total
        return avg_loss, avg_acc
    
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
        
        avg_loss = total_loss / total
        avg_acc = correct / total
        return avg_loss, avg_acc
    
    def train(self):
        """
        Full training loop with validation and early stopping.
        
        Returns:
            history dict with all metrics
        """
        print(f"\n{'='*60}")
        print(f"Training: {self.experiment_name}")
        print(f"Device: {self.device}")
        print(f"Epochs: {self.num_epochs}")
        print(f"Loss: {self.criterion.__class__.__name__}")
        trainable, total = self.model.count_parameters()
        print(f"Parameters: {trainable:,} trainable / {total:,} total")
        print(f"{'='*60}\n")
        
        for epoch in range(self.num_epochs):
            start_time = time.time()
            
            # Train
            train_loss, train_acc = self.train_epoch()
            
            # Validate
            val_loss, val_acc = self.evaluate(self.val_loader, desc="Validating")
            
            # Test (optional, for monitoring)
            test_acc = 0.0
            if self.test_loader is not None:
                _, test_acc = self.evaluate(self.test_loader, desc="Testing")
            
            # Record current LR
            current_lr = self.optimizer.param_groups[-1]["lr"]
            
            # Log
            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)
            self.history["test_acc"].append(test_acc)
            self.history["learning_rates"].append(current_lr)
            
            elapsed = time.time() - start_time
            print(f"Epoch {epoch+1:>2}/{self.num_epochs} | "
                  f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
                  f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | "
                  f"Test Acc: {test_acc:.4f} | "
                  f"LR: {current_lr:.2e} | "
                  f"Time: {elapsed:.1f}s")
            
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
            path = os.path.join(config.CHECKPOINT_DIR, f"{self.experiment_name}_best.pt")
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
