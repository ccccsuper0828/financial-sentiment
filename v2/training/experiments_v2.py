"""
V2 Experiment Module
====================
Ablation studies using the V2 model and trainer.
Same experimental grid as V1 for fair comparison.
"""

import os
import json
import torch

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from data.dataset import create_dataloaders
from v2.models.sentiment_model_v2 import FinSentimentMoEModelV2
from v2.training.trainer_v2 import SentimentTrainerV2
from v2 import config_v2


def _create_fresh_model():
    """Create a fresh V2 model instance for each experiment."""
    return FinSentimentMoEModelV2()


def run_loss_function_experiment(train_df, val_df, test_df, tokenizer,
                                 num_epochs=None):
    """
    Experiment 1: Compare different loss functions (with R-Drop + SupCon).
    """
    num_epochs = num_epochs or config_v2.EXPERIMENT_EPOCHS
    results = {}
    
    for loss_type in config_v2.EXPERIMENT_LOSS_FUNCTIONS:
        print(f"\n{'#'*60}")
        print(f"# V2 Loss Function Experiment: {loss_type}")
        print(f"{'#'*60}")
        
        model = _create_fresh_model()
        train_loader, val_loader, test_loader = create_dataloaders(
            train_df, val_df, test_df, tokenizer=tokenizer,
            batch_size=config_v2.BATCH_SIZE,
        )
        
        trainer = SentimentTrainerV2(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            loss_type=loss_type,
            num_epochs=num_epochs,
            experiment_name=f"v2_loss_{loss_type}",
        )
        
        history = trainer.train()
        results[loss_type] = history
        
        del model, trainer
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    return results


def run_learning_rate_experiment(train_df, val_df, test_df, tokenizer,
                                  num_epochs=None):
    """
    Experiment 2: Compare different learning rates (with R-Drop + SupCon).
    """
    num_epochs = num_epochs or config_v2.EXPERIMENT_EPOCHS
    results = {}
    
    for lr in config_v2.EXPERIMENT_LEARNING_RATES:
        print(f"\n{'#'*60}")
        print(f"# V2 Learning Rate Experiment: {lr}")
        print(f"{'#'*60}")
        
        model = _create_fresh_model()
        train_loader, val_loader, test_loader = create_dataloaders(
            train_df, val_df, test_df, tokenizer=tokenizer,
            batch_size=config_v2.BATCH_SIZE,
        )
        
        trainer = SentimentTrainerV2(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            lr=lr,
            num_epochs=num_epochs,
            experiment_name=f"v2_lr_{lr}",
        )
        
        history = trainer.train()
        results[lr] = history
        
        del model, trainer
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    return results


def run_batch_size_experiment(train_df, val_df, test_df, tokenizer,
                               num_epochs=None):
    """
    Experiment 3: Compare different batch sizes (with R-Drop + SupCon).
    """
    num_epochs = num_epochs or config_v2.EXPERIMENT_EPOCHS
    results = {}
    
    for bs in config_v2.EXPERIMENT_BATCH_SIZES:
        print(f"\n{'#'*60}")
        print(f"# V2 Batch Size Experiment: {bs}")
        print(f"{'#'*60}")
        
        model = _create_fresh_model()
        
        try:
            train_loader, val_loader, test_loader = create_dataloaders(
                train_df, val_df, test_df, tokenizer=tokenizer,
                batch_size=bs,
            )
        except Exception as e:
            print(f"[WARNING] Batch size {bs} failed: {e}")
            continue
        
        trainer = SentimentTrainerV2(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            num_epochs=num_epochs,
            experiment_name=f"v2_bs_{bs}",
        )
        
        history = trainer.train()
        results[bs] = history
        
        del model, trainer
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    return results
