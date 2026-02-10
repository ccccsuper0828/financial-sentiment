"""
Experiment Module
=================
Runs ablation studies required by the assignment:
  1. Different loss functions
  2. Different learning rates
  3. Different batch sizes

All results are collected for visualization.
"""

import os
import json
import copy
import torch
from transformers import AutoTokenizer

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from models.sentiment_model import FinSentimentMoEModel
from data.dataset import create_dataloaders
from training.trainer import SentimentTrainer


def _create_fresh_model():
    """Create a fresh model instance for each experiment."""
    return FinSentimentMoEModel()


def run_loss_function_experiment(train_df, val_df, test_df, tokenizer,
                                 num_epochs=None):
    """
    Experiment 1: Compare different loss functions.
    
    Returns:
        dict: {loss_name: history_dict}
    """
    num_epochs = num_epochs or config.EXPERIMENT_EPOCHS
    results = {}
    
    for loss_type in config.EXPERIMENT_LOSS_FUNCTIONS:
        print(f"\n{'#'*60}")
        print(f"# Loss Function Experiment: {loss_type}")
        print(f"{'#'*60}")
        
        model = _create_fresh_model()
        train_loader, val_loader, test_loader = create_dataloaders(
            train_df, val_df, test_df, tokenizer=tokenizer,
            batch_size=config.BATCH_SIZE,
        )
        
        trainer = SentimentTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            loss_type=loss_type,
            num_epochs=num_epochs,
            experiment_name=f"loss_{loss_type}",
        )
        
        history = trainer.train()
        results[loss_type] = history
        
        # Clean up
        del model, trainer
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    return results


def run_learning_rate_experiment(train_df, val_df, test_df, tokenizer,
                                  num_epochs=None):
    """
    Experiment 2: Compare different learning rates.
    
    Returns:
        dict: {lr_value: history_dict}
    """
    num_epochs = num_epochs or config.EXPERIMENT_EPOCHS
    results = {}
    
    for lr in config.EXPERIMENT_LEARNING_RATES:
        print(f"\n{'#'*60}")
        print(f"# Learning Rate Experiment: {lr}")
        print(f"{'#'*60}")
        
        model = _create_fresh_model()
        train_loader, val_loader, test_loader = create_dataloaders(
            train_df, val_df, test_df, tokenizer=tokenizer,
            batch_size=config.BATCH_SIZE,
        )
        
        trainer = SentimentTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            lr=lr,
            num_epochs=num_epochs,
            experiment_name=f"lr_{lr}",
        )
        
        history = trainer.train()
        results[lr] = history
        
        del model, trainer
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    return results


def run_batch_size_experiment(train_df, val_df, test_df, tokenizer,
                               num_epochs=None):
    """
    Experiment 3: Compare different batch sizes.
    
    Returns:
        dict: {batch_size: history_dict}
    """
    num_epochs = num_epochs or config.EXPERIMENT_EPOCHS
    results = {}
    
    for bs in config.EXPERIMENT_BATCH_SIZES:
        print(f"\n{'#'*60}")
        print(f"# Batch Size Experiment: {bs}")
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
        
        trainer = SentimentTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            num_epochs=num_epochs,
            experiment_name=f"bs_{bs}",
        )
        
        history = trainer.train()
        results[bs] = history
        
        del model, trainer
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    return results


def run_all_experiments(train_df, val_df, test_df, tokenizer, num_epochs=None):
    """
    Run all ablation experiments.
    
    Returns:
        dict with keys: 'loss', 'lr', 'batch_size'
    """
    all_results = {}
    
    print("\n" + "="*70)
    print("RUNNING ALL ABLATION EXPERIMENTS")
    print("="*70)
    
    # Experiment 1: Loss functions
    print("\n>>> Experiment 1: Loss Functions <<<")
    all_results["loss"] = run_loss_function_experiment(
        train_df, val_df, test_df, tokenizer, num_epochs
    )
    
    # Experiment 2: Learning rates
    print("\n>>> Experiment 2: Learning Rates <<<")
    all_results["lr"] = run_learning_rate_experiment(
        train_df, val_df, test_df, tokenizer, num_epochs
    )
    
    # Experiment 3: Batch sizes
    print("\n>>> Experiment 3: Batch Sizes <<<")
    all_results["batch_size"] = run_batch_size_experiment(
        train_df, val_df, test_df, tokenizer, num_epochs
    )
    
    # Save results
    save_path = os.path.join(config.OUTPUT_DIR, "experiment_results.json")
    serializable = {}
    for exp_type, exp_results in all_results.items():
        serializable[exp_type] = {}
        for key, history in exp_results.items():
            serializable[exp_type][str(key)] = {
                k: [float(v) for v in vals] 
                for k, vals in history.items()
            }
    
    with open(save_path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"\n[INFO] All experiment results saved to {save_path}")
    
    return all_results
