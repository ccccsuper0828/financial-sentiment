"""
Utility Functions
=================
Common helper functions used across the project.
"""

import os
import random
import numpy as np
import torch

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def set_seed(seed=None):
    """Set random seed for reproducibility."""
    seed = seed or config.RANDOM_SEED
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # For deterministic behavior (may slow down training)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"[INFO] Random seed set to {seed}")


def get_device_info():
    """Print device information."""
    print(f"[INFO] Device: {config.DEVICE}")
    if torch.cuda.is_available():
        print(f"       GPU: {torch.cuda.get_device_name(0)}")
        try:
            props = torch.cuda.get_device_properties(0)
            mem = getattr(props, "total_memory", None) or getattr(props, "total_mem", 0)
            print(f"       GPU Memory: {mem / 1e9:.1f} GB")
        except Exception:
            pass
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        print(f"       Using Apple MPS (Metal Performance Shaders)")
    else:
        print(f"       Using CPU")
    print(f"       PyTorch: {torch.__version__}")


def save_checkpoint(model, optimizer, epoch, history, path=None):
    """Save a training checkpoint."""
    if path is None:
        path = os.path.join(config.CHECKPOINT_DIR, f"checkpoint_epoch_{epoch}.pt")
    
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "history": history,
    }, path)
    print(f"[INFO] Checkpoint saved: {path}")


def load_checkpoint(model, optimizer=None, path=None):
    """Load a training checkpoint."""
    checkpoint = torch.load(path, map_location=config.DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    
    if optimizer and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    
    epoch = checkpoint.get("epoch", 0)
    history = checkpoint.get("history", {})
    print(f"[INFO] Checkpoint loaded from epoch {epoch}")
    return epoch, history
