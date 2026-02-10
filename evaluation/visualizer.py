"""
Visualization Module
====================
Creates all required plots for the assignment:
  1. Training curves (loss, accuracy vs epochs)
  2. Loss function comparison
  3. Learning rate comparison
  4. Batch size comparison
  5. Confusion matrix heatmaps
  6. First 100 predictions table
  7. Expert utilization analysis
  8. Attention heatmaps
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
from itertools import cycle

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# Style
plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("husl")


class Visualizer:
    """Generates all required visualizations for the project."""
    
    def __init__(self, save_dir=None):
        self.save_dir = save_dir or config.FIGURE_DIR
        os.makedirs(self.save_dir, exist_ok=True)
    
    def _save_fig(self, fig, filename):
        path = os.path.join(self.save_dir, filename)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[INFO] Saved figure: {path}")
        plt.close(fig)
    
    # =====================================================================
    # 1. Training Curves
    # =====================================================================
    def plot_training_curves(self, history, title="Training Curves", 
                             filename="training_curves.png"):
        """
        Plot training loss, training accuracy, and test accuracy vs epochs.
        [Assignment Requirement 1]
        """
        epochs = range(1, len(history["train_loss"]) + 1)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Loss
        ax1.plot(epochs, history["train_loss"], "b-o", label="Train Loss", markersize=4)
        if "val_loss" in history:
            ax1.plot(epochs, history["val_loss"], "r-s", label="Val Loss", markersize=4)
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.set_title(f"{title} - Loss")
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Accuracy
        ax2.plot(epochs, history["train_acc"], "b-o", label="Train Acc", markersize=4)
        if "val_acc" in history:
            ax2.plot(epochs, history["val_acc"], "g-^", label="Val Acc", markersize=4)
        if "test_acc" in history and any(v > 0 for v in history["test_acc"]):
            ax2.plot(epochs, history["test_acc"], "r-s", label="Test Acc", markersize=4)
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Accuracy")
        ax2.set_title(f"{title} - Accuracy")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
        fig.tight_layout()
        self._save_fig(fig, filename)
        return fig
    
    # =====================================================================
    # 2. Loss Function Comparison
    # =====================================================================
    def plot_loss_comparison(self, loss_results, 
                             filename="loss_comparison.png"):
        """
        Compare training curves across different loss functions.
        [Assignment Requirement 2]
        """
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        colors = {"cross_entropy": "#e74c3c", "focal": "#3498db", 
                  "label_smoothing": "#2ecc71"}
        
        for loss_name, history in loss_results.items():
            c = colors.get(loss_name, "#95a5a6")
            epochs = range(1, len(history["train_loss"]) + 1)
            
            axes[0].plot(epochs, history["train_loss"], "-o", 
                        label=loss_name, color=c, markersize=3)
            axes[1].plot(epochs, history["train_acc"], "-o",
                        label=loss_name, color=c, markersize=3)
            axes[2].plot(epochs, history["test_acc"], "-o",
                        label=loss_name, color=c, markersize=3)
        
        axes[0].set_title("Training Loss"); axes[0].set_ylabel("Loss")
        axes[1].set_title("Training Accuracy"); axes[1].set_ylabel("Accuracy")
        axes[2].set_title("Test Accuracy"); axes[2].set_ylabel("Accuracy")
        
        for ax in axes:
            ax.set_xlabel("Epoch")
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        fig.suptitle("Loss Function Comparison", fontsize=14, fontweight="bold")
        fig.tight_layout()
        self._save_fig(fig, filename)
        return fig
    
    # =====================================================================
    # 3 & 4. Learning Rate / Batch Size Comparison
    # =====================================================================
    def plot_hyperparameter_comparison(self, results, param_name,
                                        filename=None):
        """
        Compare training curves across different hyperparameter values.
        [Assignment Requirements 3 & 4]
        
        Creates TWO figures:
          - Figure A: Training loss + Training accuracy
          - Figure B: Test accuracy comparison
        """
        if filename is None:
            filename = f"{param_name}_comparison"
        
        # Figure A: Train loss + Train accuracy
        fig_a, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        for param_val, history in results.items():
            label = f"{param_name}={param_val}"
            epochs = range(1, len(history["train_loss"]) + 1)
            
            ax1.plot(epochs, history["train_loss"], "-o", label=label, markersize=3)
            ax2.plot(epochs, history["train_acc"], "-o", label=label, markersize=3)
        
        ax1.set_title(f"Training Loss ({param_name})"); ax1.set_ylabel("Loss")
        ax2.set_title(f"Training Accuracy ({param_name})"); ax2.set_ylabel("Accuracy")
        for ax in [ax1, ax2]:
            ax.set_xlabel("Epoch"); ax.legend(); ax.grid(True, alpha=0.3)
        
        fig_a.suptitle(f"{param_name} Comparison - Training Metrics", 
                       fontsize=14, fontweight="bold")
        fig_a.tight_layout()
        self._save_fig(fig_a, f"{filename}_train.png")
        
        # Figure B: Test accuracy
        fig_b, ax = plt.subplots(figsize=(8, 5))
        
        for param_val, history in results.items():
            label = f"{param_name}={param_val}"
            epochs = range(1, len(history["test_acc"]) + 1)
            ax.plot(epochs, history["test_acc"], "-o", label=label, markersize=4)
        
        ax.set_xlabel("Epoch"); ax.set_ylabel("Test Accuracy")
        ax.set_title(f"Test Accuracy vs {param_name}")
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        fig_b.tight_layout()
        self._save_fig(fig_b, f"{filename}_test.png")
        
        return fig_a, fig_b
    
    # =====================================================================
    # 5. Confusion Matrix
    # =====================================================================
    def plot_confusion_matrix(self, y_true, y_pred, 
                               title="Confusion Matrix",
                               filename="confusion_matrix.png"):
        """Plot confusion matrix heatmap."""
        cm = confusion_matrix(y_true, y_pred)
        labels = [config.ID2LABEL[i] for i in range(config.NUM_CLASSES)]
        
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=labels, yticklabels=labels, ax=ax,
                    annot_kws={"size": 14})
        ax.set_xlabel("Predicted", fontsize=12)
        ax.set_ylabel("True", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")
        
        fig.tight_layout()
        self._save_fig(fig, filename)
        return fig
    
    # =====================================================================
    # 6. First 100 Predictions
    # =====================================================================
    def plot_first_100_predictions(self, texts, y_true, y_pred, y_proba,
                                    filename="first_100_predictions.png"):
        """
        Visualize predicted vs actual labels for first 100 test samples.
        [Assignment Requirement 5]
        """
        n = min(100, len(y_true))
        
        # Create DataFrame
        df = pd.DataFrame({
            "Text": [t[:80] + "..." if len(t) > 80 else t for t in texts[:n]],
            "True": [config.ID2LABEL[l] for l in y_true[:n]],
            "Predicted": [config.ID2LABEL[l] for l in y_pred[:n]],
            "Confidence": [f"{y_proba[i].max():.3f}" for i in range(n)],
            "Correct": ["✓" if y_true[i] == y_pred[i] else "✗" for i in range(n)],
        })
        
        # Save as CSV
        csv_path = os.path.join(self.save_dir, "first_100_predictions.csv")
        df.to_csv(csv_path, index=True)
        print(f"[INFO] Saved predictions table: {csv_path}")
        
        # Visual figure
        fig, ax = plt.subplots(figsize=(16, 24))
        ax.axis("off")
        
        # Color cells by correctness
        colors = []
        for i in range(n):
            if y_true[i] == y_pred[i]:
                colors.append(["#d5f5e3"] * 5)
            else:
                colors.append(["#fadbd8"] * 5)
        
        table = ax.table(
            cellText=df.values[:50],  # Show first 50 in figure
            colLabels=df.columns,
            cellColours=colors[:50],
            loc="center",
            cellLoc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7)
        table.scale(1, 1.3)
        
        ax.set_title("First 50 Test Predictions (full 100 in CSV)", 
                     fontsize=14, fontweight="bold", pad=20)
        
        fig.tight_layout()
        self._save_fig(fig, filename)
        return fig, df
    
    # =====================================================================
    # 7. Expert Utilization
    # =====================================================================
    def plot_expert_utilization(self, gate_probs, y_true,
                                 filename="expert_utilization.png"):
        """
        Visualize how different experts are utilized across sentiment classes.
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Overall expert usage
        avg_usage = gate_probs.mean(axis=0)
        axes[0].bar(range(len(avg_usage)), avg_usage, color=sns.color_palette("husl", len(avg_usage)))
        axes[0].set_xlabel("Expert ID")
        axes[0].set_ylabel("Average Gate Probability")
        axes[0].set_title("Overall Expert Utilization")
        axes[0].set_xticks(range(len(avg_usage)))
        
        # Per-class expert usage
        for label_id, label_name in config.ID2LABEL.items():
            mask = y_true == label_id
            if mask.sum() > 0:
                class_usage = gate_probs[mask].mean(axis=0)
                axes[1].bar(
                    np.arange(len(class_usage)) + label_id * 0.25,
                    class_usage, width=0.25, label=label_name
                )
        
        axes[1].set_xlabel("Expert ID")
        axes[1].set_ylabel("Average Gate Probability")
        axes[1].set_title("Expert Utilization by Sentiment Class")
        axes[1].legend()
        axes[1].set_xticks(range(gate_probs.shape[1]))
        
        fig.suptitle("Mixture of Experts Analysis", fontsize=14, fontweight="bold")
        fig.tight_layout()
        self._save_fig(fig, filename)
        return fig
    
    # =====================================================================
    # 8. Data Distribution
    # =====================================================================
    def plot_data_distribution(self, df, filename="data_distribution.png"):
        """Plot data distribution analysis."""
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # Sentiment distribution
        sentiment_counts = df["sentiment"].value_counts()
        axes[0].pie(sentiment_counts.values, labels=sentiment_counts.index,
                    autopct="%1.1f%%", colors=sns.color_palette("pastel"))
        axes[0].set_title("Sentiment Distribution")
        
        # Source distribution
        if "source" in df.columns:
            source_counts = df["source"].value_counts()
            axes[1].barh(source_counts.index, source_counts.values, 
                        color=sns.color_palette("Set2"))
            axes[1].set_title("Data Source Distribution")
            axes[1].set_xlabel("Count")
        
        # Text length distribution
        df["text_len"] = df["text"].str.split().str.len()
        for sentiment in df["sentiment"].unique():
            subset = df[df["sentiment"] == sentiment]["text_len"]
            axes[2].hist(subset, bins=30, alpha=0.6, label=sentiment)
        axes[2].set_title("Text Length Distribution by Sentiment")
        axes[2].set_xlabel("Number of Words")
        axes[2].set_ylabel("Frequency")
        axes[2].legend()
        
        fig.suptitle("Dataset Analysis", fontsize=14, fontweight="bold")
        fig.tight_layout()
        self._save_fig(fig, filename)
        return fig
    
    # =====================================================================
    # 9. ROC Curves
    # =====================================================================
    def plot_roc_curves(self, y_true, y_proba, filename="roc_curves.png"):
        """Plot ROC curves for each class."""
        from sklearn.preprocessing import label_binarize
        
        y_true_bin = label_binarize(y_true, classes=[0, 1, 2])
        
        fig, ax = plt.subplots(figsize=(8, 6))
        colors = cycle(["#e74c3c", "#3498db", "#2ecc71"])
        
        for i, (color, label_name) in enumerate(zip(colors, config.ID2LABEL.values())):
            fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_proba[:, i])
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=color, lw=2,
                   label=f"{label_name} (AUC={roc_auc:.3f})")
        
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curves (One-vs-Rest)")
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)
        
        fig.tight_layout()
        self._save_fig(fig, filename)
        return fig
