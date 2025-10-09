# utils.py
import random
import numpy as np
import torch
import matplotlib.pyplot as plt

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def accuracy(logits, labels):
    preds = torch.argmax(logits, dim=1)
    correct = (preds == labels).sum().item()
    return 100.0 * correct / labels.size(0)

def plot_training_curves(train_losses, val_losses, train_accs, val_accs, save_path="/mnt/DATA1/vivekananda/fsl_output/training_curves.png"):
    plt.figure(figsize=(12,5))
    plt.subplot(1,2,1)
    plt.plot(train_losses, label='Train Meta-Loss', marker='o')
    plt.plot(val_losses, label='Val Meta-Loss', marker='s')
    plt.xlabel("Epochs")
    plt.ylabel("Meta-Loss")
    plt.legend()
    plt.title("Meta-Loss Curve")

    plt.subplot(1,2,2)
    plt.plot(train_accs, label='Train Meta-Acc', marker='o')
    plt.plot(val_accs, label='Val Meta-Acc', marker='s')
    plt.xlabel("Epochs")
    plt.ylabel("Meta-Accuracy (%)")
    plt.legend()
    plt.title("Meta-Accuracy Curve")

    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Training curves saved at: {save_path}")
    plt.close()

