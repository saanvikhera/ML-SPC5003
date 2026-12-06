"""Shared helper functions for the four model notebooks in models/.

Everything here is used by more than one notebook, so it lives in one place.

Contents
    set_seed                 make runs reproducible
    train_val_test_split     random 60/20/20 style split
    standardise              z-score the features using TRAINING statistics only
    check_convergence        numeric test of "has the loss stopped changing?"
    plot_loss_curves         training (and validation) loss against epoch
    regression_metrics       MSE, RMSE, MAE, R^2
    confusion_matrix         counts of (actual, predicted) pairs
    plot_confusion_matrix    heat-map of a confusion matrix
    binary_metrics           accuracy / precision / recall / F1 from a 2x2 matrix
"""
import random

import numpy as np
import matplotlib.pyplot as plt


def set_seed(seed=0):
    """Seed Python, NumPy and (if installed) PyTorch so every run gives the same numbers."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:          # the linear / logistic / MLP notebooks do not need torch
        pass


def train_val_test_split(X, y, val_frac=0.2, test_frac=0.2, seed=0):
    """Shuffle the rows once, then cut them into train / validation / test parts.

    Returns three (X, y) tuples: (train), (validation), (test).
    The test set is only meant to be used ONCE, at the very end.
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))                 # random order of the row numbers
    n_test = int(len(X) * test_frac)
    n_val = int(len(X) * val_frac)
    test_idx = idx[:n_test]
    val_idx = idx[n_test:n_test + n_val]
    train_idx = idx[n_test + n_val:]              # everything that is left
    return (X[train_idx], y[train_idx]), (X[val_idx], y[val_idx]), (X[test_idx], y[test_idx])


def standardise(X_train, *other_sets):
    """Rescale every feature to mean 0 and standard deviation 1.

    The mean and std come from X_train ONLY and are then applied to the other
    sets; using validation/test data to compute them would be data leakage.
    Returns ([scaled X_train, scaled other sets...], mean, std).
    """
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    scaled = [(X - mean) / std for X in (X_train, *other_sets)]
    return scaled, mean, std


def check_convergence(losses, window=50, tol=1e-3):
    """Compare the average loss in the last `window` epochs with the `window` before it.

    Returns (converged, relative_change). Converged = the relative change is below tol,
    i.e. the loss curve has gone flat.
    """
    losses = np.asarray(losses, dtype=float)
    last = losses[-window:].mean()
    previous = losses[-2 * window:-window].mean()
    change = abs(previous - last) / abs(previous)
    return change < tol, change


def plot_loss_curves(train_losses, val_losses=None, title="Loss curve",
                     ylabel="Loss", log_y=False, ax=None):
    """Plot training loss (and validation loss if given) against epoch."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    ax.plot(train_losses, label="training", lw=2)
    if val_losses is not None:
        ax.plot(val_losses, label="validation", lw=2, ls="--")
    if log_y:
        ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    return ax


def regression_metrics(y_true, y_pred):
    """Return a dict with MSE, RMSE, MAE and R^2 (1 = perfect, 0 = no better than the mean)."""
    residual = y_true - y_pred
    mse = np.mean(residual ** 2)
    ss_res = np.sum(residual ** 2)                       # error left over by the model
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)       # error of always predicting the mean
    return {"MSE": mse, "RMSE": np.sqrt(mse),
            "MAE": np.mean(np.abs(residual)), "R2": 1 - ss_res / ss_tot}


def confusion_matrix(y_true, y_pred, n_classes=2):
    """cm[i, j] = number of samples whose true class is i and predicted class is j."""
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for actual, predicted in zip(np.ravel(y_true), np.ravel(y_pred)):
        cm[int(actual), int(predicted)] += 1
    return cm


def plot_confusion_matrix(cm, class_names, title="Confusion matrix", ax=None):
    """Draw a confusion matrix with the count written in each cell."""
    if ax is None:
        _, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=13,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(len(class_names)), class_names)
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    return ax


def binary_metrics(cm):
    """Accuracy, precision, recall and F1 from a 2x2 confusion matrix [[TN, FP], [FN, TP]]."""
    tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    accuracy = (tp + tn) / cm.sum()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0     # guard against dividing by zero
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1}
