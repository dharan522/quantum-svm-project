import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix

def normalize_data(X):
    """
    Normalize features to range [-1, 1]
    Useful before quantum feature mapping
    """
    X_min = X.min(axis=0)
    X_max = X.max(axis=0)
    return 2 * (X - X_min) / (X_max - X_min) - 1


def split_data(X, y, test_ratio=0.2):
    """
    Split dataset into train and test sets
    """
    n = len(X)
    indices = np.arange(n)
    np.random.shuffle(indices)

    split = int(n * (1 - test_ratio))
    train_idx = indices[:split]
    test_idx = indices[split:]

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def evaluate_model(y_true, y_pred):
    """
    Print evaluation metrics
    """
    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)

    print(f"Accuracy: {acc:.4f}")
    print("Confusion Matrix:")
    print(cm)

    return acc, cm


def print_kernel_matrix(K, limit=5):
    """
    Print a preview of kernel matrix
    """
    print("\nKernel Matrix Preview:")
    print(K[:limit, :limit])


def save_results(filename, content):
    """
    Save results/logs to a file
    """
    with open(filename, "w") as f:
        f.write(content)


def log_experiment(acc, notes=""):
    """
    Simple experiment logger
    """
    log_text = f"Accuracy: {acc:.4f}\nNotes: {notes}\n"
    save_results("results/experiment_log.txt", log_text)