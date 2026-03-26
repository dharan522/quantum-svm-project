import numpy as np
import pandas as pd

def generate_data(n=100):
    np.random.seed(42)
    X = np.random.randn(n, 2)
    y = (X[:, 0] * X[:, 1] > 0).astype(int)
    return X, y

def save_data(X, y):
    df = pd.DataFrame(X, columns=["x1", "x2"])
    df["label"] = y
    df.to_csv("dataset/sample_data.csv", index=False)