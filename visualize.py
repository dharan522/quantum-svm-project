import matplotlib.pyplot as plt
import numpy as np

def plot_results(X, y, preds):
    plt.scatter(X[:,0], X[:,1], c=preds, cmap='coolwarm')
    plt.title("QSVM Classification")
    plt.savefig("results/decision_boundary.png")
    plt.show()