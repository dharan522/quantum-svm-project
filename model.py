import numpy as np
from sklearn.svm import SVC
from quantum_kernel import quantum_kernel

def build_kernel_matrix(X):
    n = len(X)
    K = np.zeros((n, n))
    
    for i in range(n):
        for j in range(n):
            K[i, j] = quantum_kernel(X[i], X[j])
    
    return K

def train_qsvm(X, y):
    K = build_kernel_matrix(X)
    model = SVC(kernel='precomputed')
    model.fit(K, y)
    return model, K

def predict_qsvm(model, X_train, X_test):
    K_test = np.zeros((len(X_test), len(X_train)))
    
    for i in range(len(X_test)):
        for j in range(len(X_train)):
            K_test[i, j] = quantum_kernel(X_test[i], X_train[j])
    
    return model.predict(K_test)