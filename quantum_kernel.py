import numpy as np

def quantum_feature_map(x):
    """Encode classical data into quantum-like feature space"""
    return np.array([
        np.cos(x[0]),
        np.sin(x[0]),
        np.cos(x[1]),
        np.sin(x[1])
    ])

def quantum_kernel(x1, x2):
    """Inner product in quantum feature space"""
    phi1 = quantum_feature_map(x1)
    phi2 = quantum_feature_map(x2)
    return np.dot(phi1, phi2)