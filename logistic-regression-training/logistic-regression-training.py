import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    
    w = np.zeros(X[0].shape)
    b = 0
    # Write code here
    for i in range(steps):
        y_pred = _sigmoid(w@X.T + b)
        temp = y_pred - y
        grad_w = X.T @ (temp) / len(y)
        grad_b = np.mean(temp)
        w -= lr * grad_w
        b -= lr * grad_b

    return (w, b)
        