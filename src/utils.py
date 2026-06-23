import random
import math

def rand_weight() -> float:
    """Uniform random weight in [-1, 1]."""
    return random.uniform(-1.0, 1.0)

def sigmoid(x: float) -> float:
    """Logistic sigmoid."""
    return 1.0 / (1.0 + math.exp(-x))

def sigmoid_derivative(y: float) -> float:
    """Derivative of sigmoid given the sigmoid output y."""
    return y * (1.0 - y)