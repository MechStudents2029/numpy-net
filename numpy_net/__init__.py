"""numpy-net: a neural network from scratch in NumPy."""

from .activations import ReLU, Sigmoid, Tanh
from .gradcheck import check_layer_grads, check_loss_grad, numerical_grad, rel_error
from .init import he_normal, xavier_uniform
from .layers import Dense, Layer
from .losses import MSELoss, SoftmaxCrossEntropy, softmax
from .model import Sequential
from .optim import SGD

__all__ = [
    "Layer",
    "Dense",
    "ReLU",
    "Sigmoid",
    "Tanh",
    "softmax",
    "SoftmaxCrossEntropy",
    "MSELoss",
    "SGD",
    "Sequential",
    "he_normal",
    "xavier_uniform",
    "numerical_grad",
    "rel_error",
    "check_layer_grads",
    "check_loss_grad",
]

__version__ = "0.1.0"
