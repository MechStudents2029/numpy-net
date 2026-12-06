"""numpy-net: a neural network from scratch in NumPy."""

from .activations import ReLU, Sigmoid, Tanh
from .datasets import load_mnist, parse_idx, read_idx
from .export import activations, decode_array, encode_array, export_model, load_exported, save_exported
from .gradcheck import check_layer_grads, check_loss_grad, numerical_grad, rel_error
from .init import he_normal, xavier_uniform
from .layers import Dense, Dropout, Layer
from .losses import MSELoss, SoftmaxCrossEntropy, softmax
from .model import Sequential
from .optim import SGD
from .regularization import EarlyStopping, add_l2_grads, l2_penalty
from .train import (
    accuracy, cosine_decay, count_params, evaluate, iterate_minibatches, step_decay, train,
    train_val_split,
)

__all__ = [
    "Layer",
    "Dense",
    "Dropout",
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
    "parse_idx",
    "read_idx",
    "load_mnist",
    "train_val_split",
    "iterate_minibatches",
    "accuracy",
    "evaluate",
    "step_decay",
    "cosine_decay",
    "train",
    "count_params",
    "l2_penalty",
    "add_l2_grads",
    "EarlyStopping",
    "encode_array",
    "decode_array",
    "export_model",
    "load_exported",
    "save_exported",
    "activations",
]

__version__ = "0.4.0"
