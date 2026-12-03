"""Weight initialisers.

He init keeps activation variance roughly constant through ReLU layers
(Var[W] = 2 / fan_in); Xavier/Glorot balances forward and backward variance
for symmetric activations like tanh (Var[W] = 2 / (fan_in + fan_out)).
"""

import numpy as np


def he_normal(fan_in, fan_out, rng):
    std = np.sqrt(2.0 / fan_in)
    return rng.normal(0.0, std, size=(fan_in, fan_out))


def xavier_uniform(fan_in, fan_out, rng):
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, size=(fan_in, fan_out))


INITIALIZERS = {"he": he_normal, "xavier": xavier_uniform}
