"""Train a 2-8-2 tanh network on XOR and print the result.

Run: python examples/xor.py
"""

import numpy as np

from numpy_net import SGD, Dense, Sequential, SoftmaxCrossEntropy, Tanh

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
Y = np.array([0, 1, 1, 0])


def main(seed=0, epochs=500):
    rng = np.random.default_rng(seed)
    model = Sequential([Dense(2, 8, rng=rng), Tanh(), Dense(8, 2, init="xavier", rng=rng)])
    loss = SoftmaxCrossEntropy()
    hist = model.fit(X, Y, loss, SGD(model.layers, lr=0.5, momentum=0.9), epochs=epochs, rng=rng)
    pred = model.predict(X).argmax(axis=1)
    for e in (0, 49, 99, 249, epochs - 1):
        print(f"epoch {e + 1:4d}  loss {hist[e]:.6f}")
    print(f"accuracy {np.mean(pred == Y):.0%}  predictions {pred.tolist()}")


if __name__ == "__main__":
    main()
