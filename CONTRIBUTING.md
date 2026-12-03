# Development notes

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"
pytest -q
```

Only `numpy` and `pytest` are allowed as dependencies.

## Adding a layer or loss

1. Implement `forward` (cache whatever `backward` needs) and `backward(dout)`
   returning the input gradient; put parameter gradients in `self.grads`
   with the same keys as `self.params`.
2. Write the derivation in [docs/backprop.md](docs/backprop.md) before or
   alongside the code.
3. Add a gradient-check test with `check_layer_grads` / `check_loss_grad`
   requiring relative error `< 1e-7` in float64. If the op has a kink
   (ReLU, max, abs), keep test inputs away from it.
4. If the op uses `exp` / `log`, add a test with extreme inputs (±1e4 or
   larger) that asserts finite outputs and gradients.

## Results in the README

Only numbers produced by a script in `examples/` that anyone can rerun go in
the README, together with the command, seed and environment.
