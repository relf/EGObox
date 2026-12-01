"""Optimization over a hierarchical design space: tuning of a MLP.

Some hyperparameters only exist for some values of others: the decay is only
used by the ASGD optimizer, the number of units of the third hidden layer only
exists with three layers. The design space is declared with `egx.DesignSpace`
and given to `Egor` in place of the variable specifications: the function is
only evaluated at valid points, excluded variables being set to a default value.

See Saves et al. (2026), Modeling hierarchical spaces: a review and unified
framework for surrogate-based architecture design, SMO 69:65.
"""

import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

import egobox as egx

# Comment out the following line to display the plot in a window
matplotlib.use("Agg")

ASGD, ADAM = 0, 1  # category indices of the "optimizer" ENUM variable

flt = egx.XSpec(egx.XType.FLOAT, [0.0, 1.0])
units = egx.XSpec(egx.XType.ORD, [25, 30, 35, 40, 45])
ds = egx.DesignSpace(
    [
        flt,  # learning rate
        egx.XSpec(egx.XType.ENUM, tags=["ReLU", "Sigmoid", "Tanh"]),
        egx.XSpec(egx.XType.ENUM, tags=["ASGD", "Adam"]),
        *[flt] * 6,  # ASGD then Adam hyperparameters
        egx.XSpec(egx.XType.INT, [1, 3]),  # number of hidden layers
        units,
        units,
        units,
    ],
    names=[
        "learning_rate",
        "activation",
        "optimizer",
        "decay",
        "power_update",
        "average_start",
        "running_average_1",
        "running_average_2",
        "numerical_stability",
        "layers",
        "units_1",
        "units_2",
        "units_3",
    ],
)

# Optimizer hyperparameters only exist with their optimizer
for var in ["decay", "power_update", "average_start"]:
    ds.decreed_var(var, "optimizer", [ASGD])
for var in ["running_average_1", "running_average_2", "numerical_stability"]:
    ds.decreed_var(var, "optimizer", [ADAM])
# The units of the i-th layer only exist with at least i layers
ds.decreed_var("units_1", "layers", [1, 2, 3])
ds.decreed_var("units_2", "layers", [2, 3])
ds.decreed_var("units_3", "layers", [3])
# Value constraints: no 3 layers with Adam, no more than 35 units with ASGD
ds.forbid("layers", [3], "optimizer", [ADAM])
for var in ["units_1", "units_2", "units_3"]:
    ds.forbid(var, [40, 45], "optimizer", [ASGD])

print(f"{ds.n_declared()} declared configurations, {ds.n_valid()} valid")


def mlp_loss(x: np.ndarray) -> np.ndarray:
    """Analytic stand-in for the validation loss of the trained MLP.

    Minimum 0 with Adam, 2 layers of 45 units, Sigmoid and a learning rate of 0.2.
    """
    layers = x[:, 9]
    loss = (x[:, 0] - 0.2) ** 2 + 0.1 * (x[:, 1] != 1)
    asgd = 0.3 + (x[:, 3] - 0.5) ** 2 + (x[:, 4] - 0.5) ** 2
    adam = (x[:, 6] - 0.9) ** 2 + (x[:, 7] - 0.9) ** 2 + (x[:, 8] - 0.1) ** 2
    loss += np.where(x[:, 2] == ASGD, asgd, adam)
    loss += 0.1 * np.abs(layers - 2)
    for i in range(3):
        loss += np.where(layers > i, (45 - x[:, 10 + i]) / 100, 0.0)
    return loss.reshape(-1, 1)


n_doe = 30
egor = egx.Egor(ds, n_doe=n_doe, seed=42)
res = egor.minimize(mlp_loss, max_iters=15)

print(f"Minimum loss {res.y_opt[0]:.4f} at")
_, included = ds.correct(res.x_opt.reshape(1, -1))
for name, value, inc in zip(ds.names, res.x_opt, included[0]):
    print(f"{name:>20}: {value:.3g}{'' if inc else ' (excluded)'}")

# Convergence: best loss so far along the evaluations
y = res.y_doe[:, 0]
fig = plt.figure(figsize=(7, 4.5))
plt.plot(np.minimum.accumulate(y), label="best so far")
plt.plot(y, ".", alpha=0.5, label="evaluations")
plt.axvline(n_doe - 0.5, color="gray", linestyle="--", label="end of the initial DOE")
plt.yscale("log")
plt.title("MLP tuning over a hierarchical design space")
plt.xlabel("evaluation")
plt.ylabel("loss")
plt.legend()
plt.show()

os.makedirs("examples_out", exist_ok=True)
fig.savefig("examples_out/hierarchical_mlp.png", dpi=150)
